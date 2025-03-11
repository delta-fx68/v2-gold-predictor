import pandas as pd
import numpy as np
import os
import logging
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
import lightgbm as lgb
from statsmodels.tsa.arima.model import ARIMA

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define directories
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')

def ensure_dirs():
    """Create necessary directories if they don't exist"""
    for directory in [RESULTS_DIR, PLOTS_DIR]:
        if not os.path.exists(directory):
            os.makedirs(directory)
            logger.info(f"Created directory: {directory}")

def mean_absolute_scaled_error(y_true, y_pred, y_train):
    """
    Calculate Mean Absolute Scaled Error (MASE)
    
    Args:
        y_true: Array of actual values
        y_pred: Array of predicted values
        y_train: Array of training values for scaling
        
    Returns:
        MASE value
    """
    # Calculate MAE
    mae = np.mean(np.abs(y_true - y_pred))
    
    # Calculate scaling factor (MAE of naive forecast on training data)
    naive_errors = np.abs(y_train[1:] - y_train[:-1])
    scaling_factor = np.mean(naive_errors)
    
    # Avoid division by zero
    if scaling_factor == 0:
        return np.nan
    
    return mae / scaling_factor

def calculate_directional_accuracy(y_true, y_pred):
    """
    Calculate directional accuracy (percentage of correct direction predictions)
    
    Args:
        y_true: Array of actual values
        y_pred: Array of predicted values
        
    Returns:
        Directional accuracy as percentage
    """
    # Calculate direction of movement
    true_direction = np.sign(np.diff(np.append([y_true[0]], y_true)))
    pred_direction = np.sign(np.diff(np.append([y_true[0]], y_pred)))
    
    # Calculate accuracy (ignoring zero changes)
    non_zero_idx = true_direction != 0
    if sum(non_zero_idx) == 0:
        return 0.0
    
    correct_dir = np.sum((true_direction[non_zero_idx] == pred_direction[non_zero_idx]))
    dir_acc = 100 * correct_dir / sum(non_zero_idx)
    
    return dir_acc

def sharpe_ratio(directional_accuracy, benchmark=50):
    """
    Calculate Sharpe ratio for directional accuracy
    
    Args:
        directional_accuracy: List of directional accuracy values
        benchmark: Benchmark accuracy (default: 50%)
        
    Returns:
        Sharpe ratio
    """
    if not isinstance(directional_accuracy, (list, np.ndarray)):
        directional_accuracy = [directional_accuracy]
        
    # Convert to numpy array if it's a list
    directional_accuracy = np.array(directional_accuracy)
    
    # Calculate excess return over benchmark
    excess = directional_accuracy - benchmark
    
    # Calculate Sharpe ratio (avoid division by zero)
    std = np.std(excess)
    if std == 0:
        return 0
    
    return np.mean(excess) / std

def walk_forward_validation(df, models, target_col='close', forecast_horizon=24, 
                           train_years=3, test_months=1, step_months=1):
    """
    Perform walk-forward validation for time series models with non-overlapping windows
    
    Args:
        df: DataFrame with time-indexed data
        models: Dictionary of model objects with fit and predict methods
        target_col: Column to predict
        forecast_horizon: Number of periods ahead to predict
        train_years: Size of the training window in years
        test_months: Size of the test window in months
        step_months: Number of months to move forward in each iteration
        
    Returns:
        DataFrame with validation results
    """
    logger.info("Starting walk-forward validation...")
    
    # Ensure data is sorted by time
    df = df.sort_values('time')
    
    # Convert time to datetime if it's not already
    if not pd.api.types.is_datetime64_any_dtype(df['time']):
        df['time'] = pd.to_datetime(df['time'])
    
    # Create target variable (future price)
    target = f'target_{forecast_horizon}h'
    if target not in df.columns:
        df[target] = df[target_col].shift(-forecast_horizon)
    
    # Drop rows with NaN in target
    df = df.dropna(subset=[target])
    
    # Get feature columns (exclude time and target)
    feature_cols = [col for col in df.columns if col not in ['time', target]]
    
    # Filter for lagged features only to prevent leakage
    lagged_features = [col for col in feature_cols if 
                      ('lag' in col.lower() or 
                       'ma_' in col.lower() or 
                       'momentum' in col.lower() or
                       'residual_lag' in col.lower() or
                       'sin_' in col.lower() or 
                       'cos_' in col.lower())]
    
    logger.info(f"Using {len(lagged_features)} lagged features out of {len(feature_cols)} total features")
    
    # Calculate window sizes
    hours_in_year = 365 * 24
    hours_in_month = 30 * 24
    
    train_size = train_years * hours_in_year
    test_size = test_months * hours_in_month
    step_size = step_months * hours_in_month
    
    # Initialize results storage
    results = []
    all_directional_accuracies = {model_name: [] for model_name in models.keys()}
    
    # Get unique timestamps
    timestamps = np.array(df['time'].unique())
    timestamps.sort()
    
    # Calculate number of validation windows
    total_windows = max(1, (len(timestamps) - (train_size + test_size)) // step_size + 1)
    logger.info(f"Performing validation with {total_windows} windows")
    
    # For each validation window
    for i in range(total_windows):
        # Calculate window boundaries
        start_idx = i * step_size
        train_end_idx = start_idx + train_size
        test_end_idx = train_end_idx + test_size
        
        if test_end_idx >= len(timestamps):
            test_end_idx = len(timestamps) - 1
            
        # Get time boundaries
        train_start_time = timestamps[start_idx]
        train_end_time = timestamps[train_end_idx]
        test_start_time = timestamps[train_end_idx + 1]
        test_end_time = timestamps[test_end_idx]
        
        logger.info(f"\nWindow {i+1}/{total_windows}")
        logger.info(f"Train: {train_start_time} to {train_end_time} ({train_years} years)")
        logger.info(f"Test: {test_start_time} to {test_end_time} ({test_months} months)")
        
        # Split data
        train_mask = (df['time'] >= train_start_time) & (df['time'] <= train_end_time)
        test_mask = (df['time'] > train_end_time) & (df['time'] <= test_end_time)
        
        train_data = df[train_mask].copy()
        test_data = df[test_mask].copy()
        
        # Check if we have enough data
        if len(train_data) < 0.8 * train_size:
            logger.warning(f"Not enough training data in window {i+1}. Skipping.")
            continue
            
        if len(test_data) < 10:
            logger.warning(f"Not enough test data in window {i+1}. Skipping.")
            continue
            
        logger.info(f"Train samples: {len(train_data)}, Test samples: {len(test_data)}")
        
        # Prepare features and target
        X_train = train_data[lagged_features].values
        y_train = train_data[target].values
        X_test = test_data[lagged_features].values
        y_test = test_data[target].values
        
        # For each model
        for model_name, model in models.items():
            logger.info(f"\nEvaluating {model_name} model...")
            
            try:
                # Special handling for ARIMA model
                if model_name == 'ARIMA':
                    # Fit ARIMA on log returns
                    return_col = 'log_return'
                    if return_col in train_data.columns:
                        arima_model = ARIMA(train_data[return_col].values, order=(1,1,1))
                        arima_fit = arima_model.fit()
                        
                        # Predict returns
                        returns_pred = arima_fit.forecast(steps=len(test_data))
                        
                        # Convert back to price levels
                        last_price = train_data[target_col].iloc[-1]
                        y_pred = [last_price]
                        for ret in returns_pred:
                            y_pred.append(y_pred[-1] * np.exp(ret))
                        
                        y_pred = np.array(y_pred[1:])  # Remove the first element (last training price)
                    else:
                        logger.warning(f"Log return column not found for ARIMA model")
                        continue
                # LightGBM with custom parameters
                elif model_name == 'LightGBM':
                    params = {
                        'objective': 'regression',
                        'metric': 'rmse',
                        'feature_fraction': 0.7,
                        'learning_rate': 0.01,
                        'max_depth': 5,
                        'num_leaves': 31,
                        'verbose': -1
                    }
                    lgb_train = lgb.Dataset(X_train, y_train)
                    gbm = lgb.train(params, lgb_train, num_boost_round=100)
                    y_pred = gbm.predict(X_test)
                # GradientBoosting with TimeSeriesSplit
                elif model_name == 'GradientBoosting':
                    tscv = TimeSeriesSplit(n_splits=5)
                    model = GradientBoostingRegressor(
                        max_depth=3,
                        learning_rate=0.05,
                        n_estimators=100,
                        random_state=42
                    )
                    # Train with time series cross-validation
                    for train_idx, val_idx in tscv.split(X_train):
                        X_cv_train, X_cv_val = X_train[train_idx], X_train[val_idx]
                        y_cv_train, y_cv_val = y_train[train_idx], y_train[val_idx]
                        model.fit(X_cv_train, y_cv_train)
                    
                    # Final fit on all training data
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                else:
                    # Standard model training
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                
                # Ensure arrays have the same length
                min_len = min(len(y_test), len(y_pred))
                y_test_trimmed = y_test[:min_len]
                y_pred_trimmed = y_pred[:min_len]
                
                # Calculate metrics
                mase_value = mean_absolute_scaled_error(y_test_trimmed, y_pred_trimmed, y_train)
                r2 = 1 - (np.sum((y_test_trimmed - y_pred_trimmed) ** 2) / np.sum((y_test_trimmed - np.mean(y_test_trimmed)) ** 2))
                dir_acc = calculate_directional_accuracy(y_test_trimmed, y_pred_trimmed)
                
                # Store directional accuracy for Sharpe ratio calculation
                all_directional_accuracies[model_name].append(dir_acc)
                
                logger.info(f"MASE: {mase_value:.4f}")
                logger.info(f"R²: {r2:.4f}")
                logger.info(f"Directional Accuracy: {dir_acc:.2f}%")
                
                # Store results
                results.append({
                    'window': i + 1,
                    'model': model_name,
                    'train_start': train_start_time,
                    'train_end': train_end_time,
                    'test_start': test_start_time,
                    'test_end': test_end_time,
                    'mase': mase_value,
                    'r2': r2,
                    'directional_accuracy': dir_acc,
                    'train_samples': len(train_data),
                    'test_samples': len(test_data)
                })
                
                # Plot predictions vs actual
                plt.figure(figsize=(12, 6))
                plt.plot(test_data['time'][:min_len], y_test_trimmed, label='Actual')
                plt.plot(test_data['time'][:min_len], y_pred_trimmed, label=f'{model_name} Prediction')
                plt.title(f'{model_name} Predictions vs Actual - Window {i+1}')
                plt.xlabel('Time')
                plt.ylabel(target_col)
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                
                # Save plot
                ensure_dirs()
                plt.savefig(os.path.join(PLOTS_DIR, f'{model_name}_window_{i+1}.png'))
                plt.close()
                
            except Exception as e:
                logger.error(f"Error evaluating {model_name} model: {str(e)}")
                continue
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Calculate average metrics per model
    if len(results_df) > 0:
        avg_metrics = results_df.groupby('model').agg({
            'mase': ['mean', 'std'],
            'r2': ['mean', 'std'],
            'directional_accuracy': ['mean', 'std']
        })
        
        # Flatten column names
        avg_metrics.columns = ['_'.join(col).strip() for col in avg_metrics.columns.values]
        avg_metrics = avg_metrics.reset_index()
        
        # Calculate Sharpe ratio for each model
        for model_name in models.keys():
            if model_name in all_directional_accuracies and len(all_directional_accuracies[model_name]) > 0:
                sharpe = sharpe_ratio(all_directional_accuracies[model_name])
                avg_metrics.loc[avg_metrics['model'] == model_name, 'sharpe_ratio'] = sharpe
                logger.info(f"{model_name} Sharpe Ratio: {sharpe:.4f}")
    else:
        avg_metrics = pd.DataFrame()
        logger.warning("No results to aggregate")
    
    # Plot summary of results
    if len(results_df) > 0:
        plt.figure(figsize=(15, 12))
        
        plt.subplot(3, 1, 1)
        for model in results_df['model'].unique():
            model_results = results_df[results_df['model'] == model]
            plt.plot(model_results['window'], model_results['mase'], marker='o', label=model)
        plt.title('MASE by Window')
        plt.xlabel('Window')
        plt.ylabel('MASE')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        plt.subplot(3, 1, 2)
        for model in results_df['model'].unique():
            model_results = results_df[results_df['model'] == model]
            plt.plot(model_results['window'], model_results['r2'], marker='o', label=model)
        plt.title('R² by Window')
        plt.xlabel('Window')
        plt.ylabel('R²')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        plt.subplot(3, 1, 3)
        for model in results_df['model'].unique():
            model_results = results_df[results_df['model'] == model]
            plt.plot(model_results['window'], model_results['directional_accuracy'], marker='o', label=model)
        plt.title('Directional Accuracy by Window')
        plt.xlabel('Window')
        plt.ylabel('Directional Accuracy (%)')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, 'walk_forward_validation_summary.png'))
        plt.close()
    
    return results_df, avg_metrics

def main():
    """
    Main function to demonstrate improved validation
    """
    import argparse
    from sklearn.ensemble import RandomForestRegressor
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Validate time series models with improved methodology')
    parser.add_argument('--data', type=str, default='data/preprocessed_data.csv',
                        help='Path to preprocessed data CSV file')
    parser.add_argument('--target', type=str, default='close',
                        help='Target column to predict')
    parser.add_argument('--horizon', type=int, default=24,
                        help='Forecast horizon in hours')
    parser.add_argument('--train-years', type=int, default=3,
                        help='Training window size in years')
    parser.add_argument('--test-months', type=int, default=1,
                        help='Test window size in months')
    parser.add_argument('--step-months', type=int, default=1,
                        help='Step size in months')
    args = parser.parse_args()
    
    # Ensure directories exist
    ensure_dirs()
    
    # Load data
    data_path = args.data
    if not os.path.exists(data_path):
        logger.error(f"Data file not found: {data_path}")
        return
    
    df = pd.read_csv(data_path, parse_dates=['time'])
    logger.info(f"Loaded {len(df)} records from {data_path}")
    
    # Initialize models
    models = {
        'ARIMA': None,  # Special handling in validation function
        'GradientBoosting': GradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.05,
            n_estimators=100,
            random_state=42
        ),
        'LightGBM': None,  # Special handling in validation function
        'RandomForest': RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
    }
    
    # Run walk-forward validation
    results_df, avg_metrics = walk_forward_validation(
        df=df,
        models=models,
        target_col=args.target,
        forecast_horizon=args.horizon,
        train_years=args.train_years,
        test_months=args.test_months,
        step_months=args.step_months
    )
    
    if results_df is not None and len(results_df) > 0:
        logger.info("Validation completed successfully")
        
        # Save results to CSV
        results_df.to_csv(os.path.join(RESULTS_DIR, 'validation_results.csv'), index=False)
        avg_metrics.to_csv(os.path.join(RESULTS_DIR, 'average_metrics.csv'), index=False)
        
        # Find best model
        if 'r2_mean' in avg_metrics.columns:
            best_model_idx = avg_metrics['r2_mean'].idxmax()
            best_model = avg_metrics.loc[best_model_idx, 'model']
            best_r2 = avg_metrics.loc[best_model_idx, 'r2_mean']
            best_mase = avg_metrics.loc[best_model_idx, 'mase_mean']
            best_dir_acc = avg_metrics.loc[best_model_idx, 'directional_accuracy_mean']
            best_sharpe = avg_metrics.loc[best_model_idx, 'sharpe_ratio']
            
            logger.info(f"\nBest model: {best_model}")
            logger.info(f"  R²: {best_r2:.4f}")
            logger.info(f"  MASE: {best_mase:.4f}")
            logger.info(f"  Directional Accuracy: {best_dir_acc:.2f}%")
            logger.info(f"  Sharpe Ratio: {best_sharpe:.4f}")
            
            # Create a summary table for all models
            logger.info("\nModel Comparison:")
            for _, row in avg_metrics.iterrows():
                logger.info(f"  {row['model']}:")
                logger.info(f"    R²: {row['r2_mean']:.4f} (±{row['r2_std']:.4f})")
                logger.info(f"    MASE: {row['mase_mean']:.4f} (±{row['mase_std']:.4f})")
                logger.info(f"    Directional Accuracy: {row['directional_accuracy_mean']:.2f}% (±{row['directional_accuracy_std']:.2f}%)")
                logger.info(f"    Sharpe Ratio: {row['sharpe_ratio']:.4f}")
    else:
        logger.error("Validation failed to produce results")

if __name__ == "__main__":
    main()