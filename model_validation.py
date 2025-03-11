import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import mean_squared_error, r2_score
from datetime import datetime, timedelta
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
RESULTS_DIR = "results"
PLOTS_DIR = os.path.join(RESULTS_DIR, "validation_plots")

def ensure_dirs():
    """Create necessary directories if they don't exist"""
    for directory in [RESULTS_DIR, PLOTS_DIR]:
        if not os.path.exists(directory):
            os.makedirs(directory)
            logger.info(f"Created directory: {directory}")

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

def walk_forward_validation(df, models, target_col='close', forecast_horizon=24, 
                           window_size=365, step_size=30, min_train_size=180):
    """
    Perform walk-forward validation for time series models
    
    Args:
        df: DataFrame with time-indexed data
        models: Dictionary of model objects with fit and predict methods
        target_col: Column to predict
        forecast_horizon: Number of periods ahead to predict
        window_size: Size of the rolling window in days
        step_size: Number of days to move forward in each iteration
        min_train_size: Minimum number of samples required for training
        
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
    df[f'target_{forecast_horizon}h'] = df[target_col].shift(-forecast_horizon)
    
    # Drop rows with NaN in target
    df = df.dropna(subset=[f'target_{forecast_horizon}h'])
    
    # Get feature columns (exclude time and target)
    feature_cols = [col for col in df.columns if col not in ['time', f'target_{forecast_horizon}h']]
    
    # Ensure all feature columns contain numeric data only
    numeric_cols = []
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            logger.warning(f"Dropping non-numeric column: {col}")
    
    feature_cols = numeric_cols
    
    # Check for potential feature leakage
    potential_leakage = []
    for col in feature_cols:
        # Check if column name suggests it might contain future information
        if any(term in col.lower() for term in ['future', 'next', 'ahead', 'target']):
            potential_leakage.append(col)
        # Check for non-lagged returns or price-derived features
        elif 'return' in col.lower() and not any(f'lag{i}' in col.lower() for i in range(1, 1000)):
            potential_leakage.append(col)
    
    if potential_leakage:
        logger.warning(f"Potential feature leakage detected in columns: {potential_leakage}")
        logger.warning("Consider removing these columns or ensuring they use proper lagging")
    
    # Calculate window sizes in hours (assuming hourly data)
    window_hours = window_size * 24
    step_hours = step_size * 24
    min_train_hours = min_train_size * 24
    
    # Initialize results storage
    results = []
    
    # Get unique timestamps and convert to numpy array for sorting
    timestamps = np.array(df['time'].unique())
    timestamps.sort()
    
    # Calculate number of validation windows
    total_windows = max(1, (len(timestamps) - window_hours) // step_hours)
    logger.info(f"Performing validation with {total_windows} windows")
    
    # For each validation window
    for i in range(total_windows):
        # Calculate window boundaries
        start_idx = i * step_hours
        end_idx = start_idx + window_hours
        
        if end_idx >= len(timestamps):
            end_idx = len(timestamps) - 1
        
        # Get time boundaries
        train_end_idx = start_idx + int(0.8 * (end_idx - start_idx))  # 80% for training
        
        train_start_time = timestamps[start_idx]
        train_end_time = timestamps[train_end_idx]
        test_start_time = timestamps[train_end_idx + 1]
        test_end_time = timestamps[end_idx]
        
        logger.info(f"\nWindow {i+1}/{total_windows}")
        logger.info(f"Train: {train_start_time} to {train_end_time}")
        logger.info(f"Test: {test_start_time} to {test_end_time}")
        
        # Split data
        train_mask = (df['time'] >= train_start_time) & (df['time'] <= train_end_time)
        test_mask = (df['time'] > train_end_time) & (df['time'] <= test_end_time)
        
        train_data = df[train_mask].copy()
        test_data = df[test_mask].copy()
        
        # Check if we have enough data
        if len(train_data) < min_train_hours:
            logger.warning(f"Not enough training data in window {i+1}. Skipping.")
            continue
            
        if len(test_data) < 10:
            logger.warning(f"Not enough test data in window {i+1}. Skipping.")
            continue
            
        logger.info(f"Train samples: {len(train_data)}, Test samples: {len(test_data)}")
        
        # Prepare features and target
        X_train = train_data[feature_cols].values
        y_train = train_data[f'target_{forecast_horizon}h'].values
        X_test = test_data[feature_cols].values
        y_test = test_data[f'target_{forecast_horizon}h'].values
        
        # For each model
        for model_name, model in models.items():
            logger.info(f"\nEvaluating {model_name} model...")
            
            try:
                # Train model
                model.fit(X_train, y_train)
                
                # Predict
                y_pred = model.predict(X_test)
                
                # Ensure arrays have the same length
                min_len = min(len(y_test), len(y_pred))
                y_test_trimmed = y_test[:min_len]
                y_pred_trimmed = y_pred[:min_len]
                
                # Calculate metrics
                rmse = np.sqrt(mean_squared_error(y_test_trimmed, y_pred_trimmed))
                r2 = r2_score(y_test_trimmed, y_pred_trimmed)
                dir_acc = calculate_directional_accuracy(y_test_trimmed, y_pred_trimmed)
                
                logger.info(f"RMSE: {rmse:.4f}")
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
                    'rmse': rmse,
                    'r2': r2,
                    'directional_accuracy': dir_acc,
                    'train_samples': len(train_data),
                    'test_samples': len(test_data)
                })
                
                # Plot predictions vs actual
                plt.figure(figsize=(12, 6))
                plt.plot(test_data['time'][:min_len], y_test_trimmed, label='Actual')
                plt.plot(test_data['time'][:min_len], y_pred_trimmed, label=f'{model_name} Prediction')
                plt.title(f'Window {i+1} - {model_name} Prediction vs Actual')
                plt.xlabel('Time')
                plt.ylabel(target_col)
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.xticks(rotation=45)
                plt.tight_layout()
                
                # Save plot
                plot_path = os.path.join(PLOTS_DIR, f'window{i+1}_{model_name}_prediction.png')
                plt.savefig(plot_path)
                plt.close()
                
            except Exception as e:
                logger.error(f"Error evaluating {model_name} in window {i+1}: {str(e)}")
    
    # Convert results to DataFrame
    results_df = pd.DataFrame(results)
    
    if len(results_df) == 0:
        logger.warning("No valid results were produced during validation.")
        return None, None
    
    # Calculate average metrics per model
    avg_metrics = results_df.groupby('model').agg({
        'rmse': ['mean', 'std'],
        'r2': ['mean', 'std'],
        'directional_accuracy': ['mean', 'std']
    }).reset_index()
    
    # Flatten multi-level column names
    avg_metrics.columns = ['_'.join(col).strip('_') for col in avg_metrics.columns.values]
    
    logger.info("\nAverage Metrics by Model:")
    for _, row in avg_metrics.iterrows():
        logger.info(f"\n{row['model']}:")
        logger.info(f"  RMSE: {row['rmse_mean']:.4f} ± {row['rmse_std']:.4f}")
        logger.info(f"  R²: {row['r2_mean']:.4f} ± {row['r2_std']:.4f}")
        logger.info(f"  Dir Acc: {row['directional_accuracy_mean']:.2f}% ± {row['directional_accuracy_std']:.2f}%")
    
    # Save results
    ensure_dirs()
    results_path = os.path.join(RESULTS_DIR, 'walk_forward_validation_results.csv')
    results_df.to_csv(results_path, index=False)
    
    avg_path = os.path.join(RESULTS_DIR, 'walk_forward_validation_avg_metrics.csv')
    avg_metrics.to_csv(avg_path, index=False)
    
    logger.info(f"\nResults saved to {results_path}")
    logger.info(f"Average metrics saved to {avg_path}")
    
    # Create summary plots
    if len(results_df) > 0:
        # Plot RMSE by window for each model
        plt.figure(figsize=(15, 10))
        
        plt.subplot(3, 1, 1)
        for model in results_df['model'].unique():
            model_results = results_df[results_df['model'] == model]
            plt.plot(model_results['window'], model_results['rmse'], marker='o', label=model)
        plt.title('RMSE by Window')
        plt.xlabel('Window')
        plt.ylabel('RMSE')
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

def check_feature_leakage(df, target_col='close', forecast_horizon=24):
    """
    Check for potential feature leakage in the dataset
    
    Args:
        df: DataFrame with features
        target_col: Target column name
        forecast_horizon: Number of periods ahead to predict
        
    Returns:
        List of potentially leaky features
    """
    logger.info("Checking for potential feature leakage...")
    
    # Create target variable (future price)
    target = f'target_{forecast_horizon}h'
    if target not in df.columns:
        df[target] = df[target_col].shift(-forecast_horizon)
    
    # Get feature columns (exclude time and target)
    feature_cols = [col for col in df.columns if col not in ['time', target]]
    
    # Check for non-lagged features
    non_lagged = [col for col in feature_cols if 
                 ('return' in col.lower() or 'price' in col.lower() or target_col.lower() in col.lower()) and 
                 not any(f'lag{i}' in col.lower() for i in range(1, 1000)) and
                 not any(f'shift{i}' in col.lower() for i in range(1, 1000))]
    
    # Check for suspicious feature names
    suspicious_terms = ['future', 'next', 'ahead', 'target', 'tomorrow', 'predict']
    suspicious_names = [col for col in feature_cols if any(term in col.lower() for term in suspicious_terms)]
    
    # Check for high correlation with target
    high_corr_features = []
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            corr = df[col].corr(df[target])
            if abs(corr) > 0.95:  # Very high correlation might indicate leakage
                high_corr_features.append((col, corr))
    
    # Report findings
    leaky_features = []
    
    if non_lagged:
        logger.warning(f"Found {len(non_lagged)} non-lagged features that might cause leakage:")
        for col in non_lagged:
            logger.warning(f"  - {col}")
        leaky_features.extend(non_lagged)
    
    if suspicious_names:
        logger.warning(f"Found {len(suspicious_names)} features with suspicious names:")
        for col in suspicious_names:
            logger.warning(f"  - {col}")
        leaky_features.extend(suspicious_names)
    
    if high_corr_features:
        logger.warning(f"Found {len(high_corr_features)} features with suspiciously high correlation to target:")
        for col, corr in high_corr_features:
            logger.warning(f"  - {col}: correlation = {corr:.4f}")
        leaky_features.extend([col for col, _ in high_corr_features])
    
    # Remove duplicates
    leaky_features = list(set(leaky_features))
    
    if not leaky_features:
        logger.info("No potential feature leakage detected.")
    else:
        logger.warning(f"Total potential leaky features: {len(leaky_features)}")
        
    return leaky_features

def main():
    """
    Main function to demonstrate model validation
    """
    import argparse
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    import lightgbm as lgb
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Validate time series models')
    parser.add_argument('--data', type=str, default='data/preprocessed_data.csv',
                        help='Path to preprocessed data CSV file')
    parser.add_argument('--target', type=str, default='close',
                        help='Target column to predict')
    parser.add_argument('--horizon', type=int, default=24,
                        help='Forecast horizon in hours')
    parser.add_argument('--window', type=int, default=365,
                        help='Window size in days')
    parser.add_argument('--step', type=int, default=30,
                        help='Step size in days')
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
    
    # Check for feature leakage
    leaky_features = check_feature_leakage(df, target_col=args.target, forecast_horizon=args.horizon)
    
    if leaky_features:
        logger.warning("Consider removing these features or ensuring proper lagging")
        
        # Option to remove leaky features
        response = input("Do you want to remove potentially leaky features? (y/n): ")
        if response.lower() == 'y':
            # Preserve the target column even if it's identified as leaky
            if args.target in leaky_features:
                leaky_features.remove(args.target)
                logger.info(f"Preserved target column '{args.target}' for prediction")
            
            # Remove the leaky features
            df = df.drop(columns=leaky_features)
            logger.info(f"Removed {len(leaky_features)} potentially leaky features")
    
    # Initialize models
    models = {
        'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
        'GradientBoosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'LightGBM': lgb.LGBMRegressor(n_estimators=100, random_state=42)
    }
    
    # Run walk-forward validation
    results_df, avg_metrics = walk_forward_validation(
        df=df,
        models=models,
        target_col=args.target,
        forecast_horizon=args.horizon,
        window_size=args.window,
        step_size=args.step
    )
    
    if results_df is not None:
        logger.info("Validation completed successfully")
        
        # Find best model
        if 'r2_mean' in avg_metrics.columns:
            best_model_idx = avg_metrics['r2_mean'].idxmax()
            best_model = avg_metrics.loc[best_model_idx, 'model']
            best_r2 = avg_metrics.loc[best_model_idx, 'r2_mean']
            best_rmse = avg_metrics.loc[best_model_idx, 'rmse_mean']
            best_dir_acc = avg_metrics.loc[best_model_idx, 'directional_accuracy_mean']
            
            logger.info(f"\nBest model: {best_model}")
            logger.info(f"  R²: {best_r2:.4f}")
            logger.info(f"  RMSE: {best_rmse:.4f}")
            logger.info(f"  Directional Accuracy: {best_dir_acc:.2f}%")
    else:
        logger.error("Validation failed to produce results")

if __name__ == "__main__":
    main()