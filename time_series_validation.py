import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, r2_score
import lightgbm as lgb
from tensorflow.keras.models import load_model
import joblib

# Configuration
DATA_DIR = "data"
MODELS_DIR = "models"
RESULTS_DIR = "results"
PREPROCESSED_DATA = "preprocessed_data.csv"

def ensure_dirs():
    """Create necessary directories if they don't exist"""
    for directory in [DATA_DIR, MODELS_DIR, RESULTS_DIR]:
        if not os.path.exists(directory):
            os.makedirs(directory)

def calculate_directional_accuracy(y_true, y_pred):
    """
    Calculate directional accuracy (percentage of correct direction predictions)
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Directional accuracy as percentage
    """
    # Calculate direction of movement
    true_direction = np.sign(np.diff(y_true))
    pred_direction = np.sign(np.diff(y_pred))
    
    # Count correct directions (ignoring zeros)
    non_zero_idx = (true_direction != 0)
    if sum(non_zero_idx) == 0:
        return 0.0  # No direction changes
    
    correct_directions = np.sum(true_direction[non_zero_idx] == pred_direction[non_zero_idx])
    directional_accuracy = correct_directions / sum(non_zero_idx) * 100
    
    return directional_accuracy

def train_arima_baseline(train_data, order=(5,1,0)):
    """
    Train ARIMA model on log returns as a baseline
    
    Args:
        train_data: Training data with 'log_return' column
        order: ARIMA order (p,d,q)
        
    Returns:
        Trained ARIMA model
    """
    # Get log returns and drop NaN values
    log_returns = train_data['log_return'].dropna()
    
    # Train ARIMA model
    model = ARIMA(log_returns, order=order)
    model_fit = model.fit()
    
    return model_fit

def predict_arima(model, steps):
    """
    Generate predictions from ARIMA model
    
    Args:
        model: Trained ARIMA model
        steps: Number of steps to forecast
        
    Returns:
        Predicted log returns
    """
    # Generate forecast
    forecast = model.forecast(steps=steps)
    return forecast

def time_series_cross_validation(df, models=['arima', 'lightgbm', 'lstm'], n_folds=5):
    """
    Perform time-series cross-validation with sliding window
    
    Args:
        df: DataFrame with time-indexed data
        models: List of models to evaluate
        n_folds: Number of validation folds
        
    Returns:
        DataFrame with validation results
    """
    print("Starting time-series cross-validation...")
    
    # Ensure data is sorted by time
    df = df.sort_values('time')
    
    # Convert time to datetime if it's not already
    if not pd.api.types.is_datetime64_any_dtype(df['time']):
        df['time'] = pd.to_datetime(df['time'])
    
    # Calculate time periods
    train_years = 3
    test_months = 3
    shift_months = 1
    
    # Calculate total required data span
    total_span = train_years * 12 + (n_folds - 1) * shift_months + test_months
    print(f"Required data span: {total_span} months")
    
    # Check if we have enough data
    data_span = (df['time'].max() - df['time'].min()).days / 30.44  # Approximate months
    print(f"Available data span: {data_span:.1f} months")
    
    if data_span < total_span:
        print(f"Warning: Not enough data for {n_folds} folds. Reducing to maximum possible.")
        n_folds = max(1, int((data_span - train_years * 12 - test_months) / shift_months) + 1)
        print(f"Adjusted to {n_folds} folds")
    
    # Initialize results storage
    results = []
    
    # For each fold
    for fold in range(n_folds):
        print(f"\nProcessing fold {fold+1}/{n_folds}")
        
        # Calculate fold time boundaries
        test_end_date = df['time'].max() - timedelta(days=30.44 * shift_months * fold)
        test_start_date = test_end_date - timedelta(days=30.44 * test_months)
        train_start_date = test_start_date - timedelta(days=365.25 * train_years)
        
        print(f"Train period: {train_start_date.strftime('%Y-%m-%d')} to {test_start_date.strftime('%Y-%m-%d')}")
        print(f"Test period: {test_start_date.strftime('%Y-%m-%d')} to {test_end_date.strftime('%Y-%m-%d')}")
        
        # Split data
        train_mask = (df['time'] >= train_start_date) & (df['time'] < test_start_date)
        test_mask = (df['time'] >= test_start_date) & (df['time'] <= test_end_date)
        
        train_data = df[train_mask].copy()
        test_data = df[test_mask].copy()
        
        # Check if we have enough data
        if len(train_data) < 100 or len(test_data) < 10:
            print(f"Warning: Not enough data in fold {fold+1}. Skipping.")
            continue
            
        print(f"Train samples: {len(train_data)}, Test samples: {len(test_data)}")
        
        # For each model
        for model_name in models:
            print(f"\nEvaluating {model_name} model...")
            
            # Train and evaluate model
            if model_name == 'arima':
                # Train ARIMA on log returns as baseline
                arima_model = train_arima_baseline(train_data)
                
                # Predict log returns
                forecast_steps = len(test_data)
                log_return_pred = predict_arima(arima_model, forecast_steps)
                
                # Calculate metrics on log returns
                y_true = test_data['log_return'].values
                y_pred = log_return_pred.values
                
                # Handle potential length mismatch
                min_len = min(len(y_true), len(y_pred))
                y_true = y_true[:min_len]
                y_pred = y_pred[:min_len]
                
            elif model_name == 'lightgbm':
                # Use your existing LightGBM training code
                from model_training_improved import prepare_data, train_lightgbm_with_time_series_cv
                
                # Prepare features and target
                X_train, _, y_train, _, feature_names, _, _ = prepare_data(train_data)
                _, X_test, _, y_test, _, _, _ = prepare_data(test_data)
                
                # Train model
                lgb_model = train_lightgbm_with_time_series_cv(X_train, y_train, feature_names, n_splits=3)
                
                # Predict
                y_true = y_test
                y_pred = lgb_model.predict(X_test)
                
            elif model_name == 'lstm':
                # Use your existing LSTM training code
                from model_training_improved import (
                    prepare_data, prepare_lstm_data, train_stateful_lstm, SEQUENCE_WINDOW, FORECAST_HORIZON
                )
                
                # Prepare data
                X_train, _, y_train, _, feature_names, train_df_fold, _ = prepare_data(train_data)
                _, X_test, _, y_test, _, _, test_df_fold = prepare_data(test_data)
                
                # Prepare LSTM data
                target_col = f'target_{FORECAST_HORIZON}h'
                X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm, target_scaler = prepare_lstm_data(
                    train_df_fold, test_df_fold, feature_names, target_col
                )
                
                # Check for NaN values
                X_train_lstm = np.nan_to_num(X_train_lstm, nan=0.0)
                y_train_lstm = np.nan_to_num(y_train_lstm, nan=0.0)
                X_test_lstm = np.nan_to_num(X_test_lstm, nan=0.0)
                y_test_lstm = np.nan_to_num(y_test_lstm, nan=0.0)
                
                # Train model
                _, lstm_pred = train_stateful_lstm(
                    X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm, len(feature_names)
                )
                
                # Inverse transform predictions
                y_pred = target_scaler.inverse_transform(lstm_pred.reshape(-1, 1)).flatten()
                y_true = target_scaler.inverse_transform(y_test_lstm.reshape(-1, 1)).flatten()
                
                # Ensure arrays have the same length before calculating metrics
                min_len = min(len(y_true), len(y_pred))
                if min_len > 0:
                    y_true = y_true[:min_len]
                    y_pred = y_pred[:min_len]
                    print(f"Adjusted arrays to length {min_len} for metric calculation")
                else:
                    print("Warning: Empty prediction arrays. Skipping this model.")
                    continue
            
            else:
                print(f"Unknown model: {model_name}")
                continue
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred)
            dir_acc = calculate_directional_accuracy(y_true, y_pred)
            
            print(f"RMSE: {rmse:.4f}")
            print(f"R²: {r2:.4f}")
            print(f"Directional Accuracy: {dir_acc:.2f}%")
            
            # Store results
            results.append({
                'fold': fold + 1,
                'model': model_name,
                'train_start': train_start_date,
                'train_end': test_start_date,
                'test_start': test_start_date,
                'test_end': test_end_date,
                'rmse': rmse,
                'r2': r2,
                'directional_accuracy': dir_acc,
                'train_samples': len(train_data),
                'test_samples': len(test_data)
            })
            
            # Plot predictions vs actual
            plt.figure(figsize=(12, 6))
            plt.plot(range(len(y_true)), y_true, label='Actual')
            plt.plot(range(len(y_pred)), y_pred, label=f'{model_name} Prediction')
            plt.title(f'Fold {fold+1} - {model_name} Prediction vs Actual')
            plt.xlabel('Time Steps')
            plt.ylabel('Value')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            # Save plot
            plot_path = os.path.join(RESULTS_DIR, f'fold{fold+1}_{model_name}_prediction.png')
            plt.savefig(plot_path)
            plt.close()
    
    # Convert results to DataFrame
    results_df = pd.DataFrame(results)
    
    # Calculate average metrics per model
    avg_metrics = results_df.groupby('model').agg({
        'rmse': 'mean',
        'r2': 'mean',
        'directional_accuracy': 'mean'
    }).reset_index()
    
    print("\nAverage Metrics by Model:")
    print(avg_metrics)
    
    # Save results
    results_path = os.path.join(RESULTS_DIR, 'time_series_cv_results.csv')
    results_df.to_csv(results_path, index=False)
    
    avg_path = os.path.join(RESULTS_DIR, 'time_series_cv_avg_metrics.csv')
    avg_metrics.to_csv(avg_path, index=False)
    
    print(f"\nResults saved to {results_path}")
    print(f"Average metrics saved to {avg_path}")
    
    return results_df, avg_metrics

def main():
    """Main function to run time-series cross-validation"""
    ensure_dirs()
    
    # Load preprocessed data
    data_path = os.path.join(DATA_DIR, PREPROCESSED_DATA)
    if not os.path.exists(data_path):
        print(f"Error: Preprocessed data not found at {data_path}")
        return
        
    df = pd.read_csv(data_path, parse_dates=['time'])
    print(f"Loaded {len(df)} records from {data_path}")
    
    # Run time-series cross-validation
    results_df, avg_metrics = time_series_cross_validation(df)
    
    # Create summary plot
    plt.figure(figsize=(15, 10))
    
    # Plot RMSE
    plt.subplot(3, 1, 1)
    for model in avg_metrics['model'].unique():
        model_results = results_df[results_df['model'] == model]
        plt.plot(model_results['fold'], model_results['rmse'], marker='o', label=model)
    plt.title('RMSE by Fold')
    plt.xlabel('Fold')
    plt.ylabel('RMSE')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot R²
    plt.subplot(3, 1, 2)
    for model in avg_metrics['model'].unique():
        model_results = results_df[results_df['model'] == model]
        plt.plot(model_results['fold'], model_results['r2'], marker='o', label=model)
    plt.title('R² by Fold')
    plt.xlabel('Fold')
    plt.ylabel('R²')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot Directional Accuracy
    plt.subplot(3, 1, 3)
    for model in avg_metrics['model'].unique():
        model_results = results_df[results_df['model'] == model]
        plt.plot(model_results['fold'], model_results['directional_accuracy'], marker='o', label=model)
    plt.title('Directional Accuracy by Fold')
    plt.xlabel('Fold')
    plt.ylabel('Directional Accuracy (%)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'time_series_cv_summary.png'))
    plt.close()
    
    print(f"Summary plot saved to {os.path.join(RESULTS_DIR, 'time_series_cv_summary.png')}")

if __name__ == "__main__":
    main()