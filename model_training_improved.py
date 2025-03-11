import pandas as pd
import numpy as np
import os
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
import joblib
from datetime import datetime
from sklearn.model_selection import TimeSeriesSplit
from time_series_validation import time_series_cross_validation  # Move this import here

# Check for GPU availability and configure TensorFlow
print("Checking for GPU availability...")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Configure TensorFlow to use memory growth
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU is available: {len(gpus)} GPU(s) detected")
        print(f"GPU Name: {tf.test.gpu_device_name()}")
    except RuntimeError as e:
        print(f"GPU configuration error: {e}")
else:
    print("No GPU found. Using CPU for training.")

# Configuration
DATA_DIR = "data"
MODELS_DIR = "models"
PLOTS_DIR = "plots"
PREPROCESSED_DATA = "preprocessed_data.csv"
METRICS_FILE = "model_metrics.txt"
FORECAST_HORIZON = 24  # Predict 24 hours ahead
SEQUENCE_WINDOW = 168  # 7-day window for LSTM

def ensure_dirs():
    """Create necessary directories if they don't exist"""
    for directory in [DATA_DIR, MODELS_DIR, PLOTS_DIR]:
        if not os.path.exists(directory):
            os.makedirs(directory)

def prepare_data(df, target_col='close', forecast_horizon=FORECAST_HORIZON):
    """
    Prepare data for training by creating features and target
    
    Args:
        df: DataFrame with preprocessed data
        target_col: Column to predict
        forecast_horizon: Number of periods ahead to predict
        
    Returns:
        X_train, X_test, y_train, y_test, feature_names
    """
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
            print(f"Dropping non-numeric column: {col}")
    
    feature_cols = numeric_cols
    
    # Split into train and test (80/20)
    train_size = int(len(df) * 0.8)
    train_df = df.iloc[:train_size]
    test_df = df.iloc[train_size:]
    
    # Prepare features and target
    X_train = train_df[feature_cols].values
    y_train = train_df[f'target_{forecast_horizon}h'].values
    X_test = test_df[feature_cols].values
    y_test = test_df[f'target_{forecast_horizon}h'].values
    
    return X_train, X_test, y_train, y_test, feature_cols, train_df, test_df

def train_lightgbm_with_time_series_cv(X_train, y_train, feature_names, n_splits=5):
    """
    Train LightGBM model with time-series cross-validation
    
    Returns:
        Trained model
    """
    print("Training LightGBM model with time-series cross-validation...")
    
    # Create time-series split
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    # Parameters
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1
    }
    
    # Add GPU parameters if available
    if gpus:
        print("Using GPU for LightGBM training")
        params['device'] = 'gpu'
        params['gpu_platform_id'] = 0
        params['gpu_device_id'] = 0
        # Add these parameters to better utilize CUDA
        params['gpu_use_dp'] = False  # Use double precision for GPU
        params['max_bin'] = 63  # Smaller max_bin for GPU
        params['tree_learner'] = 'gpu'  # Use GPU for tree learning
        print("LightGBM GPU parameters configured")
    
    cv_scores = []
    
    for train_idx, val_idx in tscv.split(X_train):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        
        train_data = lgb.Dataset(X_tr, label=y_tr)
        valid_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        model = lgb.train(
            params,
            train_data,
            num_boost_round=1000,
            valid_sets=[valid_data],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50),
                lgb.log_evaluation(period=100)
            ]
        )
        
        # Evaluate on validation set
        y_pred = model.predict(X_val, num_iteration=model.best_iteration)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        cv_scores.append(rmse)
    
    print(f"Time-series CV scores: {cv_scores}")
    print(f"Mean RMSE: {np.mean(cv_scores):.4f}")
    
    # Train final model on all training data
    train_data = lgb.Dataset(X_train, label=y_train)
    final_model = lgb.train(
        params,
        train_data,
        num_boost_round=1000
    )
    
    # Save model
    model_path = os.path.join(MODELS_DIR, 'lightgbm_model.txt')
    final_model.save_model(model_path)
    print(f"LightGBM model saved to {model_path}")
    
    return final_model

def create_sequences(data, window=SEQUENCE_WINDOW):
    """
    Create sequences for LSTM model
    
    Args:
        data: Input data array
        window: Sequence length
        
    Returns:
        X, y arrays with sequences
    """
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i+window])
        y.append(data[i+window])
    return np.array(X), np.array(y)

def prepare_lstm_data(train_df, test_df, feature_cols, target_col, window=SEQUENCE_WINDOW):
    """
    Prepare data for LSTM model
    
    Returns:
        X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm, scaler
    """
    # Scale features for LSTM
    scaler = MinMaxScaler()
    
    # Fill NaN values before scaling
    train_data = train_df[feature_cols].fillna(0)
    test_data = test_df[feature_cols].fillna(0)
    
    train_scaled = scaler.fit_transform(train_data)
    test_scaled = scaler.transform(test_data)
    
    # Scale target separately
    target_scaler = MinMaxScaler()
    train_target = target_scaler.fit_transform(train_df[[target_col]])
    test_target = target_scaler.transform(test_df[[target_col]])
    
    # Create sequences
    X_train_lstm, y_train_lstm = create_sequences(train_scaled, window)
    X_test_lstm, y_test_lstm = create_sequences(test_scaled, window)
    
    # Reshape target to match model output
    y_train_lstm = train_target[window:].reshape(-1)
    y_test_lstm = test_target[window:].reshape(-1)
    
    return X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm, target_scaler

def train_stateful_lstm(X_train, X_test, y_train, y_test, n_features, batch_size=32, window=SEQUENCE_WINDOW):
    """
    Train a stateful LSTM model
    
    Returns:
        Trained model, predictions
    """
    print("Training stateful LSTM model...")
    
    # Adjust data for batch size (must be divisible by batch_size for stateful LSTM)
    train_samples = (len(X_train) // batch_size) * batch_size
    test_samples = (len(X_test) // batch_size) * batch_size
    
    X_train = X_train[:train_samples]
    y_train = y_train[:train_samples]
    X_test = X_test[:test_samples]
    y_test = y_test[:test_samples]
    
    # Define model
    model = Sequential()
    model.add(LSTM(64, batch_input_shape=(batch_size, window, n_features), stateful=True))
    model.add(Dropout(0.2))
    model.add(Dense(1))
    
    # Compile model with optimized settings for GPU
    if gpus:
        print("Using GPU for LSTM training")
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    else:
        optimizer = 'adam'
    
    model.compile(optimizer=optimizer, loss='mse')
    
    # Early stopping
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    # Train model with larger batch size for GPU and reset states between epochs
    epochs = 100
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 10
    best_weights = None
    
    for epoch in range(epochs):
        # Train on batches
        model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=1,
            verbose=1,
            shuffle=False  # No shuffling for stateful LSTM
        )
        
        # Reset states after each epoch
        model.reset_states()
        
        # Validate
        val_loss = model.evaluate(
            X_test, y_test,
            batch_size=batch_size,
            verbose=0
        )
        
        print(f"Epoch {epoch+1}/{epochs}, val_loss: {val_loss:.6f}")
        
        # Check if this is the best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = model.get_weights()
            patience_counter = 0
            print(f"New best model with val_loss: {val_loss:.6f}")
        else:
            patience_counter += 1
            
        # Early stopping
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
            
        # Reset states before next epoch
        model.reset_states()
    
    # Restore best weights
    if best_weights is not None:
        model.set_weights(best_weights)
    
    # Make predictions (need to reset batch size for inference if different)
    # Create a separate model with batch_size=1 for prediction
    inference_model = Sequential()
    inference_model.add(LSTM(64, batch_input_shape=(1, window, n_features), stateful=True))
    inference_model.add(Dropout(0.2))
    inference_model.add(Dense(1))
    
    # Copy weights from trained model
    inference_model.set_weights(model.get_weights())
    inference_model.compile(optimizer=optimizer, loss='mse')
    
    # Make predictions one by one (stateful)
    y_pred = []
    for i in range(test_samples):
        # Reshape to batch_size=1
        x = X_test[i].reshape(1, window, n_features)
        pred = inference_model.predict(x, verbose=0)
        y_pred.append(pred[0, 0])
        
        # Reset states every batch_size samples to match training
        if (i + 1) % batch_size == 0:
            inference_model.reset_states()
    
    y_pred = np.array(y_pred)
    
    # Save model
    model_path = os.path.join(MODELS_DIR, 'lstm_model.h5')
    model.save(model_path)
    print(f"LSTM model saved to {model_path}")
    
    return model, y_pred

def evaluate_model(y_true, y_pred, model_name):
    """
    Evaluate model performance
    
    Returns:
        Dictionary of metrics
    """
    # Handle NaN values
    y_true = np.nan_to_num(y_true, nan=0.0)
    y_pred = np.nan_to_num(y_pred, nan=0.0)
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    metrics = {
        'model': model_name,
        'rmse': rmse,
        'mae': mae,
        'r2': r2
    }
    
    return metrics

def analyze_feature_importance(model, X_test, feature_names):
    """
    Analyze feature importance using SHAP values
    
    Returns:
        Top 10 feature names
    """
    print("Analyzing feature importance with SHAP...")
    
    # Calculate SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # Get mean absolute SHAP values for feature importance
    importance = np.abs(shap_values).mean(0)
    
    # Create DataFrame with feature names and importance
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    })
    
    # Sort by importance
    importance_df = importance_df.sort_values('Importance', ascending=False)
    
    # Save top 10 features
    top_10_features = importance_df.head(10)
    top_10_features.to_csv(os.path.join(DATA_DIR, 'top_10_features.csv'), index=False)
    
    # Plot feature importance
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'shap_summary.png'))
    plt.close()
    
    # Plot top 10 features
    plt.figure(figsize=(10, 6))
    plt.barh(top_10_features['Feature'], top_10_features['Importance'])
    plt.xlabel('Mean |SHAP value|')
    plt.title('Top 10 Features by Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'top_10_features.png'))
    plt.close()
    
    return top_10_features['Feature'].tolist()

def main():
    """Main function to train and evaluate models"""
    ensure_dirs()
    
    # Load preprocessed data
    data_path = os.path.join(DATA_DIR, PREPROCESSED_DATA)
    if not os.path.exists(data_path):
        print(f"Error: Preprocessed data not found at {data_path}")
        return
        
    df = pd.read_csv(data_path, parse_dates=['time'])
    print(f"Loaded {len(df)} records from {data_path}")
    
    # Prepare data for training
    X_train, X_test, y_train, y_test, feature_names, train_df, test_df = prepare_data(df)
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    
    # Train LightGBM model with time-series CV
    lgb_model = train_lightgbm_with_time_series_cv(X_train, y_train, feature_names)
    
    # Make predictions with LightGBM
    lgb_pred = lgb_model.predict(X_test)
    
    # Analyze feature importance
    top_features = analyze_feature_importance(lgb_model, X_test, feature_names)
    print(f"Top 10 features: {top_features}")
    
    # Prepare data for LSTM
    target_col = f'target_{FORECAST_HORIZON}h'
    X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm, target_scaler = prepare_lstm_data(
        train_df, test_df, feature_names, target_col
    )
    
    # Check for NaN values
    if np.isnan(X_train_lstm).any() or np.isnan(y_train_lstm).any():
        print("Warning: NaN values found in LSTM training data. Filling with zeros.")
        X_train_lstm = np.nan_to_num(X_train_lstm, nan=0.0)
        y_train_lstm = np.nan_to_num(y_train_lstm, nan=0.0)
    
    if np.isnan(X_test_lstm).any() or np.isnan(y_test_lstm).any():
        print("Warning: NaN values found in LSTM test data. Filling with zeros.")
        X_test_lstm = np.nan_to_num(X_test_lstm, nan=0.0)
        y_test_lstm = np.nan_to_num(y_test_lstm, nan=0.0)
    
    # Train stateful LSTM model
    lstm_model, lstm_pred = train_stateful_lstm(
        X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm, len(feature_names)
    )
    
    # Inverse transform predictions for proper evaluation
    lstm_pred_original = target_scaler.inverse_transform(lstm_pred.reshape(-1, 1)).flatten()
    y_test_original = target_scaler.inverse_transform(y_test_lstm.reshape(-1, 1)).flatten()
    
    # Fix length mismatch by ensuring arrays have the same length
    min_len = min(len(y_test_original), len(lstm_pred_original))
    y_test_original = y_test_original[:min_len]
    lstm_pred_original = lstm_pred_original[:min_len]
    
    # Evaluate models
    lgb_metrics = evaluate_model(y_test, lgb_pred, 'LightGBM')
    lstm_metrics = evaluate_model(y_test_original, lstm_pred_original, 'Stateful LSTM')
    
    # Print metrics
    print("\nModel Evaluation Metrics:")
    print(f"LightGBM - RMSE: {lgb_metrics['rmse']:.4f}, MAE: {lgb_metrics['mae']:.4f}, R²: {lgb_metrics['r2']:.4f}")
    print(f"LSTM - RMSE: {lstm_metrics['rmse']:.4f}, MAE: {lstm_metrics['mae']:.4f}, R²: {lstm_metrics['r2']:.4f}")
    
    # Save metrics to file
    with open(os.path.join(MODELS_DIR, METRICS_FILE), 'w') as f:
        f.write("Model Evaluation Metrics\n")
        f.write("=======================\n\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("LightGBM Model:\n")
        f.write(f"  RMSE: {lgb_metrics['rmse']:.6f}\n")
        f.write(f"  MAE: {lgb_metrics['mae']:.6f}\n")
        f.write(f"  R²: {lgb_metrics['r2']:.6f}\n\n")
        f.write("Stateful LSTM Model:\n")
        f.write(f"  RMSE: {lstm_metrics['rmse']:.6f}\n")
        f.write(f"  MAE: {lstm_metrics['mae']:.6f}\n")
        f.write(f"  R²: {lstm_metrics['r2']:.6f}\n")
    
    # Plot predictions
    plt.figure(figsize=(12, 6))
    plt.plot(test_df['time'].iloc[:len(y_test)], y_test, label='Actual', alpha=0.7)
    plt.plot(test_df['time'].iloc[:len(lgb_pred)], lgb_pred, label='LightGBM', alpha=0.7)
    plt.title('Gold Price Prediction - LightGBM')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'lightgbm_prediction.png'))
    plt.close()
    
    # Plot LSTM predictions
    plt.figure(figsize=(12, 6))
    plt.plot(test_df['time'].iloc[SEQUENCE_WINDOW:SEQUENCE_WINDOW+len(y_test_original)], 
             y_test_original, label='Actual', alpha=0.7)
    plt.plot(test_df['time'].iloc[SEQUENCE_WINDOW:SEQUENCE_WINDOW+len(lstm_pred_original)], 
             lstm_pred_original, label='LSTM', alpha=0.7)
    plt.title('Gold Price Prediction - Stateful LSTM')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'lstm_prediction.png'))
    plt.close()
    
    print(f"Results saved to {MODELS_DIR}/{METRICS_FILE}")
    print(f"Plots saved to {PLOTS_DIR}/")
    
    # Add this section to run time-series cross-validation
    print("\n\nRunning time-series cross-validation...")
    try:
        results_df, avg_metrics = time_series_cross_validation(df)
        print("Time-series cross-validation completed successfully")
    except Exception as e:
        print(f"Error during time-series cross-validation: {e}")

if __name__ == "__main__":
    main()