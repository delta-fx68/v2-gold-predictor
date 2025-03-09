import pandas as pd
import numpy as np
import os
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
import joblib
from datetime import datetime

# Configuration
DATA_DIR = "data"
MODELS_DIR = "models"
PLOTS_DIR = "plots"
PREPROCESSED_DATA = "preprocessed_data.csv"
METRICS_FILE = "baseline_metrics.txt"
FORECAST_HORIZON = 24  # Predict 24 hours ahead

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

def train_lightgbm(X_train, X_test, y_train, y_test, feature_names):
    """
    Train LightGBM model with early stopping
    
    Returns:
        Trained model, predictions, feature importances
    """
    print("Training LightGBM model...")
    
    # Create dataset for LightGBM
    train_data = lgb.Dataset(X_train, label=y_train)
    valid_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
    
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
    
    # Train with early stopping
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
    
    # Make predictions
    y_pred = model.predict(X_test, num_iteration=model.best_iteration)
    
    # Save model
    model_path = os.path.join(MODELS_DIR, 'lightgbm_model.txt')
    model.save_model(model_path)
    print(f"LightGBM model saved to {model_path}")
    
    return model, y_pred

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

def prepare_lstm_data(train_df, test_df, feature_cols, target_col, sequence_length=24):
    """
    Prepare data for LSTM model
    
    Returns:
        X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm
    """
    # Scale features for LSTM
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_df[feature_cols])
    test_scaled = scaler.transform(test_df[feature_cols])
    
    # Create sequences
    X_train_lstm, y_train_lstm = [], []
    for i in range(len(train_scaled) - sequence_length):
        X_train_lstm.append(train_scaled[i:i+sequence_length])
        y_train_lstm.append(train_df[target_col].iloc[i+sequence_length])
    
    X_test_lstm, y_test_lstm = [], []
    for i in range(len(test_scaled) - sequence_length):
        X_test_lstm.append(test_scaled[i:i+sequence_length])
        y_test_lstm.append(test_df[target_col].iloc[i+sequence_length])
    
    # Convert to numpy arrays
    X_train_lstm = np.array(X_train_lstm)
    y_train_lstm = np.array(y_train_lstm)
    X_test_lstm = np.array(X_test_lstm)
    y_test_lstm = np.array(y_test_lstm)
    
    return X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm

def train_lstm(X_train, X_test, y_train, y_test, n_features):
    """
    Train a simple LSTM model
    
    Returns:
        Trained model, predictions
    """
    print("Training LSTM model...")
    
    # Define model
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], n_features)))
    model.add(Dropout(0.2))
    model.add(LSTM(50))
    model.add(Dropout(0.2))
    model.add(Dense(1))
    
    # Compile model
    model.compile(optimizer='adam', loss='mse')
    
    # Early stopping
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    # Train model
    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=32,
        validation_data=(X_test, y_test),
        callbacks=[early_stop],
        verbose=1
    )
    
    # Make predictions
    y_pred = model.predict(X_test).flatten()
    
    # Save model
    model_path = os.path.join(MODELS_DIR, 'lstm_model.h5')
    model.save(model_path)
    print(f"LSTM model saved to {model_path}")
    
    # Plot training history
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('LSTM Training History')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(PLOTS_DIR, 'lstm_training_history.png'))
    plt.close()
    
    return model, y_pred

def evaluate_model(y_true, y_pred, model_name):
    """
    Evaluate model performance
    
    Returns:
        Dictionary of metrics
    """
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
    
    # Prepare data
    X_train, X_test, y_train, y_test, feature_names, train_df, test_df = prepare_data(df)
    print(f"Prepared data with {len(feature_names)} features")
    
    # Train LightGBM model
    lgb_model, lgb_pred = train_lightgbm(X_train, X_test, y_train, y_test, feature_names)
    
    # Analyze feature importance
    top_features = analyze_feature_importance(lgb_model, X_test, feature_names)
    print(f"Top 10 features: {', '.join(top_features)}")
    
    # Evaluate LightGBM
    lgb_metrics = evaluate_model(y_test, lgb_pred, 'LightGBM')
    print(f"LightGBM RMSE: {lgb_metrics['rmse']:.4f}, MAE: {lgb_metrics['mae']:.4f}, R²: {lgb_metrics['r2']:.4f}")
    
    # Prepare data for LSTM
    target_col = f'target_{FORECAST_HORIZON}h'
    X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm = prepare_lstm_data(
        train_df, test_df, feature_names, target_col
    )
    
    # Train LSTM model
    lstm_model, lstm_pred = train_lstm(X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm, len(feature_names))
    
    # Evaluate LSTM
    lstm_metrics = evaluate_model(y_test_lstm, lstm_pred, 'LSTM')
    print(f"LSTM RMSE: {lstm_metrics['rmse']:.4f}, MAE: {lstm_metrics['mae']:.4f}, R²: {lstm_metrics['r2']:.4f}")
    
    # Save metrics to file
    metrics_path = os.path.join(DATA_DIR, METRICS_FILE)
    with open(metrics_path, 'w') as f:
        f.write(f"Gold Price Prediction Model Comparison\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Forecast Horizon: {FORECAST_HORIZON} hours\n\n")
        
        f.write(f"LightGBM Metrics:\n")
        f.write(f"  RMSE: {lgb_metrics['rmse']:.4f}\n")
        f.write(f"  MAE: {lgb_metrics['mae']:.4f}\n")
        f.write(f"  R²: {lgb_metrics['r2']:.4f}\n\n")
        
        f.write(f"LSTM Metrics:\n")
        f.write(f"  RMSE: {lstm_metrics['rmse']:.4f}\n")
        f.write(f"  MAE: {lstm_metrics['mae']:.4f}\n")
        f.write(f"  R²: {lstm_metrics['r2']:.4f}\n\n")
        
        f.write(f"Top 10 Features (SHAP Analysis):\n")
        for i, feature in enumerate(top_features, 1):
            f.write(f"  {i}. {feature}\n")
    
    print(f"Metrics saved to {metrics_path}")
    
    # Plot predictions vs actual
    plt.figure(figsize=(12, 6))
    plt.plot(y_test, label='Actual')
    plt.plot(lgb_pred, label='LightGBM')
    plt.plot(lstm_pred[:len(y_test)], label='LSTM')
    plt.title(f'Gold Price Prediction ({FORECAST_HORIZON}h Forecast)')
    plt.xlabel('Test Sample')
    plt.ylabel('Price')
    plt.legend()
    plt.savefig(os.path.join(PLOTS_DIR, 'model_comparison.png'))
    plt.close()

if __name__ == "__main__":
    main()