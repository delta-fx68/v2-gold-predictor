import pandas as pd
import numpy as np
import os
from statsmodels.tsa.stattools import coint
from scipy.fft import fft

# Configuration
DATA_DIR = "data"
RAW_DATA = "XAUUSD_H1.csv"
PREPROCESSED_DATA = "preprocessed_data.csv"

def preprocess_gold_data():
    """
    Preprocess raw gold price data:
    1. Convert raw gold prices to log returns
    2. Lag macroeconomic features by 1 day
    3. Replace OHLC with engineered features
    4. Remove GLD price/volume data
    5. Add time-series specific features
    """
    print("Starting data preprocessing...")
    
    # Ensure data directory exists
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    # Load raw data
    data_path = os.path.join(DATA_DIR, RAW_DATA)
    if not os.path.exists(data_path):
        print(f"Error: Raw data not found at {data_path}")
        return
    
    df = pd.read_csv(data_path, parse_dates=['time'])
    print(f"Loaded {len(df)} records from {data_path}")
    
    # 1. Convert raw gold prices to log returns
    # Calculate log returns for close price
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # Add autoregressive features (lagged returns)
    print("Adding autoregressive features...")
    for lag in [1, 24, 168]:  # 1h, 24h, 7d
        df[f'return_lag_{lag}'] = df['log_return'].shift(lag)
    
    # 2. Lag macroeconomic features by 1 day (24 hours)
    macro_features = ['treasury_10y_yield', 'fed_funds_rate']
    for feature in macro_features:
        if feature in df.columns:
            df[f'{feature}_lag1'] = df[feature].shift(24)  # Assuming hourly data, shift by 24 hours
            # Drop the original column
            df = df.drop(columns=[feature])
    
    # 3. Replace OHLC with engineered features
    # Calculate volatility range (high-low)/open
    df['volatility_range'] = (df['high'] - df['low']) / df['open']
    
    # Calculate normalized close (close relative to day's range)
    df['normalized_close'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)  # Add small epsilon to avoid division by zero
    
    # Calculate hourly return
    df['hourly_return'] = df['close'].pct_change()
    
    # 4. Remove GLD price/volume data
    gld_columns = [col for col in df.columns if col.startswith('GLD')]
    df = df.drop(columns=gld_columns)
    
    # 5. Add time-series specific features
    # Calculate momentum features (24h and 72h rolling mean of log returns)
    print("Calculating momentum features...")
    df['momentum_24h'] = df['log_return'].rolling(window=24).mean()
    df['momentum_72h'] = df['log_return'].rolling(window=72).mean()
    
    # Fourier transforms for daily/weekly seasonality
    print("Adding seasonality features...")
    # Create hour of day and day of week features
    df['hour'] = pd.to_datetime(df['time']).dt.hour
    df['day_of_week'] = pd.to_datetime(df['time']).dt.dayofweek
    
    # Create Fourier features for daily seasonality (24-hour cycle)
    hours_in_day = 24
    df['daily_sin'] = np.sin(2 * np.pi * df['hour'] / hours_in_day)
    df['daily_cos'] = np.cos(2 * np.pi * df['hour'] / hours_in_day)
    
    # Create Fourier features for weekly seasonality (7-day cycle)
    days_in_week = 7
    df['weekly_sin'] = np.sin(2 * np.pi * df['day_of_week'] / days_in_week)
    df['weekly_cos'] = np.cos(2 * np.pi * df['day_of_week'] / days_in_week)
    
    # Keep the original close price for target creation
    # But drop other OHLC columns
    ohlc_columns = ['open', 'high', 'low']
    df = df.drop(columns=ohlc_columns)
    
    # Drop rows with NaN values (from lag and return calculations)
    df = df.dropna()
    
    # Save preprocessed data
    output_path = os.path.join(DATA_DIR, PREPROCESSED_DATA)
    df.to_csv(output_path, index=False)
    print(f"Preprocessed data saved to {output_path}")
    print(f"Final dataset shape: {df.shape}")
    
    # Print feature list
    print("Features in preprocessed dataset:")
    for col in df.columns:
        print(f"  - {col}")
    
    return df

if __name__ == "__main__":
    preprocess_gold_data()