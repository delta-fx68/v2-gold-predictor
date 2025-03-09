import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import RobustScaler, StandardScaler
import joblib
from datetime import datetime

# Configuration
DATA_DIR = "data"
HOURLY_PRICE_FILE = "XAUUSD_H1.csv"
TECHNICAL_INDICATORS_FILE = "technical_indicators.csv"
MACRO_DATA_FILE = "macro_data.csv"  # Assuming you have macro economic data
SENTIMENT_FILE = "news_sentiment.csv"
OUTPUT_FILE = "preprocessed_data.csv"
SCALERS_DIR = os.path.join(DATA_DIR, "scalers")

# Price-related columns to scale with RobustScaler (excluding gold prices)
PRICE_COLUMNS = ['volume', 'atr_14', 'return_1h', 'return_24h', 'return_7d']  # Removed open, high, low, close

# Macro columns to standardize with Z-score
MACRO_COLUMNS = ['gold_spx_corr', 'interest_rate', 'inflation_rate', 'usd_index']

# Sentiment columns to scale to [-1, +1]
SENTIMENT_COLUMNS = ['sentiment_score', 'sentiment_momentum']

def ensure_dirs():
    """Create necessary directories if they don't exist"""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    if not os.path.exists(SCALERS_DIR):
        os.makedirs(SCALERS_DIR)

def preprocess_data(train_end_date=None):
    """
    Preprocess data with appropriate scaling techniques
    
    Args:
        train_end_date: Optional date string (YYYY-MM-DD) to split train/test data
                        If None, uses 80% of data for training
    
    Returns:
        DataFrame with preprocessed data
    """
    try:
        # Load technical indicators (which should include price data)
        tech_path = os.path.join(DATA_DIR, TECHNICAL_INDICATORS_FILE)
        if not os.path.exists(tech_path):
            print(f"Error: Technical indicators file not found at {tech_path}")
            return None
            
        print(f"Loading technical indicators from {tech_path}...")
        df = pd.read_csv(tech_path, parse_dates=['time'])
        print(f"Loaded {len(df)} records")
        
        # Ensure data is sorted by time
        df = df.sort_values('time')
        
        # Determine train/test split
        if train_end_date:
            train_end = pd.to_datetime(train_end_date)
        else:
            # Use 80% of data for training
            train_size = int(len(df) * 0.8)
            train_end = df.iloc[train_size]['time']
        
        print(f"Using data up to {train_end} for fitting scalers")
        
        # Create train mask
        train_mask = df['time'] <= train_end
        
        # 1. Scale price data using RobustScaler
        price_columns = [col for col in PRICE_COLUMNS if col in df.columns]
        if price_columns:
            print(f"Scaling price columns with RobustScaler: {price_columns}")
            price_scaler = RobustScaler()
            # Fit scaler only on training data to avoid look-ahead bias
            price_scaler.fit(df.loc[train_mask, price_columns])
            
            # Transform all data
            df.loc[:, price_columns] = price_scaler.transform(df[price_columns])
            
            # Save scaler for future use
            joblib.dump(price_scaler, os.path.join(SCALERS_DIR, 'price_scaler.pkl'))
        
        # 2. Load and preprocess macro data if available
        macro_path = os.path.join(DATA_DIR, MACRO_DATA_FILE)
        if os.path.exists(macro_path):
            print(f"Loading macro data from {macro_path}...")
            macro_df = pd.read_csv(macro_path, parse_dates=['time'])
            
            # Merge with main dataframe
            df = pd.merge_asof(df, macro_df, on='time', direction='backward')
            
            # Standardize macro columns
            macro_columns = [col for col in MACRO_COLUMNS if col in df.columns]
            if macro_columns:
                print(f"Standardizing macro columns with Z-score: {macro_columns}")
                macro_scaler = StandardScaler()
                # Fit scaler only on training data
                macro_scaler.fit(df.loc[train_mask, macro_columns].fillna(0))
                
                # Transform all data
                df.loc[:, macro_columns] = macro_scaler.transform(df[macro_columns].fillna(0))
                
                # Save scaler
                joblib.dump(macro_scaler, os.path.join(SCALERS_DIR, 'macro_scaler.pkl'))
        
        # 3. Scale sentiment data to [-1, +1] range
        sentiment_columns = [col for col in SENTIMENT_COLUMNS if col in df.columns]
        if sentiment_columns:
            print(f"Scaling sentiment columns to [-1, +1]: {sentiment_columns}")
            for col in sentiment_columns:
                # Get min and max from training data only
                train_min = df.loc[train_mask, col].min()
                train_max = df.loc[train_mask, col].max()
                
                # Handle case where min == max (no variation)
                if train_min == train_max:
                    df[col] = 0  # Set to neutral if no variation
                else:
                    # Scale to [-1, +1]
                    df[col] = 2 * (df[col] - train_min) / (train_max - train_min) - 1
                
                # Save scaling parameters
                scaling_params = {
                    'min': train_min,
                    'max': train_max,
                    'date_computed': datetime.now().strftime('%Y-%m-%d')
                }
                
                with open(os.path.join(SCALERS_DIR, f'{col}_scaling_params.json'), 'w') as f:
                    import json
                    json.dump(scaling_params, f)
        
        # 4. Handle binary/categorical features (session flags)
        # These don't need scaling as they're already 0/1
        
        # Save preprocessed data
        output_path = os.path.join(DATA_DIR, OUTPUT_FILE)
        df.to_csv(output_path, index=False)
        print(f"Preprocessed data saved to {output_path}")
        
        # Create a metadata file with information about the preprocessing
        metadata = {
            'date_processed': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'train_end_date': train_end.strftime('%Y-%m-%d'),
            'total_records': int(len(df)),
            'train_records': int(train_mask.sum()),
            'test_records': int((~train_mask).sum()),
            'price_columns': price_columns,
            'macro_columns': macro_columns if 'macro_columns' in locals() else [],
            'sentiment_columns': sentiment_columns
        }
        
        with open(os.path.join(DATA_DIR, 'preprocessing_metadata.json'), 'w') as f:
            import json
            json.dump(metadata, f, indent=4)
        
        return df
        
    except Exception as e:
        print(f"Error preprocessing data: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Main function to preprocess data"""
    ensure_dirs()
    
    # You can specify a train/test split date or leave as None to use 80% of data
    # Example: preprocess_data('2023-01-01')
    preprocess_data()

if __name__ == "__main__":
    main()