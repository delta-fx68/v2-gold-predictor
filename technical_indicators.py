import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import pytz

# Configuration
DATA_DIR = "data"
HOURLY_PRICE_FILE = "XAUUSD_H1.csv"  # Hourly gold data
DAILY_PRICE_FILE = "MT5_D1.csv"   # Daily gold data
DAILY_SPX_FILE = "SPX_DAILY.csv"  # Daily SPX data
SENTIMENT_FILE = "news_sentiment.csv"
OUTPUT_FILE = "technical_indicators.csv"

def calculate_technical_indicators():
    """Calculate various technical indicators for gold price prediction"""
    try:
        # Ensure required files exist
        hourly_path = os.path.join(DATA_DIR, HOURLY_PRICE_FILE)
        daily_path = os.path.join(DATA_DIR, DAILY_PRICE_FILE)
        spx_path = os.path.join(DATA_DIR, DAILY_SPX_FILE)
        sentiment_path = os.path.join(DATA_DIR, SENTIMENT_FILE)
        
        if not os.path.exists(hourly_path):
            print(f"Error: Hourly price file not found at {hourly_path}")
            return None
            
        # Load hourly gold data
        print(f"Loading hourly gold data from {hourly_path}...")
        hourly_df = pd.read_csv(hourly_path, parse_dates=['time'])
        print(f"Loaded {len(hourly_df)} hourly price records")
        
        # Ensure data is sorted by time
        hourly_df = hourly_df.sort_values('time')
        
        # 1. Calculate hourly lagged returns
        print("Calculating hourly lagged returns (1h, 24h)...")
        hourly_df['return_1h'] = hourly_df['close'].pct_change(1)
        hourly_df['return_24h'] = hourly_df['close'].pct_change(24)
        
        # 2. Calculate rolling volatility (ATR-14)
        print("Calculating ATR-14 on hourly data...")
        # True Range calculation
        hourly_df['high_low'] = hourly_df['high'] - hourly_df['low']
        hourly_df['high_close'] = abs(hourly_df['high'] - hourly_df['close'].shift(1))
        hourly_df['low_close'] = abs(hourly_df['low'] - hourly_df['close'].shift(1))
        hourly_df['true_range'] = hourly_df[['high_low', 'high_close', 'low_close']].max(axis=1)
        hourly_df['atr_14'] = hourly_df['true_range'].rolling(window=14).mean()
        
        # 3. Session flags
        print("Adding trading session flags...")
        # Create session flags based on UTC hour
        hourly_df['hour_utc'] = hourly_df['time'].dt.hour
        
        # Asian session: 00:00-08:00 UTC
        hourly_df['asian_session'] = ((hourly_df['hour_utc'] >= 0) & (hourly_df['hour_utc'] < 8)).astype(int)
        
        # London session: 08:00-16:00 UTC
        hourly_df['london_session'] = ((hourly_df['hour_utc'] >= 8) & (hourly_df['hour_utc'] < 16)).astype(int)
        
        # New York session: 13:00-21:00 UTC (overlaps with London)
        hourly_df['ny_session'] = ((hourly_df['hour_utc'] >= 13) & (hourly_df['hour_utc'] < 21)).astype(int)
        
        # 4. Process daily data for 7-day returns and Gold-SPX correlation
        daily_features = None
        
        if os.path.exists(daily_path):
            print(f"Loading daily gold data from {daily_path}...")
            daily_gold_df = pd.read_csv(daily_path, parse_dates=['time'])
            daily_gold_df = daily_gold_df.sort_values('time')
            
            # Calculate 7-day lagged returns on daily data
            print("Calculating 7-day lagged returns...")
            daily_gold_df['return_7d'] = daily_gold_df['close'].pct_change(7)
            
            # Calculate Gold-SPX correlation if SPX data exists
            if os.path.exists(spx_path):
                print(f"Loading SPX data from {spx_path}...")
                daily_spx_df = pd.read_csv(spx_path, parse_dates=['time'])
                daily_spx_df = daily_spx_df.sort_values('time')
                
                # Merge gold and SPX data
                print("Calculating Gold-SPX correlation (21-day window)...")
                daily_merged = pd.merge(
                    daily_gold_df[['time', 'close']], 
                    daily_spx_df[['time', 'close']], 
                    on='time', 
                    suffixes=('_gold', '_spx')
                )
                
                # Calculate 21-day rolling correlation
                daily_merged['gold_spx_corr'] = daily_merged['close_gold'].rolling(21).corr(daily_merged['close_spx'])
                
                # Prepare daily features for merging with hourly data
                daily_features = daily_merged[['time', 'gold_spx_corr']]
                
                # Add 7-day returns
                daily_features = pd.merge(
                    daily_features,
                    daily_gold_df[['time', 'return_7d']],
                    on='time',
                    how='left'
                )
            else:
                print(f"Warning: SPX data file not found at {spx_path}")
                # Still include 7-day returns even without SPX data
                daily_features = daily_gold_df[['time', 'return_7d']]
                daily_features['gold_spx_corr'] = np.nan
        else:
            print(f"Warning: Daily price file not found at {daily_path}")
            # Add placeholder columns
            hourly_df['return_7d'] = np.nan
            hourly_df['gold_spx_corr'] = np.nan
        
        # 5. Merge daily features with hourly data if available
        if daily_features is not None:
            print("Merging daily features with hourly data...")
            # Create date column for merging
            hourly_df['date'] = hourly_df['time'].dt.date
            daily_features['date'] = daily_features['time'].dt.date
            
            # Merge on date
            hourly_df = pd.merge(
                hourly_df,
                daily_features[['date', 'gold_spx_corr', 'return_7d']],
                on='date',
                how='left'
            )
            
            # Forward fill missing values
            hourly_df[['gold_spx_corr', 'return_7d']] = hourly_df[['gold_spx_corr', 'return_7d']].fillna(method='ffill')
        
        # 6. Sentiment momentum (6h rolling average)
        print("Calculating sentiment momentum...")
        if os.path.exists(sentiment_path):
            sentiment_df = pd.read_csv(sentiment_path, parse_dates=['timestamp'])
            
            # Prepare sentiment data
            sentiment_df = sentiment_df.sort_values('timestamp')
            
            # Calculate weighted sentiment score
            sentiment_df['weighted_score'] = sentiment_df['sentiment_score'] * sentiment_df['decayed_weight']
            
            # Resample to hourly data
            sentiment_hourly = sentiment_df.set_index('timestamp').resample('1H').agg({
                'weighted_score': 'mean',
                'decayed_weight': 'sum'
            }).reset_index()
            
            # Calculate normalized weighted score
            sentiment_hourly['normalized_score'] = sentiment_hourly['weighted_score'] / sentiment_hourly['decayed_weight'].replace(0, np.nan)
            
            # Calculate 6-hour rolling average
            sentiment_hourly['sentiment_momentum'] = sentiment_hourly['normalized_score'].rolling(6).mean()
            
            # Merge with price data
            sentiment_hourly.rename(columns={'timestamp': 'time'}, inplace=True)
            hourly_df = pd.merge_asof(hourly_df, sentiment_hourly[['time', 'sentiment_momentum']], 
                                     on='time', direction='backward')
        else:
            print(f"Warning: Sentiment file not found at {sentiment_path}")
            hourly_df['sentiment_momentum'] = np.nan
        
        # Clean up intermediate columns
        columns_to_drop = ['high_low', 'high_close', 'low_close', 'hour_utc', 'date']
        hourly_df = hourly_df.drop([col for col in columns_to_drop if col in hourly_df.columns], axis=1)
        
        # Save to CSV
        output_path = os.path.join(DATA_DIR, OUTPUT_FILE)
        hourly_df.to_csv(output_path, index=False)
        print(f"Technical indicators saved to {output_path}")
        
        return hourly_df
        
    except Exception as e:
        print(f"Error calculating technical indicators: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Main function to calculate technical indicators"""
    # Ensure data directory exists
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    # Calculate indicators
    calculate_technical_indicators()

if __name__ == "__main__":
    main()