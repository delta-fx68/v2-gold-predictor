import pandas as pd
import numpy as np
import logging
from statsmodels.tsa.stattools import coint
from scipy.fft import fft
import yfinance as yf
from datetime import datetime, timedelta
import os
import requests

logger = logging.getLogger(__name__)

def engineer_features(df, price_col='close', dxy_col=None):
    """
    Engineer features for gold price prediction:
    1. Convert prices to log returns
    2. Lag macroeconomic features by 1 trading day
    3. Replace OHLC with volatility and normalized close
    4. Remove GLD price/volume data
    5. Add time-series features (momentum, cointegration, Fourier, GVZ)
    
    Args:
        df: DataFrame with time-indexed data
        price_col: Column name for the closing price
        dxy_col: Column name for DXY index (for cointegration)
        
    Returns:
        DataFrame with engineered features
    """
    logger.info("Starting feature engineering...")
    
    # Make a copy to avoid modifying the original
    df_eng = df.copy()
    
    # Ensure data is sorted by time
    df_eng = df_eng.sort_values('time')
    
    # 1. Convert gold prices to log returns
    logger.info("Converting prices to log returns...")
    df_eng['log_return'] = np.log(df_eng[price_col] / df_eng[price_col].shift(1))
    
    # 2. Calculate 200-day moving average for price normalization
    logger.info("Calculating 200-day moving average...")
    df_eng['ma_200d'] = df_eng[price_col].rolling(window=200).mean()
    
    # 3. Replace OHLC with volatility and normalized close
    logger.info("Replacing OHLC with volatility and normalized close...")
    if all(col in df_eng.columns for col in ['high', 'low']):
        df_eng['volatility'] = df_eng['high'] - df_eng['low']
    else:
        logger.warning("High/Low columns not found, skipping volatility calculation")
    
    # Normalized close (close / 200D MA)
    df_eng['norm_close'] = df_eng[price_col] / df_eng['ma_200d']
    
    # 4. Identify macroeconomic features (non-price related)
    # Common macro feature prefixes/keywords
    macro_keywords = ['gdp', 'cpi', 'ppi', 'unemployment', 'interest', 'rate', 
                      'inflation', 'index', 'sentiment', 'yield', 'bond', 
                      'treasury', 'fed', 'ecb', 'macro', 'economic']
    
    # Find macro columns
    macro_cols = []
    for col in df_eng.columns:
        # Skip time, price, and already processed columns
        if col in ['time', 'log_return', 'volatility', 'norm_close', 'ma_200d']:
            continue
        # Skip OHLCV columns
        if col in ['open', 'high', 'low', 'close', 'volume']:
            continue
        # Check if column name contains macro keywords
        if any(keyword in col.lower() for keyword in macro_keywords):
            macro_cols.append(col)
    
    logger.info(f"Identified {len(macro_cols)} macroeconomic features")
    
    # 5. Lag macroeconomic features by 1 trading day
    logger.info("Lagging macroeconomic features by 1 trading day...")
    for col in macro_cols:
        df_eng[f"{col}_lag1"] = df_eng[col].shift(1)
        # Drop original column
        df_eng = df_eng.drop(columns=[col])
    
    # 6. Remove GLD price/volume data
    logger.info("Removing GLD price/volume data...")
    gld_cols = [col for col in df_eng.columns if 'gld' in col.lower()]
    if gld_cols:
        logger.info(f"Removing {len(gld_cols)} GLD-related columns: {gld_cols}")
        df_eng = df_eng.drop(columns=gld_cols)
    
    # 7. Drop original OHLC columns
    ohlc_cols = ['open', 'high', 'low', 'close']
    # Keep the price_col if it's needed for target calculation later
    ohlc_cols = [col for col in ohlc_cols if col != price_col]
    df_eng = df_eng.drop(columns=ohlc_cols, errors='ignore')
    
    # 8. Add time-series features
    logger.info("Adding time-series features...")
    
    # 8.1 Rolling momentum (24h/72h log return averages)
    logger.info("Calculating rolling momentum...")
    df_eng['momentum_24h'] = df_eng['log_return'].rolling(window=24).mean()
    df_eng['momentum_72h'] = df_eng['log_return'].rolling(window=72).mean()
    
    # 8.2 Cointegration residuals between gold and DXY
    if dxy_col and dxy_col in df_eng.columns:
        logger.info("Calculating cointegration residuals with DXY...")
        try:
            # Get gold and DXY prices
            gold_prices = df_eng[price_col].values
            dxy_prices = df_eng[dxy_col].values
            
            # Check for cointegration
            _, pvalue, _ = coint(gold_prices, dxy_prices)
            logger.info(f"Gold-DXY cointegration p-value: {pvalue:.4f}")
            
            # Calculate residuals (regardless of cointegration test result)
            # Simple OLS regression
            X = np.vstack([dxy_prices, np.ones(len(dxy_prices))]).T
            beta, _ = np.linalg.lstsq(X, gold_prices, rcond=None)[0]
            
            # Calculate residuals
            residuals = gold_prices - (beta * dxy_prices)
            df_eng['gold_dxy_residual'] = residuals
            
            # Add lagged residuals
            df_eng['gold_dxy_residual_lag1'] = df_eng['gold_dxy_residual'].shift(1)
            df_eng['gold_dxy_residual_lag24'] = df_eng['gold_dxy_residual'].shift(24)
        except Exception as e:
            logger.warning(f"Error calculating cointegration: {str(e)}")
    else:
        logger.warning("DXY column not found, skipping cointegration calculation")
    
    # 8.3 Fourier transforms for intraday/weekly seasonality
    logger.info("Calculating Fourier features for seasonality...")
    
    # Extract hour of day and day of week
    df_eng['hour'] = pd.to_datetime(df_eng['time']).dt.hour
    df_eng['day_of_week'] = pd.to_datetime(df_eng['time']).dt.dayofweek
    
    # Create Fourier features for hour of day (24-hour cycle)
    for k in [1, 2, 3]:  # Different harmonics
        df_eng[f'hour_sin_{k}'] = np.sin(2 * np.pi * k * df_eng['hour'] / 24)
        df_eng[f'hour_cos_{k}'] = np.cos(2 * np.pi * k * df_eng['hour'] / 24)
    
    # Create Fourier features for day of week (7-day cycle)
    for k in [1, 2]:  # Different harmonics
        df_eng[f'day_sin_{k}'] = np.sin(2 * np.pi * k * df_eng['day_of_week'] / 7)
        df_eng[f'day_cos_{k}'] = np.cos(2 * np.pi * k * df_eng['day_of_week'] / 7)
    
    # Drop the original hour and day_of_week columns
    df_eng = df_eng.drop(columns=['hour', 'day_of_week'])
    
    # 8.4 CBOE Gold Volatility Index (GVZ) as exogenous feature
    gvz_col = next((col for col in df_eng.columns if 'gvz' in col.lower()), None)
    if gvz_col:
        logger.info(f"Found GVZ column: {gvz_col}")
        # Ensure GVZ is properly lagged to avoid lookahead bias
        df_eng[f'{gvz_col}_lag1'] = df_eng[gvz_col].shift(1)
        df_eng = df_eng.drop(columns=[gvz_col])
    else:
        logger.warning("GVZ column not found in dataset")
    
    # 9. Create lagged return features for modeling
    logger.info("Creating lagged return features...")
    for lag in [1, 2, 24, 168]:  # 1h, 2h, 24h, 7d
        df_eng[f'return_lag_{lag}'] = df_eng['log_return'].shift(lag)
    
    # 10. Add regime-aware features
    logger.info("Adding regime-aware features...")
    
    # 10.1 Trend Strength Regime (ADX)
    logger.info("Calculating trend strength regime (ADX)...")
    if all(col in df.columns for col in ['high', 'low', 'close']):
        # Calculate +DI and -DI
        df_eng['high_diff'] = df['high'] - df['high'].shift(1)
        df_eng['low_diff'] = df['low'].shift(1) - df['low']
        
        # True Range
        df_eng['tr1'] = abs(df['high'] - df['low'])
        df_eng['tr2'] = abs(df['high'] - df['close'].shift(1))
        df_eng['tr3'] = abs(df['low'] - df['close'].shift(1))
        df_eng['true_range'] = df_eng[['tr1', 'tr2', 'tr3']].max(axis=1)
        
        # +DM and -DM
        df_eng['plus_dm'] = np.where(
            (df_eng['high_diff'] > df_eng['low_diff']) & (df_eng['high_diff'] > 0),
            df_eng['high_diff'],
            0
        )
        df_eng['minus_dm'] = np.where(
            (df_eng['low_diff'] > df_eng['high_diff']) & (df_eng['low_diff'] > 0),
            df_eng['low_diff'],
            0
        )
        
        # Smoothed values (14-period)
        window = 14
        df_eng['smoothed_tr'] = df_eng['true_range'].rolling(window=window).sum()
        df_eng['smoothed_plus_dm'] = df_eng['plus_dm'].rolling(window=window).sum()
        df_eng['smoothed_minus_dm'] = df_eng['minus_dm'].rolling(window=window).sum()
        
        # +DI and -DI
        df_eng['plus_di'] = 100 * (df_eng['smoothed_plus_dm'] / df_eng['smoothed_tr'])
        df_eng['minus_di'] = 100 * (df_eng['smoothed_minus_dm'] / df_eng['smoothed_tr'])
        
        # Directional Index (DX)
        df_eng['dx'] = 100 * abs(df_eng['plus_di'] - df_eng['minus_di']) / (df_eng['plus_di'] + df_eng['minus_di'])
        
        # Average Directional Index (ADX)
        df_eng['adx'] = df_eng['dx'].rolling(window=window).mean()
        
        # Trend regime (ADX > 25 = trending)
        df_eng['trend_regime'] = (df_eng['adx'] > 25).astype(int)
        
        # Drop intermediate columns
        cols_to_drop = ['high_diff', 'low_diff', 'tr1', 'tr2', 'tr3', 'true_range', 
                        'plus_dm', 'minus_dm', 'smoothed_tr', 'smoothed_plus_dm', 
                        'smoothed_minus_dm', 'plus_di', 'minus_di', 'dx']
        df_eng = df_eng.drop(columns=cols_to_drop)
        
        logger.info(f"Identified {df_eng['trend_regime'].sum()} trending periods out of {len(df_eng)} total periods")
    else:
        logger.warning("Required OHLC columns not found, skipping ADX calculation")
    
    # 10.2 Volatility Regime (ATR)
    logger.info("Calculating volatility regime (ATR)...")
    if all(col in df.columns for col in ['high', 'low', 'close']):
        # Calculate ATR if not already done
        if 'true_range' not in df_eng.columns:
            df_eng['tr1'] = abs(df['high'] - df['low'])
            df_eng['tr2'] = abs(df['high'] - df['close'].shift(1))
            df_eng['tr3'] = abs(df['low'] - df['close'].shift(1))
            df_eng['true_range'] = df_eng[['tr1', 'tr2', 'tr3']].max(axis=1)
        
        # 14-period ATR
        df_eng['atr'] = df_eng['true_range'].rolling(window=14).mean()
        
        # Calculate 90th percentile threshold
        atr_90_percentile = df_eng['atr'].quantile(0.9)
        df_eng['volatility_regime'] = (df_eng['atr'] > atr_90_percentile).astype(int)
        
        # Drop intermediate columns if they exist
        df_eng = df_eng.drop(columns=['tr1', 'tr2', 'tr3', 'true_range'], errors='ignore')
        
        logger.info(f"Identified {df_eng['volatility_regime'].sum()} high volatility periods (ATR > {atr_90_percentile:.4f})")
    else:
        logger.warning("Required OHLC columns not found, skipping ATR calculation")
    
    # 10.3 Safe-Haven Demand (Gold vs. S&P 500 correlation)
    logger.info("Calculating safe-haven demand regime (Gold vs. S&P 500 correlation)...")
    
    # Try to download S&P 500 data if not already in the dataset
    sp500_col = next((col for col in df_eng.columns if 'sp500' in col.lower() or 's&p' in col.lower() or 'gspc' in col.lower()), None)
    
    if sp500_col is None:
        try:
            # Get date range from gold data
            if 'time' in df_eng.columns:
                start_date = pd.to_datetime(df_eng['time'].min())
                end_date = pd.to_datetime(df_eng['time'].max())
                
                logger.info(f"Downloading S&P 500 data from {start_date} to {end_date}...")
                sp500_data = yf.download('^GSPC', start=start_date, end=end_date)
                
                # Resample to match gold data frequency
                sp500_data = sp500_data.reset_index()
                sp500_data.rename(columns={'Date': 'time'}, inplace=True)
                
                # Calculate S&P 500 returns
                sp500_data['sp500_log_return'] = np.log(sp500_data['Close'] / sp500_data['Close'].shift(1))
                
                # Merge with gold data
                sp500_data = sp500_data[['time', 'sp500_log_return']]
                df_eng = pd.merge_asof(df_eng, sp500_data, on='time', direction='backward')
                
                logger.info(f"Successfully merged S&P 500 data with gold data")
                sp500_col = 'sp500_log_return'
        except Exception as e:
            logger.warning(f"Error downloading S&P 500 data: {str(e)}")
            logger.warning("Skipping safe-haven regime calculation")
            sp500_col = None
    
    # Calculate rolling correlation if S&P 500 data is available
    if sp500_col and sp500_col in df_eng.columns:
        try:
            # Calculate 5-day rolling correlation
            df_eng['gold_sp500_corr'] = df_eng['log_return'].rolling(window=5*24).corr(df_eng[sp500_col])
            
            # Define safe-haven regime (negative correlation)
            df_eng['safe_haven_regime'] = (df_eng['gold_sp500_corr'] < 0).astype(int)
            
            logger.info(f"Identified {df_eng['safe_haven_regime'].sum()} safe-haven periods (negative correlation)")
            
            # Drop the S&P 500 return column to avoid data leakage
            df_eng = df_eng.drop(columns=[sp500_col])
        except Exception as e:
            logger.warning(f"Error calculating safe-haven regime: {str(e)}")
    else:
        logger.warning("S&P 500 data not available, skipping safe-haven regime calculation")
    
    # 10.4 Central Bank Sentiment (placeholder - would require external data)
    logger.info("Central Bank sentiment feature would require external data - skipping")
    
    # 11. Drop rows with NaN values
    nan_count_before = df_eng.isna().sum().sum()
    if nan_count_before > 0:
        logger.info(f"Found {nan_count_before} NaN values before cleaning")
        
        # Forward fill first (use previous values)
        df_eng = df_eng.fillna(method='ffill')
        
        # Then backward fill (for any remaining NaNs at the beginning)
        df_eng = df_eng.fillna(method='bfill')
        
        nan_count_after = df_eng.isna().sum().sum()
        logger.info(f"Found {nan_count_after} NaN values after cleaning")
    
    logger.info(f"Feature engineering complete. Final dataset has {len(df_eng)} rows and {len(df_eng.columns)} columns")
    
    return df_eng

def main():
    """
    Main function to demonstrate feature engineering
    """
    import argparse
    import os
    
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Engineer features for gold price prediction')
    parser.add_argument('--data', type=str, default='data/XAUUSD_H1.csv',
                        help='Path to raw data CSV file')
    parser.add_argument('--macro-data', type=str, default='data/macro_data.csv',
                        help='Path to macro data CSV file')
    parser.add_argument('--output', type=str, default='data/preprocessed_data.csv',
                        help='Path to output preprocessed data CSV file')
    parser.add_argument('--price-col', type=str, default='close',
                        help='Column name for the closing price')
    parser.add_argument('--dxy-col', type=str, default='dxy_close_DX-Y.NYB',
                        help='Column name for DXY index (for cointegration)')
    args = parser.parse_args()
    
    # Load gold price data
    data_path = args.data
    if not os.path.exists(data_path):
        logger.error(f"Data file not found: {data_path}")
        return
    
    df = pd.read_csv(data_path, parse_dates=['time'])
    logger.info(f"Loaded {len(df)} records from {data_path}")
    
    # Load and merge macro data if available
    if args.macro_data and os.path.exists(args.macro_data):
        logger.info(f"Loading macro data from {args.macro_data}")
        macro_df = pd.read_csv(args.macro_data, parse_dates=['time'])
        logger.info(f"Loaded {len(macro_df)} records from {args.macro_data}")
        
        # Merge with main data
        df = pd.merge_asof(df.sort_values('time'), 
                          macro_df.sort_values('time'), 
                          on='time', 
                          direction='backward')
        logger.info(f"Merged dataset has {len(df)} rows and {len(df.columns)} columns")
    
    # Engineer features
    df_eng = engineer_features(df, price_col=args.price_col, dxy_col=args.dxy_col)
    
    # Save to CSV
    output_path = args.output
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_eng.to_csv(output_path, index=False)
    logger.info(f"Saved engineered features to {output_path}")

if __name__ == "__main__":
    main()
                