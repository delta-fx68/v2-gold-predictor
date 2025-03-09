import MetaTrader5 as mt5
import pandas as pd
import time
from datetime import datetime, timedelta
import os
import pytz

# Configuration
SYMBOL = "XAUUSD"
TIMEFRAMES = {
    "H1": mt5.TIMEFRAME_H1,
    "D1": mt5.TIMEFRAME_D1
}
YEARS_OF_DATA = 5
OUTPUT_DIR = "data"
CHECK_INTERVAL = 3600  # Check for new data every hour (in seconds)

def connect_to_mt5():
    """Connect to MetaTrader 5"""
    if not mt5.initialize():
        print(f"Failed to initialize MT5: {mt5.last_error()}")
        return False
    
    # Select the symbol
    if not mt5.symbol_select(SYMBOL, True):
        print(f"Failed to select symbol {SYMBOL}")
        mt5.shutdown()
        return False
    
    return True

def get_symbol_info(symbol):
    """Get symbol information including swap rates"""
    info = mt5.symbol_info(symbol)
    if info is None:
        return None
    
    return {
        "swap_long": info.swap_long,
        "swap_short": info.swap_short,
        "point": info.point
    }

def fetch_historical_data(symbol, timeframe, start_date, end_date=None):
    """Fetch historical OHLCV data from MT5"""
    if end_date is None:
        end_date = datetime.now()
    
    # Convert to UTC
    timezone = pytz.timezone("UTC")
    start_date = timezone.localize(start_date)
    end_date = timezone.localize(end_date)
    
    # Fetch the rates
    rates = mt5.copy_rates_range(symbol, timeframe, start_date, end_date)
    
    if rates is None or len(rates) == 0:
        print(f"No data received for {symbol} {timeframe}")
        return None
    
    # Convert to DataFrame
    df = pd.DataFrame(rates)
    
    # Convert time to datetime
    df['time'] = pd.to_datetime(df['time'], unit='s')
    
    # Get symbol info for swap rates
    symbol_info = get_symbol_info(symbol)
    if symbol_info:
        df['swap_long'] = symbol_info['swap_long']
        df['swap_short'] = symbol_info['swap_short']
    
    return df

def save_data(df, symbol, timeframe_name):
    """Save data to CSV file"""
    # Create directory if it doesn't exist
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    filename = f"{OUTPUT_DIR}/{symbol}_{timeframe_name}.csv"
    
    # Check if file exists to determine if we need to append
    file_exists = os.path.isfile(filename)
    
    # Add date and time columns
    df['date'] = df['time'].dt.date
    df['time_only'] = df['time'].dt.time
    
    # Reorder columns
    columns = ['time', 'date', 'time_only', 'open', 'high', 'low', 'close', 
               'tick_volume', 'spread', 'swap_long', 'swap_short']
    df = df[columns]
    
    # Save to CSV
    if file_exists:
        # Read existing file to find last timestamp
        existing_df = pd.read_csv(filename, parse_dates=['time'])
        last_time = existing_df['time'].max()
        
        # Filter new data to only include rows after the last timestamp
        new_data = df[df['time'] > last_time]
        
        if not new_data.empty:
            new_data.to_csv(filename, mode='a', header=False, index=False)
            print(f"Appended {len(new_data)} new rows to {filename}")
        else:
            print(f"No new data to append to {filename}")
    else:
        df.to_csv(filename, index=False)
        print(f"Created new file {filename} with {len(df)} rows")
    
    return filename

def main():
    """Main function to collect and save data"""
    if not connect_to_mt5():
        return
    
    try:
        # Calculate start date (5+ years ago)
        start_date = datetime.now() - timedelta(days=365 * YEARS_OF_DATA)
        
        # Process each timeframe
        for timeframe_name, timeframe_value in TIMEFRAMES.items():
            print(f"Processing {SYMBOL} {timeframe_name}...")
            
            # Fetch historical data
            df = fetch_historical_data(SYMBOL, timeframe_value, start_date)
            if df is not None:
                # Save data
                save_data(df, SYMBOL, timeframe_name)
        
        # Continuous data collection
        print(f"Initial data collection complete. Checking for new data every {CHECK_INTERVAL} seconds.")
        while True:
            time.sleep(CHECK_INTERVAL)
            
            # Get current time
            current_time = datetime.now()
            
            # For each timeframe, check for new data
            for timeframe_name, timeframe_value in TIMEFRAMES.items():
                filename = f"{OUTPUT_DIR}/{SYMBOL}_{timeframe_name}.csv"
                
                # If file exists, read the last timestamp
                if os.path.isfile(filename):
                    existing_df = pd.read_csv(filename, parse_dates=['time'])
                    last_time = existing_df['time'].max()
                    
                    # Convert to datetime object
                    if isinstance(last_time, pd.Timestamp):
                        last_time = last_time.to_pydatetime()
                    
                    # Add a small buffer to ensure we don't miss any data
                    start_date = last_time - timedelta(hours=1)
                else:
                    # If file doesn't exist, use the original start date
                    start_date = datetime.now() - timedelta(days=365 * YEARS_OF_DATA)
                
                # Fetch new data
                print(f"Checking for new {SYMBOL} {timeframe_name} data since {start_date}...")
                df = fetch_historical_data(SYMBOL, timeframe_value, start_date)
                if df is not None:
                    # Save data
                    save_data(df, SYMBOL, timeframe_name)
                    
    except KeyboardInterrupt:
        print("Data collection stopped by user")
    except Exception as e:
        print(f"Error occurred: {e}")
    finally:
        # Shutdown MT5 connection
        mt5.shutdown()
        print("MT5 connection closed")

if __name__ == "__main__":
    main()