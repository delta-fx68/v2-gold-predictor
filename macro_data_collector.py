import pandas as pd
import yfinance as yf
import requests
from bs4 import BeautifulSoup
import os
from datetime import datetime, timedelta
import time
import json

# Configuration
OUTPUT_DIR = "data"
MACRO_FILENAME = "macro_data.csv"
GOLD_DATA_FILE = "data/XAUUSD_D1.csv"  # Reference file for date alignment
CHECK_INTERVAL = 86400  # Check for new data daily (in seconds)

def ensure_output_dir():
    """Create output directory if it doesn't exist"""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

def get_reference_dates():
    """Get dates from gold data file to align macro data"""
    try:
        if os.path.exists(GOLD_DATA_FILE):
            gold_df = pd.read_csv(GOLD_DATA_FILE, parse_dates=['time'])
            return gold_df['time'].dt.date.unique()
        else:
            print(f"Gold data file {GOLD_DATA_FILE} not found. Using default date range.")
            # Default to last 5 years of daily data
            end_date = datetime.now().date()
            start_date = end_date - timedelta(days=365 * 5)
            return pd.date_range(start=start_date, end=end_date).date
    except Exception as e:
        print(f"Error reading gold data file: {e}")
        # Default to last 5 years of daily data
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=365 * 5)
        return pd.date_range(start=start_date, end=end_date).date

def fetch_dxy_data(start_date, end_date):
    """Fetch USD Index (DXY) data using yfinance"""
    try:
        print("Fetching USD Index (DXY) data...")
        dxy = yf.download("DX-Y.NYB", start=start_date, end=end_date + timedelta(days=1))
        dxy = dxy[['Close']].rename(columns={'Close': 'dxy_close'})
        return dxy
    except Exception as e:
        print(f"Error fetching DXY data: {e}")
        return None

def fetch_treasury_yield_data(start_date, end_date):
    """Fetch 10-Year Treasury Yield data using yfinance"""
    try:
        print("Fetching 10-Year Treasury Yield data...")
        treasury = yf.download("^TNX", start=start_date, end=end_date + timedelta(days=1))
        treasury = treasury[['Close']].rename(columns={'Close': 'treasury_10y_yield'})
        return treasury
    except Exception as e:
        print(f"Error fetching Treasury Yield data: {e}")
        return None

def fetch_gld_holdings():
    """Fetch SPDR Gold Trust (GLD) ETF holdings data"""
    try:
        print("Fetching SPDR Gold Trust (GLD) ETF holdings data...")
        
        # Use GLD ETF price as a proxy for holdings since direct data is difficult to scrape reliably
        print("Using GLD ETF price as a proxy for holdings...")
        
        # Get both Close and Volume in a single download to ensure consistent index
        gld_data = yf.download("GLD", period="max")
        
        # Select only the columns we need and rename them
        gld_data = gld_data[['Close', 'Volume']]
        gld_data.columns = ['gld_price', 'gld_volume']  # Rename columns directly
        
        return gld_data
            
    except Exception as e:
        print(f"Error fetching GLD holdings data: {e}")
        return None

def fetch_fed_rate_decisions():
    """Fetch Federal Reserve interest rate decisions"""
    try:
        print("Fetching Federal Reserve interest rate decisions...")
        # Use FRED API or alternative source
        # For this example, we'll use yfinance to get the effective federal funds rate
        fed_funds = yf.download("^IRX", period="max")
        fed_funds = fed_funds[['Close']].rename(columns={'Close': 'fed_funds_rate'})
        
        # Alternative: scrape from Federal Reserve website
        # This would require more complex scraping logic
        
        return fed_funds
    except Exception as e:
        print(f"Error fetching Fed rate decisions: {e}")
        return None

def merge_and_save_data(reference_dates):
    """Merge all macro data and save to CSV"""
    try:
        # Convert reference dates to datetime for proper indexing
        start_date = min(reference_dates)
        end_date = max(reference_dates)
        
        # Fetch all data
        dxy_data = fetch_dxy_data(start_date, end_date)
        treasury_data = fetch_treasury_yield_data(start_date, end_date)
        gld_holdings = fetch_gld_holdings()
        fed_rate = fetch_fed_rate_decisions()
        
        # Debug information about index levels
        print(f"date_df index levels: {getattr(pd.DataFrame(index=pd.DatetimeIndex(reference_dates)).index, 'nlevels', 'unknown')}")
        print(f"dxy_data index levels: {getattr(dxy_data.index if dxy_data is not None else None, 'nlevels', 'unknown')}")
        print(f"treasury_data index levels: {getattr(treasury_data.index if treasury_data is not None else None, 'nlevels', 'unknown')}")
        print(f"gld_holdings index levels: {getattr(gld_holdings.index if gld_holdings is not None else None, 'nlevels', 'unknown')}")
        print(f"fed_rate index levels: {getattr(fed_rate.index if fed_rate is not None else None, 'nlevels', 'unknown')}")
        
        # More detailed debugging
        print(f"dxy_data index type: {type(dxy_data.index) if dxy_data is not None else None}")
        print(f"treasury_data index type: {type(treasury_data.index) if treasury_data is not None else None}")
        print(f"gld_holdings index type: {type(gld_holdings.index) if gld_holdings is not None else None}")
        print(f"fed_rate index type: {type(fed_rate.index) if fed_rate is not None else None}")
        
        # Create a DataFrame with reference dates as a column instead of index
        date_df = pd.DataFrame({'date': pd.DatetimeIndex(reference_dates)})
        print(f"date_df shape: {date_df.shape}, columns: {date_df.columns}")
        
        # Convert all dataframes to have date as a column instead of using join
        dataframes = []
        dataframes.append(date_df)
        
        # Process dxy_data
        if dxy_data is not None:
            dxy_df = dxy_data.reset_index()
            dxy_df.rename(columns={'Date': 'date'}, inplace=True)
            print(f"dxy_df shape: {dxy_df.shape}, columns: {dxy_df.columns}")
            dataframes.append(dxy_df)
        
        # Process treasury_data
        if treasury_data is not None:
            treasury_df = treasury_data.reset_index()
            treasury_df.rename(columns={'Date': 'date'}, inplace=True)
            print(f"treasury_df shape: {treasury_df.shape}, columns: {treasury_df.columns}")
            dataframes.append(treasury_df)
        
        # Process gld_holdings
        if gld_holdings is not None:
            gld_df = gld_holdings.reset_index()
            gld_df.rename(columns={'Date': 'date'}, inplace=True)
            print(f"gld_df shape: {gld_df.shape}, columns: {gld_df.columns}")
            dataframes.append(gld_df)
        
        # Process fed_rate
        if fed_rate is not None:
            fed_df = fed_rate.reset_index()
            fed_df.rename(columns={'Date': 'date'}, inplace=True)
            print(f"fed_df shape: {fed_df.shape}, columns: {fed_df.columns}")
            dataframes.append(fed_df)
        
        # Merge all dataframes on date column
        merged_df = date_df
        for i, df in enumerate(dataframes[1:]):  # Skip the first one (date_df)
            print(f"Merging dataframe {i+1} of {len(dataframes)-1}")
            try:
                # Check if df has MultiIndex columns and flatten if needed
                if isinstance(df.columns, pd.MultiIndex):
                    print(f"DataFrame {i+1} has MultiIndex columns, flattening...")
                    # Create a new DataFrame with flattened column names
                    flat_df = pd.DataFrame()
                    for col in df.columns:
                        # Join the levels with underscore to create a flat name
                        flat_name = '_'.join([str(c) for c in col if c])
                        flat_df[flat_name] = df[col]
                    # Make sure 'date' column is preserved
                    flat_df['date'] = df['date'] if 'date' in df.columns else df[('date', '')]
                    df = flat_df
                    
                merged_df = pd.merge(merged_df, df, on='date', how='left')
                print(f"Merge successful, merged_df shape: {merged_df.shape}")
            except Exception as e:
                print(f"Error during merge: {e}")
                print(f"merged_df columns: {merged_df.columns}")
                print(f"df columns: {df.columns}")
                raise
        
        # Forward fill missing values (use previous day's value)
        merged_df = merged_df.fillna(method='ffill')
        
        # Add time column for consistency with MT5 data
        merged_df['time'] = merged_df['date'].astype(str) + ' 00:00:00'
        merged_df['time'] = pd.to_datetime(merged_df['time'])
        
        # Reorder columns to put time first
        cols = ['time', 'date'] + [col for col in merged_df.columns if col not in ['time', 'date']]
        merged_df = merged_df[cols]
        
        # Save to CSV
        output_path = os.path.join(OUTPUT_DIR, MACRO_FILENAME)
        merged_df.to_csv(output_path, index=False)
        print(f"Saved macro data to {output_path} with {len(merged_df)} rows")
        
        return merged_df
    except Exception as e:
        print(f"Error merging and saving data: {e}")
        import traceback
        traceback.print_exc()
        return None

def update_macro_data():
    """Update macro data file with latest data"""
    try:
        output_path = os.path.join(OUTPUT_DIR, MACRO_FILENAME)
        
        # If file exists, read it and get the last date
        if os.path.exists(output_path):
            existing_df = pd.read_csv(output_path, parse_dates=['time'])
            last_date = existing_df['date'].max()
            
            # Convert to datetime.date if it's a string
            if isinstance(last_date, str):
                last_date = datetime.strptime(last_date, '%Y-%m-%d').date()
            
            # Get new reference dates
            reference_dates = get_reference_dates()
            new_dates = [d for d in reference_dates if d > last_date]
            
            if new_dates:
                print(f"Found {len(new_dates)} new dates to update")
                
                # Fetch new data
                start_date = min(new_dates)
                end_date = max(new_dates)
                
                dxy_data = fetch_dxy_data(start_date, end_date)
                treasury_data = fetch_treasury_yield_data(start_date, end_date)
                gld_holdings = fetch_gld_holdings()
                fed_rate = fetch_fed_rate_decisions()
                
                # Create a DataFrame with reference dates as a column instead of index
                date_df = pd.DataFrame({'date': pd.DatetimeIndex(new_dates)})
                
                # Convert all dataframes to have date as a column instead of using join
                dataframes = []
                dataframes.append(date_df)
                
                # Process dxy_data
                if dxy_data is not None:
                    dxy_df = dxy_data.reset_index()
                    dxy_df.rename(columns={'Date': 'date'}, inplace=True)
                    dataframes.append(dxy_df)
                
                # Process treasury_data
                if treasury_data is not None:
                    treasury_df = treasury_data.reset_index()
                    treasury_df.rename(columns={'Date': 'date'}, inplace=True)
                    dataframes.append(treasury_df)
                
                # Process gld_holdings
                if gld_holdings is not None:
                    gld_df = gld_holdings.reset_index()
                    gld_df.rename(columns={'Date': 'date'}, inplace=True)
                    dataframes.append(gld_df)
                
                # Process fed_rate
                if fed_rate is not None:
                    fed_df = fed_rate.reset_index()
                    fed_df.rename(columns={'Date': 'date'}, inplace=True)
                    dataframes.append(fed_df)
                
                # Merge all dataframes on date column
                new_df = date_df
                for i, df in enumerate(dataframes[1:]):  # Skip the first one (date_df)
                    try:
                        # Check if df has MultiIndex columns and flatten if needed
                        if isinstance(df.columns, pd.MultiIndex):
                            print(f"DataFrame {i+1} has MultiIndex columns, flattening...")
                            # Create a new DataFrame with flattened column names
                            flat_df = pd.DataFrame()
                            for col in df.columns:
                                # Join the levels with underscore to create a flat name
                                flat_name = '_'.join([str(c) for c in col if c])
                                flat_df[flat_name] = df[col]
                            # Make sure 'date' column is preserved
                            flat_df['date'] = df['date'] if 'date' in df.columns else df[('date', '')]
                            df = flat_df
                            
                        new_df = pd.merge(new_df, df, on='date', how='left')
                    except Exception as e:
                        print(f"Error during merge: {e}")
                        print(f"new_df columns: {new_df.columns}")
                        print(f"df columns: {df.columns}")
                        raise
                
                # Forward fill missing values
                new_df = new_df.fillna(method='ffill')
                
                # Add time column for consistency with MT5 data
                new_df['time'] = new_df['date'].astype(str) + ' 00:00:00'
                new_df['time'] = pd.to_datetime(new_df['time'])
                
                # Reorder columns to put time first
                cols = ['time', 'date'] + [col for col in new_df.columns if col not in ['time', 'date']]
                new_df = new_df[cols]
                
                # Append to existing file
                new_df.to_csv(output_path, mode='a', header=False, index=False)
                print(f"Appended {len(new_df)} new rows to {output_path}")
            else:
                print("No new data to update")
        else:
            # If file doesn't exist, create it
            reference_dates = get_reference_dates()
            merge_and_save_data(reference_dates)
    except Exception as e:
        print(f"Error updating macro data: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main function to collect and save macro data"""
    ensure_output_dir()
    
    try:
        # Initial data collection
        reference_dates = get_reference_dates()
        merge_and_save_data(reference_dates)
        
        # Continuous data collection
        print(f"Initial macro data collection complete. Checking for new data every {CHECK_INTERVAL} seconds.")
        while True:
            time.sleep(CHECK_INTERVAL)
            update_macro_data()
            
    except KeyboardInterrupt:
        print("Macro data collection stopped by user")
    except Exception as e:
        print(f"Error occurred: {e}")

if __name__ == "__main__":
    main()