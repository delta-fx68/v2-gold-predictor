import pandas as pd
import yfinance as yf
import os
from datetime import datetime, timedelta

# Configuration
DATA_DIR = "data"
OUTPUT_FILE = "SPX_DAILY.csv"

def fetch_spx_data(years_back=5):
    """
    Fetch SPX daily data using yfinance and save to CSV
    
    Args:
        years_back (int): Number of years of historical data to fetch
    """
    try:
        # Create data directory if it doesn't exist
        if not os.path.exists(DATA_DIR):
            os.makedirs(DATA_DIR)
            
        # Calculate start date
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365 * years_back)
        
        print(f"Fetching SPX data from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}...")
        
        # Fetch SPX data using yfinance (^GSPC is the ticker for S&P 500)
        spx_data = yf.download("^GSPC", 
                               start=start_date.strftime('%Y-%m-%d'),
                               end=end_date.strftime('%Y-%m-%d'),
                               interval="1d")
        
        # Reset index to make date a column
        spx_data = spx_data.reset_index()
        
        # Rename columns to match your gold data format
        spx_data = spx_data.rename(columns={
            'Date': 'time',
            'Open': 'open',
            'High': 'high',
            'Low': 'low',
            'Close': 'close',
            'Adj Close': 'adj_close',
            'Volume': 'volume'
        })
        
        # Save to CSV
        output_path = os.path.join(DATA_DIR, OUTPUT_FILE)
        spx_data.to_csv(output_path, index=False)
        
        print(f"Successfully saved {len(spx_data)} SPX daily records to {output_path}")
        return spx_data
        
    except Exception as e:
        print(f"Error fetching SPX data: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    fetch_spx_data()