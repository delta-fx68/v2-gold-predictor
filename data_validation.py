import pandas as pd
import numpy as np
import os
import logging
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import grangercausalitytests, acf, pacf
import seaborn as sns

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def verify_no_future_leakage(gold_df, macro_df, time_col='time'):
    """
    Verify that there's no future data leakage when merging datasets
    
    Args:
        gold_df: DataFrame with gold price data
        macro_df: DataFrame with macroeconomic data
        time_col: Column name for time index
        
    Returns:
        DataFrame with properly time-aligned data
    """
    logger.info("Verifying no future data leakage in merged dataset...")
    
    # Ensure DataFrames are sorted by time
    gold_df = gold_df.sort_values(time_col)
    macro_df = macro_df.sort_values(time_col)
    
    # Convert time columns to datetime if they aren't already
    for df in [gold_df, macro_df]:
        if not pd.api.types.is_datetime64_any_dtype(df[time_col]):
            df[time_col] = pd.to_datetime(df[time_col])
    
    # Use merge_asof to ensure no future data is used
    # direction='backward' means we only use data from the past
    merged_df = pd.merge_asof(
        gold_df,
        macro_df,
        on=time_col,
        direction='backward'
    )
    
    # Check for potential issues
    gold_rows = len(gold_df)
    merged_rows = len(merged_df)
    
    if merged_rows < gold_rows:
        logger.warning(f"Merged dataset has {merged_rows} rows, which is less than the original gold dataset ({gold_rows} rows)")
        logger.warning("This may indicate that some gold data points don't have corresponding macro data")
    
    # Verify time alignment
    time_diffs = []
    for i in range(min(5, len(merged_df))):
        gold_time = merged_df[time_col].iloc[i]
        # Find the closest time in macro_df that's <= gold_time
        closest_macro_time = macro_df[macro_df[time_col] <= gold_time][time_col].max()
        if pd.notna(closest_macro_time):
            time_diff = (gold_time - closest_macro_time).total_seconds() / 3600  # hours
            time_diffs.append(time_diff)
    
    if time_diffs:
        avg_time_diff = sum(time_diffs) / len(time_diffs)
        logger.info(f"Average time difference between gold and macro data: {avg_time_diff:.2f} hours")
    
    logger.info(f"Successfully merged datasets with no future leakage. Final dataset has {len(merged_df)} rows")
    
    return merged_df

def plot_acf_pacf(df, column='log_return', lags=48):
    """
    Plot ACF and PACF of a time series to check stationarity
    
    Args:
        df: DataFrame containing the time series
        column: Column name of the time series to analyze
        lags: Number of lags to include in the plots
        
    Returns:
        None (displays plots)
    """
    logger.info(f"Plotting ACF/PACF for {column}...")
    
    # Create a figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Calculate ACF and PACF
    acf_values = acf(df[column].dropna(), nlags=lags)
    pacf_values = pacf(df[column].dropna(), nlags=lags)
    
    # Plot ACF
    ax1.stem(range(len(acf_values)), acf_values, linefmt='b-', markerfmt='bo', basefmt='r-')
    ax1.axhline(y=0, linestyle='-', color='black')
    ax1.axhline(y=1.96/np.sqrt(len(df[column].dropna())), linestyle='--', color='gray')
    ax1.axhline(y=-1.96/np.sqrt(len(df[column].dropna())), linestyle='--', color='gray')
    ax1.set_title(f'Autocorrelation Function (ACF) for {column}')
    ax1.set_xlabel('Lag')
    ax1.set_ylabel('Correlation')
    
    # Plot PACF
    ax2.stem(range(len(pacf_values)), pacf_values, linefmt='b-', markerfmt='bo', basefmt='r-')
    ax2.axhline(y=0, linestyle='-', color='black')
    ax2.axhline(y=1.96/np.sqrt(len(df[column].dropna())), linestyle='--', color='gray')
    ax2.axhline(y=-1.96/np.sqrt(len(df[column].dropna())), linestyle='--', color='gray')
    ax2.set_title(f'Partial Autocorrelation Function (PACF) for {column}')
    ax2.set_xlabel('Lag')
    ax2.set_ylabel('Correlation')
    
    plt.tight_layout()
    
    # Create directory for plots if it doesn't exist
    plots_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)
    
    # Save the plot
    plt.savefig(os.path.join(plots_dir, f'acf_pacf_{column}.png'))
    logger.info(f"Saved ACF/PACF plot to plots/acf_pacf_{column}.png")
    
    # Display the plot
    plt.show()
    
    # Analyze stationarity based on ACF/PACF
    if abs(acf_values[1]) > 0.5:
        logger.warning(f"{column} shows high autocorrelation at lag 1, suggesting non-stationarity")
    else:
        logger.info(f"{column} appears to be relatively stationary based on ACF/PACF")

def test_granger_causality(df, target_col='log_return', max_lag=5):
    """
    Test Granger causality between features and target
    
    Args:
        df: DataFrame containing features and target
        target_col: Column name of the target variable
        max_lag: Maximum lag to test for Granger causality
        
    Returns:
        DataFrame with Granger causality test results
    """
    logger.info(f"Testing Granger causality with target: {target_col}...")
    
    # Get all numeric columns except the target
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    feature_cols = [col for col in numeric_cols if col != target_col]
    
    # Initialize results storage
    results = []
    
    # Test each feature for Granger causality
    for feature in feature_cols:
        logger.info(f"Testing Granger causality: {feature} -> {target_col}")
        
        # Prepare data for Granger test (drop NaN values)
        test_data = df[[target_col, feature]].dropna()
        
        if len(test_data) < max_lag + 10:
            logger.warning(f"Not enough data for Granger test on {feature}. Skipping.")
            continue
        
        try:
            # Run Granger causality test
            granger_test = grangercausalitytests(test_data, maxlag=max_lag, verbose=False)
            
            # Extract p-values for each lag
            p_values = [granger_test[lag+1][0]['ssr_ftest'][1] for lag in range(max_lag)]
            min_p_value = min(p_values)
            best_lag = p_values.index(min_p_value) + 1
            
            # Store results
            results.append({
                'feature': feature,
                'min_p_value': min_p_value,
                'best_lag': best_lag,
                'significant': min_p_value < 0.05
            })
            
            logger.info(f"  {feature}: min p-value = {min_p_value:.4f} at lag {best_lag}")
            
        except Exception as e:
            logger.error(f"Error testing Granger causality for {feature}: {str(e)}")
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    if len(results_df) > 0:
        # Sort by p-value
        results_df = results_df.sort_values('min_p_value')
        
        # Count significant features
        sig_count = results_df['significant'].sum()
        logger.info(f"Found {sig_count} features with significant Granger causality (p < 0.05)")
        
        # Save results
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
        
        results_df.to_csv(os.path.join(results_dir, 'granger_causality_results.csv'), index=False)
        logger.info("Saved Granger causality results to results/granger_causality_results.csv")
    else:
        logger.warning("No Granger causality results to report")
    
    return results_df

def filter_low_correlation_features(df, target_col='log_return', threshold=0.1):
    """
    Remove features with absolute correlation less than threshold
    
    Args:
        df: DataFrame containing features and target
        target_col: Column name of the target variable
        threshold: Minimum absolute correlation threshold
        
    Returns:
        DataFrame with low-correlation features removed
    """
    logger.info(f"Filtering features with |correlation| < {threshold} to {target_col}...")
    
    # Select only numeric columns for correlation calculation
    numeric_df = df.select_dtypes(include=[np.number])
    
    # Check if target column is in numeric columns
    if target_col not in numeric_df.columns:
        logger.error(f"Target column '{target_col}' is not numeric or not found in DataFrame")
        return df
    
    # Calculate correlations with target
    correlations = numeric_df.corr()[target_col].drop(target_col)
    
    # Identify features with correlation above threshold
    abs_corr = correlations.abs()
    high_corr_features = abs_corr[abs_corr >= threshold].index.tolist()
    
    # Identify features to remove (only from numeric columns)
    features_to_remove = [col for col in numeric_df.columns if col != target_col and col not in high_corr_features]
    
    # Create filtered DataFrame - keep non-numeric columns
    non_numeric_cols = [col for col in df.columns if col not in numeric_df.columns]
    df_filtered = df.drop(columns=features_to_remove)
    
    logger.info(f"Removed {len(features_to_remove)} features with low correlation")
    logger.info(f"Retained {len(high_corr_features)} features with correlation >= {threshold}")
    logger.info(f"Kept {len(non_numeric_cols)} non-numeric columns (not analyzed for correlation)")
    
    # Plot correlation heatmap for retained features
    if len(high_corr_features) > 0:
        plt.figure(figsize=(12, 10))
        # Only include numeric columns with high correlation and target
        corr_cols = high_corr_features + [target_col]
        corr_matrix = numeric_df[corr_cols].corr()
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
        plt.title(f'Correlation Matrix of Features with |corr| >= {threshold}')
        plt.tight_layout()
        
        # Create directory for plots if it doesn't exist
        plots_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
        if not os.path.exists(plots_dir):
            os.makedirs(plots_dir)
        
        plt.savefig(os.path.join(plots_dir, 'correlation_heatmap.png'))
        logger.info("Saved correlation heatmap to plots/correlation_heatmap.png")
        
        # Save list of retained features
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
        
        with open(os.path.join(results_dir, 'retained_features.txt'), 'w') as f:
            f.write(f"# Features with correlation >= {threshold} to {target_col}\n")
            f.write("# Format: feature_name: correlation\n\n")
            for feature in high_corr_features:
                f.write(f"{feature}: {correlations[feature]:.4f}\n")
        
        logger.info("Saved list of retained features to results/retained_features.txt")
    
    return df_filtered

# After the filter_low_correlation_features function, add this new function:

def create_binary_classification_dataset(df, target_col='close', horizon=1, lags=[1, 24], 
                                         include_volatility=True, balance_classes=True):
    """
    Create a binary classification dataset for predicting price direction
    
    Args:
        df: DataFrame containing time series data
        target_col: Column name of the price data
        horizon: Forecast horizon in periods (e.g., 1 hour)
        lags: List of lag periods to include as features
        include_volatility: Whether to include volatility features
        balance_classes: Whether to balance classes using SMOTE
        
    Returns:
        X: Feature DataFrame
        y: Target Series (1 if price goes up, 0 if down)
    """
    from sklearn.preprocessing import StandardScaler
    from imblearn.over_sampling import SMOTE
    
    logger.info("Creating binary classification dataset...")
    
    # Make a copy to avoid modifying the original
    data = df.copy()
    
    # Calculate log returns if not already present
    if 'log_return' not in data.columns:
        logger.info("Calculating log returns...")
        data['log_return'] = np.log(data[target_col] / data[target_col].shift(1))
    
    # Create target variable (1 if next return is positive, 0 otherwise)
    data['target'] = (data['log_return'].shift(-horizon) >= 0).astype(int)
    
    # Create lagged features
    for lag in lags:
        data[f'log_return_lag{lag}'] = data['log_return'].shift(lag)
    
    # Add volatility features if requested
    if include_volatility:
        # Calculate rolling volatility for different windows
        for window in [5, 12, 24]:
            data[f'volatility_{window}h'] = data['log_return'].rolling(window=window).std()
    
    # Drop rows with NaN (due to lagging and rolling calculations)
    data = data.dropna()
    
    # Select features (all numeric columns except the target, log_return, and price columns)
    price_cols = [target_col, 'open', 'high', 'low', 'close', 'volume']
    exclude_cols = price_cols + ['log_return', 'target', 'time']
    
    # Get all numeric columns
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    
    # Filter feature columns
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    # Add back the specific lag features we created
    for lag in lags:
        lag_col = f'log_return_lag{lag}'
        if lag_col not in feature_cols and lag_col in data.columns:
            feature_cols.append(lag_col)
    
    # Add volatility features if we created them
    if include_volatility:
        for window in [5, 12, 24]:
            vol_col = f'volatility_{window}h'
            if vol_col not in feature_cols and vol_col in data.columns:
                feature_cols.append(vol_col)
    
    # Create feature matrix and target vector
    X = data[feature_cols]
    y = data['target']
    
    # Log class distribution
    class_counts = y.value_counts()
    total = len(y)
    logger.info(f"Class distribution before balancing:")
    logger.info(f"  Class 0 (down): {class_counts.get(0, 0)} ({100 * class_counts.get(0, 0) / total:.1f}%)")
    logger.info(f"  Class 1 (up): {class_counts.get(1, 0)} ({100 * class_counts.get(1, 0) / total:.1f}%)")
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    # Balance classes using SMOTE if requested
    if balance_classes:
        try:
            logger.info("Applying SMOTE to balance classes...")
            smote = SMOTE(random_state=42)
            X_resampled, y_resampled = smote.fit_resample(X_scaled, y)
            
            # Convert back to DataFrame/Series
            X_resampled = pd.DataFrame(X_resampled, columns=X_scaled.columns)
            y_resampled = pd.Series(y_resampled, name='target')
            
            # Log new class distribution
            new_class_counts = y_resampled.value_counts()
            new_total = len(y_resampled)
            logger.info(f"Class distribution after SMOTE:")
            logger.info(f"  Class 0 (down): {new_class_counts.get(0, 0)} ({100 * new_class_counts.get(0, 0) / new_total:.1f}%)")
            logger.info(f"  Class 1 (up): {new_class_counts.get(1, 0)} ({100 * new_class_counts.get(1, 0) / new_total:.1f}%)")
            
            return X_resampled, y_resampled
        except Exception as e:
            logger.error(f"Error applying SMOTE: {str(e)}")
            logger.warning("Returning unbalanced dataset")
            return X_scaled, y
    
    return X_scaled, y

# Update the main function to include the new binary classification dataset creation
def main():
    """
    Main function to run data validation and feature selection
    """
    import argparse
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Validate data and select features for gold price prediction')
    parser.add_argument('--gold-data', type=str, default='data/XAUUSD_H1.csv',
                        help='Path to gold price data CSV file')
    parser.add_argument('--macro-data', type=str, default='data/macro_data.csv',
                        help='Path to macroeconomic data CSV file')
    parser.add_argument('--output', type=str, default='data/validated_data.csv',
                        help='Path to output validated data CSV file')
    parser.add_argument('--target-col', type=str, default='log_return',
                        help='Target column for analysis (default: log_return)')
    parser.add_argument('--corr-threshold', type=float, default=0.1,
                        help='Correlation threshold for feature selection')
    parser.add_argument('--create-binary', action='store_true',
                        help='Create binary classification dataset')
    parser.add_argument('--binary-output', type=str, default='data/binary_classification_data.npz',
                        help='Path to save binary classification dataset')
    args = parser.parse_args()
    
    # Rest of the main function remains the same...
    
    # Add this at the end of the main function, before the return statement:
    
    # Create binary classification dataset if requested
    if args.create_binary:
        logger.info("Creating binary classification dataset...")
        X, y = create_binary_classification_dataset(filtered_df, target_col='close')
        
        # Save the dataset
        binary_output_dir = os.path.dirname(args.binary_output)
        if binary_output_dir and not os.path.exists(binary_output_dir):
            os.makedirs(binary_output_dir)
            logger.info(f"Created directory: {binary_output_dir}")
        
        # Save as numpy arrays
        np.savez(args.binary_output, X=X.values, y=y.values, feature_names=X.columns.values)
        logger.info(f"Saved binary classification dataset to {args.binary_output}")
        
        # Also save as CSV for easier inspection
        csv_path = args.binary_output.replace('.npz', '.csv')
        binary_df = pd.concat([X, y], axis=1)
        binary_df.to_csv(csv_path, index=False)
        logger.info(f"Saved binary classification dataset as CSV to {csv_path}")
    
    return filtered_df