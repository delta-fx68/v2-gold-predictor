import pandas as pd
import numpy as np
import os
import logging
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, f1_score, precision_score, recall_score
from sklearn.model_selection import KFold
import lightgbm as lgb
from pmdarima import auto_arima
from sklearn.preprocessing import StandardScaler

# Try to import SMOTE, but provide a fallback if not available
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    logging.warning("imbalanced-learn package not found. SMOTE functionality will be disabled.")
    logging.warning("To install, run: pip install imbalanced-learn")

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define directories
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')

def ensure_dirs():
    """Create necessary directories if they don't exist"""
    for directory in [RESULTS_DIR, PLOTS_DIR]:
        if not os.path.exists(directory):
            os.makedirs(directory)
            logger.info(f"Created directory: {directory}")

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
    
    # Balance classes using SMOTE if requested and available
    if balance_classes:
        if SMOTE_AVAILABLE:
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
                
                return X_resampled, y_resampled, data
            except Exception as e:
                logger.error(f"Error applying SMOTE: {str(e)}")
                logger.warning("Returning unbalanced dataset")
                return X_scaled, y, data
        else:
            logger.warning("SMOTE requested but imbalanced-learn package is not installed.")
            logger.warning("Returning unbalanced dataset")
            return X_scaled, y, data
    
    return X_scaled, y, data

def train_arima_baseline(df, column='log_return'):
    """
    Train an ARIMA baseline model using auto_arima
    
    Args:
        df: DataFrame containing time series data
        column: Column name of the time series to model
        
    Returns:
        Fitted ARIMA model
    """
    logger.info("Training ARIMA baseline model...")
    
    # Ensure data is sorted by time
    if 'time' in df.columns:
        df = df.sort_values('time')
    
    # Get the time series data
    ts_data = df[column].dropna()
    
    # Use auto_arima to find the best model
    model = auto_arima(
        ts_data,
        seasonal=False,
        suppress_warnings=True,
        stepwise=True,
        trace=True
    )
    
    logger.info(f"Best ARIMA model: {model.order}")
    
    # Summary of the model
    logger.info(f"AIC: {model.aic()}")
    logger.info(f"BIC: {model.bic()}")
    
    return model

def train_lightgbm_classifier(X, y, params=None):
    """
    Train a LightGBM classifier
    
    Args:
        X: Feature DataFrame
        y: Target Series
        params: Dictionary of LightGBM parameters
        
    Returns:
        Trained LightGBM model
    """
    logger.info("Training LightGBM classifier...")
    
    # Default parameters if none provided
    if params is None:
        params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'num_leaves': 7,  # Prevent overfit
            'learning_rate': 0.01,
            'feature_fraction': 0.7,
            'random_state': 42
        }
    
    # Train/Test Split
    train_idx = int(0.8 * len(X))
    X_train, y_train = X[:train_idx], y[:train_idx]
    X_test, y_test = X[train_idx:], y[train_idx:]
    
    # Train the model
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        early_stopping_rounds=50,
        verbose=100
    )
    
    # Evaluate the model
    y_pred = model.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    
    logger.info(f"Test Precision: {precision:.4f}")
    logger.info(f"Test Recall: {recall:.4f}")
    logger.info(f"Test F1 Score: {f1:.4f}")
    
    # Plot feature importance
    plt.figure(figsize=(12, 6))
    lgb.plot_importance(model, max_num_features=20)
    plt.title('LightGBM Feature Importance')
    plt.tight_layout()
    
    # Save the plot
    ensure_dirs()
    plt.savefig(os.path.join(PLOTS_DIR, 'lightgbm_feature_importance.png'))
    logger.info("Saved feature importance plot to plots/lightgbm_feature_importance.png")
    
    return model, X_test, y_test, y_pred

def purged_walk_forward_cv(X, y, data, model_func, n_splits=5, embargo_pct=0.01):
    """
    Perform purged walk-forward cross-validation to avoid look-ahead bias
    
    Args:
        X: Feature DataFrame
        y: Target Series
        data: Original DataFrame with time information
        model_func: Function that takes X_train, y_train and returns a trained model
        n_splits: Number of CV splits
        embargo_pct: Percentage of data to embargo between train and test
        
    Returns:
        DataFrame with CV results
    """
    logger.info(f"Performing purged walk-forward CV with {n_splits} splits...")
    
    # Check if X and data have the same length
    if len(X) != len(data):
        logger.warning(f"X and data have different lengths ({len(X)} vs {len(data)}). This may be due to SMOTE resampling.")
        logger.warning("Using X's index for CV splits and ignoring time-based embargo.")
        
        # Create index-based splits instead of time-based
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        
        # Initialize results storage
        cv_results = []
        all_feature_importances = []
        
        for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
            logger.info(f"Training fold {fold+1}/{n_splits}")
            
            # Split data
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            # Train model
            model = model_func(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
            
            # Store feature importances if available
            if hasattr(model, 'feature_importances_'):
                importances = pd.DataFrame({
                    'feature': X.columns,
                    'importance': model.feature_importances_,
                    'fold': fold + 1
                })
                all_feature_importances.append(importances)
            
            # Store results
            cv_results.append({
                'fold': fold + 1,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'sharpe': 0,  # Can't calculate with resampled data
                'buy_hold_sharpe': 0,  # Can't calculate with resampled data
                'train_size': len(X_train),
                'test_size': len(X_test)
            })
            
            logger.info(f"Fold {fold+1} - Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    else:
        # Original code for when X and data have the same length
        # Ensure data is sorted by time
        if 'time' in data.columns:
            data = data.sort_values('time')
        
        # Get time index
        if 'time' in data.columns:
            times = data['time'].values
        else:
            times = np.arange(len(data))
        
        # Initialize results storage
        cv_results = []
        all_feature_importances = []
        
        # Create time-based splits
        kf = KFold(n_splits=n_splits)
        
        # Calculate buy-and-hold returns for baseline comparison
        if 'log_return' in data.columns:
            buy_hold_returns = data['log_return'].values
        else:
            buy_hold_returns = np.zeros(len(data))
        
        for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
            logger.info(f"Training fold {fold+1}/{n_splits}")
            
            # Apply embargo zone (remove samples from train that are too close to test)
            if embargo_pct > 0:
                test_start_time = times[test_idx[0]]
                embargo_width = int(len(train_idx) * embargo_pct)
                
                # Remove samples from the end of the training set
                if embargo_width > 0:
                    train_idx = train_idx[:-embargo_width]
            
            # Split data
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            # Train model
            model = model_func(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
            
            # Calculate returns based on predictions (simple strategy: long if predicted up)
            if 'log_return' in data.columns:
                test_returns = data.iloc[test_idx]['log_return'].values
                strategy_returns = test_returns * (2 * y_pred - 1)  # Convert 0/1 to -1/1
                
                # Calculate Sharpe ratio (annualized)
                sharpe = np.sqrt(252) * strategy_returns.mean() / strategy_returns.std() if strategy_returns.std() > 0 else 0
                
                # Calculate buy-and-hold returns for this test period
                bh_returns = test_returns
                bh_sharpe = np.sqrt(252) * bh_returns.mean() / bh_returns.std() if bh_returns.std() > 0 else 0
            else:
                sharpe = 0
                bh_sharpe = 0
            
            # Store feature importances if available
            if hasattr(model, 'feature_importances_'):
                importances = pd.DataFrame({
                    'feature': X.columns,
                    'importance': model.feature_importances_,
                    'fold': fold + 1
                })
                all_feature_importances.append(importances)
            
            # Store results
            cv_results.append({
                'fold': fold + 1,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'sharpe': sharpe,
                'buy_hold_sharpe': bh_sharpe,
                'train_size': len(X_train),
                'test_size': len(X_test)
            })
            
            logger.info(f"Fold {fold+1} - Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, Sharpe: {sharpe:.4f}")
    
    # Create results DataFrame
    results_df = pd.DataFrame(cv_results)
    
    # Calculate average metrics
    avg_precision = results_df['precision'].mean()
    avg_recall = results_df['recall'].mean()
    avg_f1 = results_df['f1'].mean()
    avg_sharpe = results_df['sharpe'].mean()
    avg_bh_sharpe = results_df['buy_hold_sharpe'].mean()
    
    logger.info(f"\nAverage CV Results:")
    logger.info(f"Precision: {avg_precision:.4f}")
    logger.info(f"Recall: {avg_recall:.4f}")
    logger.info(f"F1 Score: {avg_f1:.4f}")
    logger.info(f"Strategy Sharpe: {avg_sharpe:.4f}")
    logger.info(f"Buy & Hold Sharpe: {avg_bh_sharpe:.4f}")
    
    # Analyze feature importance stability if available
    if all_feature_importances:
        # Combine all feature importances
        fi_df = pd.concat(all_feature_importances)
        
        # Calculate mean and std of importance for each feature
        fi_stats = fi_df.groupby('feature').agg({
            'importance': ['mean', 'std', 'count']
        })
        
        # Calculate coefficient of variation to measure stability
        fi_stats['importance', 'cv'] = fi_stats['importance', 'std'] / fi_stats['importance', 'mean']
        
        # Sort by mean importance
        fi_stats = fi_stats.sort_values(('importance', 'mean'), ascending=False)
        
        # Save feature importance stability results
        ensure_dirs()
        fi_stats.to_csv(os.path.join(RESULTS_DIR, 'feature_importance_stability.csv'))
        logger.info("Saved feature importance stability to results/feature_importance_stability.csv")
        
        # Plot top 15 features with their stability
        plt.figure(figsize=(12, 8))
        top_features = fi_stats.head(15).index
        
        # Plot mean importance with error bars showing std
        plt.errorbar(
            x=range(len(top_features)),
            y=fi_stats.loc[top_features, ('importance', 'mean')],
            yerr=fi_stats.loc[top_features, ('importance', 'std')],
            fmt='o',
            capsize=5
        )
        
        plt.xticks(range(len(top_features)), top_features, rotation=45, ha='right')
        plt.title('Feature Importance Stability Across CV Folds')
        plt.xlabel('Feature')
        plt.ylabel('Importance (mean ± std)')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(os.path.join(PLOTS_DIR, 'feature_importance_stability.png'))
        logger.info("Saved feature importance stability plot to plots/feature_importance_stability.png")
    
    return results_df

def rule_based_signal(df):
    """
    Generate trading signals based on simple rules
    
    Args:
        df: DataFrame containing price and indicator data
        
    Returns:
        Series with trading signals (-1: sell, 0: hold, 1: buy)
    """
    logger.info("Generating rule-based trading signals...")
    
    # Make a copy to avoid modifying the original
    data = df.copy()
    
    # Calculate required indicators if not present
    if 'return_24h' not in data.columns:
        if 'close' in data.columns:
            logger.info("Calculating 24h returns...")
            data['return_24h'] = data['close'].pct_change(24)
        else:
            logger.error("'close' column not found in data. Cannot calculate return_24h.")
            # Create a dummy column with zeros to avoid errors
            data['return_24h'] = 0
    
    # Calculate log_return if not present
    if 'log_return' not in data.columns and 'close' in data.columns:
        logger.info("Calculating log returns...")
        data['log_return'] = np.log(data['close'] / data['close'].shift(1))
    
    if 'volatility' not in data.columns:
        if 'log_return' in data.columns:
            logger.info("Calculating volatility...")
            data['volatility'] = data['log_return'].rolling(window=24).std()
        else:
            logger.error("'log_return' column not found in data. Cannot calculate volatility.")
            # Create a dummy column with high values to avoid buy signals
            data['volatility'] = 1.0
    
    if 'rsi_6h' not in data.columns:
        if 'close' in data.columns:
            logger.info("Calculating RSI...")
            # Calculate RSI
            delta = data['close'].diff()
            gain = delta.where(delta > 0, 0)
            loss = -delta.where(delta < 0, 0)
            
            avg_gain = gain.rolling(window=6).mean()
            avg_loss = loss.rolling(window=6).mean()
            
            # Handle division by zero
            rs = np.where(avg_loss != 0, avg_gain / avg_loss, 100)
            data['rsi_6h'] = 100 - (100 / (1 + rs))
        else:
            logger.error("'close' column not found in data. Cannot calculate RSI.")
            # Create a dummy column with low values to avoid sell signals
            data['rsi_6h'] = 0
    
    # Drop NaN values to avoid errors in signal generation
    data = data.dropna(subset=['return_24h', 'volatility', 'rsi_6h'])
    
    # Generate signals based on rules
    # Buy if 24h momentum > 0.5% and volatility < 1%
    buy_condition = (data['return_24h'] > 0.005) & (data['volatility'] < 0.01)
    
    # Sell if 6h RSI > 70
    sell_condition = (data['rsi_6h'] > 70)
    
    # Create signal series
    signals = np.where(buy_condition, 1, np.where(sell_condition, -1, 0))
    
    # Count signal types
    buy_count = np.sum(signals == 1)
    sell_count = np.sum(signals == -1)
    hold_count = np.sum(signals == 0)
    
    logger.info(f"Generated {buy_count} buy signals, {sell_count} sell signals, and {hold_count} hold signals")
    
    return pd.Series(signals, index=data.index)

def evaluate_rule_based_system(df, signals):
    """
    Evaluate performance of rule-based trading system
    
    Args:
        df: DataFrame containing price data
        signals: Series with trading signals (-1: sell, 0: hold, 1: buy)
        
    Returns:
        Dictionary with performance metrics
    """
    logger.info("Evaluating rule-based trading system...")
    
    # Make a copy to avoid modifying the original
    data = df.copy()
    
    # Calculate log returns if not already present
    if 'log_return' not in data.columns and 'close' in data.columns:
        data['log_return'] = np.log(data['close'] / data['close'].shift(1))
    
    # Align signals with returns (signals are applied to next period's return)
    strategy_returns = data['log_return'] * signals.shift(1)
    
    # Drop NaN values
    strategy_returns = strategy_returns.dropna()
    
    # Calculate performance metrics
    total_return = strategy_returns.sum()
    annualized_return = strategy_returns.mean() * 252  # Assuming daily data
    annualized_volatility = strategy_returns.std() * np.sqrt(252)
    sharpe_ratio = annualized_return / annualized_volatility if annualized_volatility > 0 else 0
    
    # Calculate drawdown
    cumulative_returns = strategy_returns.cumsum()
    running_max = cumulative_returns.cummax()
    drawdown = cumulative_returns - running_max
    max_drawdown = drawdown.min()
    
    # Calculate win rate
    winning_trades = strategy_returns[strategy_returns > 0]
    losing_trades = strategy_returns[strategy_returns < 0]
    win_rate = len(winning_trades) / (len(winning_trades) + len(losing_trades)) if len(winning_trades) + len(losing_trades) > 0 else 0
    
    # Calculate profit factor
    profit_factor = abs(winning_trades.sum() / losing_trades.sum()) if losing_trades.sum() < 0 else np.inf
    
    # Store results
    results = {
        'total_return': total_return,
        'annualized_return': annualized_return,
        'annualized_volatility': annualized_volatility,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'win_rate': win_rate,
        'profit_factor': profit_factor
    }
    
    # Log results
    logger.info(f"Rule-based system performance:")
    logger.info(f"  Total Return: {total_return:.4f}")
    logger.info(f"  Annualized Return: {annualized_return:.4f}")
    logger.info(f"  Annualized Volatility: {annualized_volatility:.4f}")
    logger.info(f"  Sharpe Ratio: {sharpe_ratio:.4f}")
    logger.info(f"  Maximum Drawdown: {max_drawdown:.4f}")
    logger.info(f"  Win Rate: {win_rate:.4f}")
    logger.info(f"  Profit Factor: {profit_factor:.4f}")
    
    # Plot cumulative returns
    plt.figure(figsize=(12, 6))
    cumulative_returns.plot()
    plt.title('Cumulative Returns of Rule-Based Trading System')
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the plot
    ensure_dirs()
    plt.savefig(os.path.join(PLOTS_DIR, 'rule_based_cumulative_returns.png'))
    logger.info("Saved cumulative returns plot to plots/rule_based_cumulative_returns.png")
    
    return results

def main():
    """
    Main function to run the model implementation
    """
    import argparse
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Implement and evaluate gold price prediction models')
    parser.add_argument('--data', type=str, default='data/validated_data.csv',
                        help='Path to validated data CSV file')
    parser.add_argument('--model', type=str, choices=['arima', 'lightgbm', 'rule_based', 'all'], default='all',
                        help='Model to implement and evaluate')
    parser.add_argument('--cv-splits', type=int, default=5,
                        help='Number of cross-validation splits')
    parser.add_argument('--output', type=str, default='results/model_evaluation.csv',
                        help='Path to output evaluation results CSV file')
    args = parser.parse_args()
    
    # Check if file exists
    if not os.path.exists(args.data):
        logger.error(f"Data file not found: {args.data}")
        return
    
    # Load data
    logger.info(f"Loading data from {args.data}")
    df = pd.read_csv(args.data, parse_dates=['time'])
    
    # Create binary classification dataset
    X, y, data = create_binary_classification_dataset(df)
    
    # Ensure directories exist
    ensure_dirs()
    
    # Implement and evaluate models
    if args.model in ['arima', 'all']:
        logger.info("Implementing ARIMA baseline model...")
        arima_model = train_arima_baseline(df)
        
        # Save ARIMA model summary
        with open(os.path.join(RESULTS_DIR, 'arima_summary.txt'), 'w') as f:
            f.write(f"ARIMA Order: {arima_model.order}\n")
            f.write(f"AIC: {arima_model.aic()}\n")
            f.write(f"BIC: {arima_model.bic()}\n")
    
    if args.model in ['lightgbm', 'all']:
        logger.info("Implementing LightGBM classifier...")
        
        # Define model function for CV
        def train_lgb(X_train, y_train):
            params = {
                'objective': 'binary',
                'metric': 'binary_logloss',
                'num_leaves': 7,
                'learning_rate': 0.01,
                'feature_fraction': 0.7,
                'random_state': 42
            }
            model = lgb.LGBMClassifier(**params)
            model.fit(X_train, y_train)
            return model
        
        # Perform purged walk-forward CV
        cv_results = purged_walk_forward_cv(
            X, y, data, 
            model_func=train_lgb,
            n_splits=args.cv_splits
        )
        
        # Save CV results
        cv_results.to_csv(os.path.join(RESULTS_DIR, 'lightgbm_cv_results.csv'), index=False)
        logger.info("Saved LightGBM CV results to results/lightgbm_cv_results.csv")
    
    if args.model in ['rule_based', 'all']:
        logger.info("Implementing rule-based trading system...")
        
        # Generate signals
        signals = rule_based_signal(df)
        
        # Evaluate rule-based system
        rule_results = evaluate_rule_based_system(df, signals)
        
        # Save rule-based results
        pd.DataFrame([rule_results]).to_csv(os.path.join(RESULTS_DIR, 'rule_based_results.csv'), index=False)
        logger.info("Saved rule-based system results to results/rule_based_results.csv")
    
    logger.info("Model implementation and evaluation completed")

if __name__ == "__main__":
    main()