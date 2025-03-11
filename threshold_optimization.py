import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import logging

logger = logging.getLogger(__name__)

def optimize_threshold_by_regime(y_true, y_proba, volatility_regime, percentile=70):
    """
    Optimize classification threshold using F1-maximization, with different thresholds
    for high-volatility and normal regimes.
    
    Args:
        y_true: True binary labels
        y_proba: Predicted probabilities
        volatility_regime: Boolean array indicating high volatility periods
        percentile: Percentile to define high volatility (default: 70)
        
    Returns:
        tuple: (high_volatility_threshold, normal_threshold)
    """
    # Convert inputs to numpy arrays for consistency
    y_true = np.array(y_true)
    y_proba = np.array(y_proba)
    volatility_regime = np.array(volatility_regime)
    
    # Ensure volatility_regime is boolean
    if not np.issubdtype(volatility_regime.dtype, np.bool_):
        # If it's not already boolean, create high volatility mask based on percentile
        if volatility_regime.ndim == 1:
            threshold = np.percentile(volatility_regime, percentile)
            volatility_regime = volatility_regime > threshold
            logger.info(f"Created high volatility regime using {percentile}th percentile (threshold: {threshold:.4f})")
    
    # Split data by volatility regime
    high_vol_mask = volatility_regime
    normal_mask = ~volatility_regime
    
    # Count samples in each regime
    high_vol_count = high_vol_mask.sum()
    normal_count = normal_mask.sum()
    logger.info(f"High volatility samples: {high_vol_count} ({high_vol_count/len(y_true):.1%})")
    logger.info(f"Normal volatility samples: {normal_count} ({normal_count/len(y_true):.1%})")
    
    # Optimize threshold for high volatility regime
    high_vol_threshold = 0.5  # Default
    if high_vol_count > 0:
        high_vol_y_true = y_true[high_vol_mask]
        high_vol_y_proba = y_proba[high_vol_mask]
        
        # Only optimize if we have both positive and negative samples
        if len(np.unique(high_vol_y_true)) > 1:
            thresholds = np.linspace(0.3, 0.7, 50)
            f1_scores = [f1_score(high_vol_y_true, high_vol_y_proba >= t) for t in thresholds]
            high_vol_threshold = thresholds[np.argmax(f1_scores)]
            logger.info(f"Optimized high volatility threshold: {high_vol_threshold:.4f} (F1: {max(f1_scores):.4f})")
        else:
            logger.warning("Not enough class diversity in high volatility regime for threshold optimization")
    
    # Optimize threshold for normal volatility regime
    normal_threshold = 0.5  # Default
    if normal_count > 0:
        normal_y_true = y_true[normal_mask]
        normal_y_proba = y_proba[normal_mask]
        
        # Only optimize if we have both positive and negative samples
        if len(np.unique(normal_y_true)) > 1:
            thresholds = np.linspace(0.3, 0.7, 50)
            f1_scores = [f1_score(normal_y_true, normal_y_proba >= t) for t in thresholds]
            normal_threshold = thresholds[np.argmax(f1_scores)]
            logger.info(f"Optimized normal volatility threshold: {normal_threshold:.4f} (F1: {max(f1_scores):.4f})")
        else:
            logger.warning("Not enough class diversity in normal volatility regime for threshold optimization")
    
    return high_vol_threshold, normal_threshold

def apply_regime_thresholds(y_proba, volatility_regime, high_vol_threshold, normal_threshold):
    """
    Apply different classification thresholds based on volatility regime.
    
    Args:
        y_proba: Predicted probabilities
        volatility_regime: Boolean array indicating high volatility periods
        high_vol_threshold: Threshold for high volatility regime
        normal_threshold: Threshold for normal volatility regime
        
    Returns:
        numpy.ndarray: Binary predictions
    """
    y_proba = np.array(y_proba)
    volatility_regime = np.array(volatility_regime)
    
    # Initialize predictions
    y_pred = np.zeros_like(y_proba, dtype=int)
    
    # Apply high volatility threshold
    high_vol_mask = volatility_regime
    y_pred[high_vol_mask] = (y_proba[high_vol_mask] >= high_vol_threshold).astype(int)
    
    # Apply normal threshold
    normal_mask = ~volatility_regime
    y_pred[normal_mask] = (y_proba[normal_mask] >= normal_threshold).astype(int)
    
    return y_pred

# Example usage in a cross-validation loop:
"""
from sklearn.model_selection import KFold
from sklearn.metrics import classification_report

# Assuming X, y, and volatility_data are your features, targets, and volatility measure
kf = KFold(n_splits=5, shuffle=True, random_state=42)

for train_idx, val_idx in kf.split(X):
    # Split data
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    vol_train, vol_val = volatility_data[train_idx], volatility_data[val_idx]
    
    # Train model
    model.fit(X_train, y_train)
    
    # Get predictions
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    
    # Optimize thresholds
    high_vol_threshold, normal_threshold = optimize_threshold_by_regime(
        y_train, model.predict_proba(X_train)[:, 1], vol_train, percentile=70
    )
    
    # Apply optimized thresholds
    y_pred = apply_regime_thresholds(y_pred_proba, vol_val, high_vol_threshold, normal_threshold)
    
    # Evaluate
    print(classification_report(y_val, y_pred))
"""