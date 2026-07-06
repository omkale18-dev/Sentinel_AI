"""
train_flood_model.py  [COMPATIBILITY WRAPPER]
-----------------------------------------------
This file previously trained LSTM models for flood prediction.

The flood system has migrated to XGBoost models which:
  - Use real GloFAS discharge data instead of synthetic sequences
  - Use the correct upstream→downstream formulation with time lags
  - Provide confidence intervals via quantile regression
  - Achieve AUC > 0.99 and R² > 0.98 on real data

This file is kept as a compatibility wrapper that redirects to the
current training pipeline (train_xgboost.py).

Original LSTM architecture (for reference):
    Input: (30, 8) — 30 days × 8 features
    LSTM layer 1: 64 units, return sequences
    LSTM layer 2: 32 units
    Dropout: 0.2
    Dense output: 1 (sigmoid for classifier, linear for regressor)

Current XGBoost architecture:
    Input: 14 features (upstream discharge + weather + seasonal encoding)
    XGBoost regressor: downstream_discharge prediction
    XGBoost classifier: flood probability (binary)
    XGBoost quantile: 10th/90th percentile confidence bounds
"""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    """Train flood models using the current XGBoost pipeline."""
    print("=" * 60)
    print("NOTE: LSTM training has been replaced by XGBoost.")
    print("Redirecting to train_xgboost.py...")
    print("=" * 60)
    print()

    from ml.train_xgboost import main as train_xgboost_main
    train_xgboost_main()


def build_lstm_classifier(*args, **kwargs):
    """DEPRECATED: Use train_xgboost.py instead."""
    warnings.warn(
        "LSTM models are deprecated. Use train_xgboost.py for current training.",
        DeprecationWarning,
        stacklevel=2,
    )
    raise NotImplementedError("LSTM training replaced by XGBoost. Run: python ml/train_xgboost.py")


def build_lstm_regressor(*args, **kwargs):
    """DEPRECATED: Use train_xgboost.py instead."""
    warnings.warn(
        "LSTM models are deprecated. Use train_xgboost.py for current training.",
        DeprecationWarning,
        stacklevel=2,
    )
    raise NotImplementedError("LSTM training replaced by XGBoost. Run: python ml/train_xgboost.py")


if __name__ == "__main__":
    main()