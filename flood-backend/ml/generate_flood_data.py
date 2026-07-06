"""
generate_flood_data.py  [DEPRECATED — DO NOT USE]
----------------------------------------------------
This file previously generated synthetic LSTM training sequences.

The flood system has migrated to XGBoost models trained on real GloFAS
river discharge data (2019-2023). The synthetic data generator is no
longer used in any part of the pipeline.

The current training pipeline is:
    1. data/download_glofas.py      — Download real river discharge from Copernicus
    2. data/download_era5_rainfall.py — Download real ERA5 weather data via Open-Meteo
    3. data/build_training_pairs.py — Build upstream→downstream training pairs
    4. ml/train_xgboost.py          — Train XGBoost models on real data

The .npy files this script previously generated (flood_X.npy, flood_y24h.npy,
etc.) are artifacts from the LSTM-era and are NOT used by the current system.
They can be safely deleted to free ~240 MB of disk space.

For historical reference, the original synthetic data used 8 features:
    river_level_norm, river_level_change_m, upstream_rainfall_mm,
    local_rainfall_mm, soil_moisture_pct, temperature_c,
    days_since_peak, forecast_rain_48h_mm

The current XGBoost model uses 14 features based on real discharge data:
    upstream_discharge, upstream_discharge_change_1d/3d/7d,
    upstream_discharge_rolling_mean_7d/max_7d,
    catchment_rainfall_1d/3d/7d, soil_moisture, temperature,
    day_of_year_sin/cos, downstream_discharge_current
"""

import warnings


def build_sequences(*args, **kwargs):
    """DEPRECATED: Use data/build_training_pairs.py + ml/train_xgboost.py instead."""
    warnings.warn(
        "generate_flood_data.build_sequences() is deprecated. "
        "The system now uses real GloFAS data via build_training_pairs.py. "
        "See ml/train_xgboost.py for the current training pipeline.",
        DeprecationWarning,
        stacklevel=2,
    )
    raise NotImplementedError(
        "Synthetic LSTM data generation has been replaced by real data pipeline. "
        "Run: python data/build_training_pairs.py && python ml/train_xgboost.py"
    )


if __name__ == "__main__":
    print("=" * 60)
    print("DEPRECATED: This script is no longer used.")
    print("=" * 60)
    print()
    print("The flood system now uses REAL GloFAS river discharge data")
    print("instead of synthetic sequences.")
    print()
    print("Current training pipeline:")
    print("  1. python data/download_glofas.py")
    print("  2. python data/download_era5_rainfall.py")
    print("  3. python data/build_training_pairs.py")
    print("  4. python ml/train_xgboost.py")
    print()
    print("See ml/train_xgboost.py for the active training code.")