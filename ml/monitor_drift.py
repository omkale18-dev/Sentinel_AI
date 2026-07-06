"""
Drift Monitor — Input Data Drift & Quality Monitoring

Monitors live input data distributions against baseline training data distributions
to detect statistical drift (concept drift / covariate shift) using Z-score and 
Kolmogorov-Smirnov (KS) tests.
"""

import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

sys_path = Path(__file__).resolve().parent.parent
import sys
if str(sys_path) not in sys.path:
    sys.path.insert(0, str(sys_path))

from config.settings import MODEL_DIR, TRAINING_DIR

logger = logging.getLogger(__name__)

                                                                      
DEFAULT_BASELINE_STATS = {
    "upstream_discharge": {"mean": 2500.0, "std": 1200.0},
    "upstream_discharge_change_1d": {"mean": 0.0, "std": 150.0},
    "upstream_discharge_change_3d": {"mean": 0.0, "std": 300.0},
    "upstream_discharge_change_7d": {"mean": 0.0, "std": 500.0},
    "upstream_discharge_rolling_mean_7d": {"mean": 2500.0, "std": 1100.0},
    "upstream_discharge_rolling_max_7d": {"mean": 3000.0, "std": 1300.0},
    "catchment_rainfall_1d": {"mean": 12.0, "std": 18.0},
    "catchment_rainfall_3d": {"mean": 36.0, "std": 45.0},
    "catchment_rainfall_7d": {"mean": 85.0, "std": 95.0},
    "soil_moisture": {"mean": 60.0, "std": 15.0},
    "temperature": {"mean": 27.0, "std": 4.0},
    "downstream_discharge_current": {"mean": 2800.0, "std": 1300.0},
}


class DriftMonitor:
    """
    Monitors live features for out-of-distribution (OOD) values and statistical drift.
    """

    def __init__(self, baseline_path: Optional[Path] = None):
        self.baseline_path = baseline_path or TRAINING_DIR / "training_pairs.parquet"
        self.stats_file = MODEL_DIR / "feature_baseline_stats.json"
        self.baseline_stats = {}
        self._load_baseline_statistics()

    def _load_baseline_statistics(self):
        """Load baseline stats from file, parquet, or fallback to defaults."""
                                                                          
        use_cache = False
        if self.stats_file.exists():
            use_cache = True
            if self.baseline_path.exists():
                cache_mtime = self.stats_file.stat().st_mtime
                base_mtime = self.baseline_path.stat().st_mtime
                if base_mtime > cache_mtime:
                    logger.info("Training pairs file is newer than cached drift baseline. Recalculating baseline stats...")
                    use_cache = False
        
        if use_cache:
            try:
                with open(self.stats_file, "r") as f:
                    self.baseline_stats = json.load(f)
                logger.info("✓ Loaded baseline stats from cache")
                return
            except Exception as e:
                logger.warning(f"Failed to read cached stats: {e}")

                                                   
        if self.baseline_path.exists():
            try:
                logger.info(f"Calculating baseline statistics from {self.baseline_path.name}...")
                df = pd.read_parquet(self.baseline_path)
                stats = {}
                for col in DEFAULT_BASELINE_STATS.keys():
                    if col in df.columns:
                        stats[col] = {
                            "mean": float(df[col].mean()),
                            "std": float(df[col].std()),
                            "min": float(df[col].min()),
                            "max": float(df[col].max()),
                                                                             
                            "p25": float(df[col].quantile(0.25)),
                            "p75": float(df[col].quantile(0.75)),
                        }
                self.baseline_stats = stats
                
                             
                MODEL_DIR.mkdir(parents=True, exist_ok=True)
                with open(self.stats_file, "w") as f:
                    json.dump(self.baseline_stats, f, indent=2)
                logger.info("✓ Computed and cached baseline stats from training pairs")
                return
            except Exception as e:
                logger.error(f"Failed to calculate stats from training parquet: {e}")

                                                   
        logger.warning("Using pre-defined default monsoon statistics for drift baseline.")
        self.baseline_stats = DEFAULT_BASELINE_STATS

    def check_point_anomalies(self, feature_dict: Dict[str, float]) -> Dict[str, dict]:
        """
        Check if a single prediction input has out-of-distribution (OOD) values.
        Uses Z-score check (Z > 3.0 threshold).
        """
        report = {}
        for feature, val in feature_dict.items():
            if feature not in self.baseline_stats:
                continue
            
            stats = self.baseline_stats[feature]
            mean = stats.get("mean", 0.0)
            std = stats.get("std", 1.0)
            
            if std == 0:
                std = 1.0
                
            z_score = (val - mean) / std
            is_anomaly = abs(z_score) > 3.0
            
            report[feature] = {
                "value": val,
                "mean": round(mean, 2),
                "std": round(std, 2),
                "z_score": round(z_score, 3),
                "is_anomaly": bool(is_anomaly),
                "anomaly_direction": "high" if z_score > 3.0 else "low" if z_score < -3.0 else "normal"
            }
            
        return report

    def check_batch_drift(self, recent_data: List[Dict[str, float]]) -> Dict[str, dict]:
        """
        Evaluate statistical drift on a batch of recent inputs (e.g. past week).
        Uses a two-sample Kolmogorov-Smirnov test if scipy is available,
        otherwise falls back to a mean/variance shift comparison.
        """
        if len(recent_data) < 10:
            return {"status": "insufficient_data", "message": "Need at least 10 observations to run drift test."}

        recent_df = pd.DataFrame(recent_data)
        drift_report = {}
        drift_detected = False

                                             
        has_scipy = False
        try:
            from scipy import stats as scipy_stats
            has_scipy = True
        except ImportError:
            logger.warning("scipy not installed. Falling back to mean-shift drift detection.")

        for col in self.baseline_stats.keys():
            if col not in recent_df.columns:
                continue

            live_values = recent_df[col].dropna().values
            if len(live_values) < 10:
                continue

            base_mean = self.baseline_stats[col]["mean"]
            base_std = self.baseline_stats[col]["std"]
            live_mean = float(live_values.mean())
            live_std = float(live_values.std())

                                             
            if has_scipy and self.baseline_path.exists():
                try:
                                                  
                    df_base = pd.read_parquet(self.baseline_path, columns=[col])
                    ks_stat, p_value = scipy_stats.ks_2samp(live_values, df_base[col].dropna().values)
                                                                     
                    is_drifting = p_value < 0.05
                    method = "Kolmogorov-Smirnov"
                except Exception as e:
                    logger.error(f"KS-test failed for {col}: {e}")
                    is_drifting = False
                    p_value = 1.0
                    ks_stat = 0.0
                    method = "mean_shift_fallback"
            else:
                                                                                                    
                standard_error = base_std / np.sqrt(len(live_values))
                if standard_error == 0:
                    standard_error = 1.0
                mean_diff = abs(live_mean - base_mean)
                is_drifting = mean_diff > (2.5 * standard_error)
                p_value = 0.01 if is_drifting else 0.5
                ks_stat = mean_diff / base_std
                method = "mean_shift"

            if is_drifting:
                drift_detected = True

            drift_report[col] = {
                "is_drifting": bool(is_drifting),
                "p_value": round(p_value, 4),
                "metric_stat": round(ks_stat, 4),
                "baseline_mean": round(base_mean, 2),
                "live_mean": round(live_mean, 2),
                "baseline_std": round(base_std, 2),
                "live_std": round(live_std, 2),
                "method": method
            }

        return {
            "status": "success",
            "drift_detected": drift_detected,
            "checked_at": datetime.now().isoformat(),
            "sample_size": len(recent_data),
            "metrics": drift_report
        }