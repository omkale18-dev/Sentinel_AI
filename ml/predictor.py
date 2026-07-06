"""
Flood Predictor — Inference Engine (Rebuilt)

Loads trained XGBoost models and produces flood predictions from live data.
Correct formulation: upstream_data(t) + weather(t) → downstream_discharge(t+lag).

Usage:
    from ml.flood_predictor import FloodPredictor
    predictor = FloodPredictor()
    result = predictor.predict_upstream_to_downstream(upstream, weather, "Brahmaputra")
"""

import sys
import json
import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

import numpy as np
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.river_systems import RIVER_SYSTEMS, get_upstream_downstream_pairs
from config.settings import MODEL_DIR, ALERT_THRESHOLDS, LOG_DIR

logger = logging.getLogger(__name__)

# Feature order must match training
FEATURE_COLUMNS = [
    "upstream_discharge",
    "upstream_discharge_change_1d",
    "upstream_discharge_change_3d",
    "upstream_discharge_change_7d",
    "upstream_discharge_rolling_mean_7d",
    "upstream_discharge_rolling_max_7d",
    "catchment_rainfall_1d",
    "catchment_rainfall_3d",
    "catchment_rainfall_7d",
    "soil_moisture",
    "temperature",
    "day_of_year_sin",
    "day_of_year_cos",
    "downstream_discharge_current",
]


class FloodPredictor:
    """
    XGBoost-based flood prediction engine.

    Predicts downstream river discharge from upstream conditions + weather,
    with confidence intervals and alert stage classification.

    Thread-safe — uses a lock for model loading.
    """

    def __init__(self, model_dir: Optional[Path] = None):
        self.model_dir = model_dir or MODEL_DIR
        self._regressor = None
        self._classifier = None
        self._quantile_low = None
        self._quantile_high = None
        self._scaler = None
        self._report = None
        self._loaded = False
        self._fallback_mode = False
        self._candidate_regressor = None
        self._candidate_classifier = None
        self._has_candidate = False
        self._lock = threading.Lock()

    def reload_models(self):
        """Reset model state so models are re-loaded from disk on next prediction.

        Call this after retraining to pick up new model files without
        restarting the API process.
        """
        with self._lock:
            self._regressor = None
            self._classifier = None
            self._quantile_low = None
            self._quantile_high = None
            self._scaler = None
            self._report = None
            self._candidate_regressor = None
            self._candidate_classifier = None
            self._has_candidate = False
            self._fallback_mode = False
            self._loaded = False
            logger.info("Model state reset — will reload from disk on next prediction")

    def _load_models(self):
        """Lazy-load all model files on first prediction."""
        if self._loaded:
            return

        with self._lock:
            if self._loaded:                                     
                return

            import xgboost as xgb

            required_files = {
                "regressor": self.model_dir / "xgboost_regressor.json",
                "classifier": self.model_dir / "xgboost_classifier.json",
                "scaler": self.model_dir / "feature_scaler.joblib",
            }

            optional_files = {
                "quantile_low": self.model_dir / "xgboost_quantile_low.json",
                "quantile_high": self.model_dir / "xgboost_quantile_high.json",
                "report": self.model_dir / "training_report.json",
            }

            candidate_files = {
                "regressor": self.model_dir / "xgboost_regressor_candidate.json",
                "classifier": self.model_dir / "xgboost_classifier_candidate.json",
            }

                                  
            missing = [n for n, p in required_files.items() if not p.exists()]
            if missing:
                logger.warning(
                    f"Model files missing: {missing}. Running in HEURISTIC FALLBACK MODE. "
                    "Run 'python run.py --train' to enable ML predictions."
                )
                self._fallback_mode = True
                self._loaded = True
                return

                                  
            try:
                self._regressor = xgb.XGBRegressor()
                self._regressor.load_model(str(required_files["regressor"]))

                self._classifier = xgb.XGBClassifier()
                self._classifier.load_model(str(required_files["classifier"]))

                self._scaler = joblib.load(str(required_files["scaler"]))
            except Exception as e:
                logger.warning(
                    f"Failed to load model files (corrupted or version-incompatible): {e}. "
                    "Running in HEURISTIC FALLBACK MODE."
                )
                self._regressor = None
                self._classifier = None
                self._scaler = None
                self._fallback_mode = True
                self._loaded = True
                return

                                  
            if optional_files["quantile_low"].exists():
                self._quantile_low = xgb.XGBRegressor()
                self._quantile_low.load_model(str(optional_files["quantile_low"]))

            if optional_files["quantile_high"].exists():
                self._quantile_high = xgb.XGBRegressor()
                self._quantile_high.load_model(str(optional_files["quantile_high"]))

            if optional_files["report"].exists():
                with open(optional_files["report"]) as f:
                    self._report = json.load(f)

                                                         
            if candidate_files["regressor"].exists() and candidate_files["classifier"].exists():
                try:
                    self._candidate_regressor = xgb.XGBRegressor()
                    self._candidate_regressor.load_model(str(candidate_files["regressor"]))

                    self._candidate_classifier = xgb.XGBClassifier()
                    self._candidate_classifier.load_model(str(candidate_files["classifier"]))

                    self._has_candidate = True
                    logger.info("✓ Shadow candidate models loaded successfully for A/B testing")
                except Exception as e:
                    logger.warning(f"Failed to load shadow candidate models: {e}")

            self._loaded = True
            self._fallback_mode = False
            logger.info("✓ All active models loaded successfully")

    def _classify_alert(self, flood_probability: float, confidence: float) -> dict:
        """Classify flood probability into alert stages."""
        if flood_probability >= ALERT_THRESHOLDS["RED"]:
            stage = "RED"
            label = "CRITICAL — Immediate evacuation required"
            action = "Deploy all NDRF/SDRF. Mandatory evacuation. Block flood zone roads."
        elif flood_probability >= ALERT_THRESHOLDS["ORANGE"]:
            stage = "ORANGE"
            label = "SEVERE — Pre-position resources"
            action = "Pre-position boats, open shelters, voluntary evacuation advisory."
        elif flood_probability >= ALERT_THRESHOLDS["YELLOW"]:
            stage = "YELLOW"
            label = "ELEVATED — Increased monitoring"
            action = "Monitor every 6 hours, confirm NDRF availability, brief DDMA."
        else:
            stage = "GREEN"
            label = "NORMAL — Routine monitoring"
            action = "Continue standard monitoring schedule."

        return {
            "stage": stage,
            "label": label,
            "action": action,
            "confidence_note": (
                "High confidence prediction"
                if confidence > 0.7
                else "Moderate confidence — verify with CWC bulletin"
                if confidence > 0.4
                else "Low confidence — data may be stale, incomplete, or running in fallback mode"
            ),
        }

    def _clean_and_impute_inputs(
        self, upstream_data: dict, weather_data: dict, current_quality: str
    ) -> tuple:
        """
        Validate inputs, clip anomalies, and impute missing/NaN values.
        Returns cleaned (upstream_data, weather_data, adjusted_data_quality).
        """
        cleaned_up = upstream_data.copy()
        cleaned_we = weather_data.copy()
        quality = current_quality

        has_missing = False

                                                      
        def is_invalid(val):
            if val is None:
                return True
            try:
                return np.isnan(float(val))
            except (ValueError, TypeError):
                return True

                                             
        if is_invalid(cleaned_up.get("downstream_discharge_current")):
            cleaned_up["downstream_discharge_current"] = 0.0
            has_missing = True
        elif float(cleaned_up["downstream_discharge_current"]) < 0:
            cleaned_up["downstream_discharge_current"] = 0.0

                              
        if is_invalid(cleaned_up.get("discharge_m3s")):
            cleaned_up["discharge_m3s"] = cleaned_up["downstream_discharge_current"]
            has_missing = True
        elif float(cleaned_up["discharge_m3s"]) < 0:
            cleaned_up["discharge_m3s"] = 0.0

                                   
        if is_invalid(cleaned_up.get("rolling_mean_7d")):
            cleaned_up["rolling_mean_7d"] = cleaned_up["discharge_m3s"]
            has_missing = True
        if is_invalid(cleaned_up.get("rolling_max_7d")):
            cleaned_up["rolling_max_7d"] = cleaned_up["discharge_m3s"]
            has_missing = True

                        
        for key in ["discharge_change_1d", "discharge_change_3d", "discharge_change_7d"]:
            if is_invalid(cleaned_up.get(key)):
                cleaned_up[key] = 0.0
                has_missing = True

                        
        for key in ["rainfall_1d", "rainfall_3d", "rainfall_7d"]:
            if is_invalid(cleaned_we.get(key)):
                cleaned_we[key] = 0.0
                has_missing = True
            elif float(cleaned_we[key]) < 0:
                cleaned_we[key] = 0.0

        if is_invalid(cleaned_we.get("soil_moisture")):
            cleaned_we["soil_moisture"] = 50.0
            has_missing = True
        else:
            val = float(cleaned_we["soil_moisture"])
            cleaned_we["soil_moisture"] = max(0.0, min(100.0, val))

        if is_invalid(cleaned_we.get("temperature")):
            cleaned_we["temperature"] = 25.0
            has_missing = True
        else:
            val = float(cleaned_we["temperature"])
            cleaned_we["temperature"] = max(-10.0, min(50.0, val))

        if has_missing and quality == "good":
            quality = "degraded"

        return cleaned_up, cleaned_we, quality

    def _generate_explanations(
        self, upstream_data: dict, weather_data: dict, ds_station, data_quality: str
    ) -> List[str]:
        """Generate human-readable explanations of what is driving the prediction."""
        explanations = []

                          
        if self._fallback_mode:
            explanations.append(
                "Prediction generated using empirical hydrological rules because machine learning models are not yet trained."
            )

        # 2. Data quality warnings
        if data_quality in ["stale", "degraded"]:
            explanations.append(
                f"Data quality is currently '{data_quality}'. Predictions are less reliable; cross-reference with official CWC bulletins."
            )

                                             
        discharge = float(upstream_data.get("discharge_m3s", 0))
        change_1d = float(upstream_data.get("discharge_change_1d", 0))
        
                               
        if ds_station.danger_discharge_m3s and discharge >= ds_station.danger_discharge_m3s:
            explanations.append(
                f"Upstream discharge ({discharge:.1f} m³/s) is exceeding the downstream danger threshold ({ds_station.danger_discharge_m3s:.1f} m³/s)."
            )
        elif ds_station.warning_discharge_m3s and discharge >= ds_station.warning_discharge_m3s:
            explanations.append(
                f"Upstream discharge ({discharge:.1f} m³/s) is elevated above warning levels."
            )

                                 
        prev_discharge = discharge - change_1d
        if prev_discharge > 10.0:               
            pct_change = (change_1d / prev_discharge) * 100.0
            if pct_change >= 20.0:
                explanations.append(
                    f"Severe water surge upstream: inflow increased by +{pct_change:.1f}% in the last 24 hours."
                )
            elif pct_change >= 10.0:
                explanations.append(
                    f"Moderate water rise upstream: inflow increased by +{pct_change:.1f}% in the last 24 hours."
                )

                                              
        rain_1d = float(weather_data.get("rainfall_1d", 0))
        rain_3d = float(weather_data.get("rainfall_3d", 0))
        rain_7d = float(weather_data.get("rainfall_7d", 0))

        if rain_1d >= 50.0:
            explanations.append(
                f"Extremely heavy local rainfall: {rain_1d:.1f} mm recorded in the last 24 hours."
            )
        elif rain_1d >= 20.0:
            explanations.append(
                f"Moderate-to-heavy local rainfall: {rain_1d:.1f} mm recorded in the last 24 hours."
            )

        if rain_3d >= 100.0:
            explanations.append(
                f"Sustained heavy rainfall: {rain_3d:.1f} mm accumulated over the last 3 days."
            )
        if rain_7d >= 250.0:
            explanations.append(
                f"Extreme cumulative monsoon rainfall: {rain_7d:.1f} mm accumulated over the last week, causing catchment saturation."
            )

                                     
        soil_moist = float(weather_data.get("soil_moisture", 50.0))
        if soil_moist >= 85.0:
            explanations.append(
                f"Catchment soil is almost fully saturated ({soil_moist:.1f}%), meaning nearly all rainfall will directly translate to surface runoff."
            )
        elif soil_moist <= 25.0:
            explanations.append(
                f"Catchment soil is highly dry ({soil_moist:.1f}%), which will absorb a significant portion of local rainfall before it runs off."
            )

                                                   
        if not explanations:
            explanations.append("Discharge and weather patterns are within normal historical variations.")

        return explanations

    def _build_feature_vector(
        self, upstream_data: dict, weather_data: dict
    ) -> np.ndarray:
        """Build feature vector from upstream + weather data dicts."""
        now = datetime.now()
        doy = now.timetuple().tm_yday

        features = [
            upstream_data.get("discharge_m3s", 0),
            upstream_data.get("discharge_change_1d", 0),
            upstream_data.get("discharge_change_3d", 0),
            upstream_data.get("discharge_change_7d", 0),
            upstream_data.get("rolling_mean_7d", upstream_data.get("discharge_m3s", 0)),
            upstream_data.get("rolling_max_7d", upstream_data.get("discharge_m3s", 0)),
            weather_data.get("rainfall_1d", 0),
            weather_data.get("rainfall_3d", 0),
            weather_data.get("rainfall_7d", 0),
            weather_data.get("soil_moisture", 50),
            weather_data.get("temperature", 25),
            np.sin(2 * np.pi * doy / 365),
            np.cos(2 * np.pi * doy / 365),
            upstream_data.get("downstream_discharge_current", 0),
        ]

        return np.array(features, dtype=np.float64).reshape(1, -1)

    def predict_upstream_to_downstream(
        self,
        upstream_data: dict,
        weather_data: dict,
        river_name: str,
        downstream_station: str = None,
        data_quality: str = "good",
    ) -> dict:
        """
        Predict downstream flood conditions from upstream data.

        Args:
            upstream_data: Dict with discharge_m3s, discharge_change_1d/3d/7d,
                          rolling_mean_7d, rolling_max_7d, downstream_discharge_current
            weather_data: Dict with rainfall_1d/3d/7d, soil_moisture, temperature
            river_name: Name of the river system
            downstream_station: Optional specific downstream station name
            data_quality: 'good', 'degraded', or 'stale'

        Returns:
            Dict with prediction, alert stage, confidence, etc.
        """
                                       
        upstream_data, weather_data, data_quality = self._clean_and_impute_inputs(
            upstream_data, weather_data, data_quality
        )

        self._load_models()

        river = RIVER_SYSTEMS.get(river_name)
        if not river:
            return {"error": f"Unknown river: {river_name}"}

                                     
        ds_station = river.downstream_stations[0]
        if downstream_station:
            for s in river.downstream_stations:
                if s.name.lower() == downstream_station.lower():
                    ds_station = s
                    break

        if self._fallback_mode:
                                                    
            upstream_discharge = float(upstream_data.get("discharge_m3s", 0))
            rainfall_3d = float(weather_data.get("rainfall_3d", 0))
            soil_moist = float(weather_data.get("soil_moisture", 50))
            ds_current = float(upstream_data.get("downstream_discharge_current", 0))
            
                                                                                           
            runoff_coeff = soil_moist / 100.0
            rain_contribution = rainfall_3d * runoff_coeff * 25.0
            predicted_discharge = (upstream_discharge * 0.95) + rain_contribution
            predicted_discharge = max(predicted_discharge, ds_current)
            
            danger_discharge = ds_station.danger_discharge_m3s or 1000.0
            ratio = predicted_discharge / danger_discharge
            
                                                   
            flood_probability = float(1.0 / (1.0 + np.exp(-10.0 * (ratio - 1.0))))
            
                                                        
            confidence = 0.2
            predicted_lower = predicted_discharge * 0.7
            predicted_upper = predicted_discharge * 1.4
            model_type = "empirical_fallback"
        else:
                                            
            X = self._build_feature_vector(upstream_data, weather_data)
            X_scaled = self._scaler.transform(X)

                         
            predicted_discharge = float(self._regressor.predict(X_scaled)[0])
            flood_probability = float(self._classifier.predict_proba(X_scaled)[0][1])

                                  
            predicted_lower = predicted_discharge * 0.8            
            predicted_upper = predicted_discharge * 1.2
            if self._quantile_low and self._quantile_high:
                predicted_lower = float(self._quantile_low.predict(X_scaled)[0])
                predicted_upper = float(self._quantile_high.predict(X_scaled)[0])

                                                                                           
            predicted_lower = min(predicted_lower, predicted_discharge)
            predicted_upper = max(predicted_upper, predicted_discharge)
            if predicted_lower > predicted_upper:
                predicted_lower, predicted_upper = predicted_upper, predicted_lower

                                                                     
            interval_width = predicted_upper - predicted_lower
            if predicted_discharge > 0:
                confidence = max(0.0, min(1.0, 1.0 - interval_width / (2 * predicted_discharge)))
            else:
                confidence = 0.5
            model_type = "xgboost"

                                                    
        if data_quality == "degraded":
            confidence *= 0.7
        elif data_quality == "stale":
            confidence *= 0.4

        # Alert classification
        alert = self._classify_alert(flood_probability, confidence)

                                                       
        travel_hours = river.primary_travel_hours

                                        
        explanations = self._generate_explanations(
            upstream_data, weather_data, ds_station, data_quality
        )

                                                  
        if self._has_candidate and not self._fallback_mode:
            try:
                                                               
                cand_discharge = float(self._candidate_regressor.predict(X_scaled)[0])
                cand_prob = float(self._candidate_classifier.predict_proba(X_scaled)[0][1])
                
                diff_discharge = cand_discharge - predicted_discharge
                diff_prob = cand_prob - flood_probability
                
                shadow_log = LOG_DIR / "shadow_deployment.log"
                with open(shadow_log, "a") as f:
                    f.write(
                        f"{datetime.now().isoformat()} | River: {river_name} | Station: {ds_station.name} | "
                        f"Active Q: {predicted_discharge:.2f}, Cand Q: {cand_discharge:.2f}, Diff Q: {diff_discharge:.2f} | "
                        f"Active P: {flood_probability:.4f}, Cand P: {cand_prob:.4f}, Diff P: {diff_prob:.4f}\n"
                    )
            except Exception as e:
                logger.warning(f"Shadow candidate prediction failed: {e}")

        return {
            "river_name": river_name,
            "downstream_station": ds_station.name,
            "predicted_downstream_discharge": round(predicted_discharge, 1),
            "predicted_discharge_lower": round(predicted_lower, 1),
            "predicted_discharge_upper": round(predicted_upper, 1),
            "flood_probability": round(flood_probability, 4),
            "alert_stage": alert["stage"],
            "alert_label": alert["label"],
            "alert_action": alert["action"],
            "confidence": round(confidence, 3),
            "confidence_note": alert["confidence_note"],
            "time_to_arrival_hours": travel_hours,
            "danger_level_m3s": ds_station.danger_discharge_m3s,
            "warning_level_m3s": ds_station.warning_discharge_m3s,
            "discharge_ratio": round(
                predicted_discharge / ds_station.danger_discharge_m3s
                if ds_station.danger_discharge_m3s
                else 0,
                3,
            ),
            "explanations": explanations,
            "model_type": model_type,
            "data_quality": data_quality,
            "predicted_at": datetime.now().isoformat(),
        }

    def predict_all_rivers(self, live_data: dict = None) -> Dict[str, dict]:
        """
        Run predictions for all river systems.

        Args:
            live_data: Dict mapping river_name → {upstream: {...}, weather: {...}}
                      If None, returns empty predictions with error messages.

        Returns:
            Dict mapping river_name → prediction result
        """
        self._load_models()

        results = {}
        for river_name in RIVER_SYSTEMS:
            if live_data and river_name in live_data:
                river_data = live_data[river_name]
                result = self.predict_upstream_to_downstream(
                    upstream_data=river_data.get("upstream", {}),
                    weather_data=river_data.get("weather", {}),
                    river_name=river_name,
                    data_quality=river_data.get("data_quality", "good"),
                )
            else:
                result = {
                    "river_name": river_name,
                    "error": "No live data available",
                    "alert_stage": "UNKNOWN",
                    "data_quality": "unavailable",
                }
            results[river_name] = result

        return results

    def get_model_info(self) -> dict:
        """Return model metadata and performance metrics."""
        self._load_models()
        if self._fallback_mode:
            return {
                "status": "fallback_mode",
                "model_type": "empirical_fallback",
                "message": "Models not trained yet. Running in empirical fallback. Run 'python run.py --train' first.",
                "features": FEATURE_COLUMNS,
                "n_features": len(FEATURE_COLUMNS),
            }

        info = {
            "status": "loaded",
            "model_type": "xgboost",
            "features": FEATURE_COLUMNS,
            "n_features": len(FEATURE_COLUMNS),
            "has_quantile_models": self._quantile_low is not None,
        }

        if self._report:
            info["trained_at"] = self._report.get("trained_at", "unknown")
            info["n_train"] = self._report.get("n_train", 0)
            info["n_test"] = self._report.get("n_test", 0)
            info["regression_mae"] = self._report.get("regression", {}).get("mae")
            info["classification_auc"] = self._report.get("classification", {}).get("auc")
            info["skill_score"] = self._report.get("skill_score")

                                            
            validation = self._report.get("flood_event_validation", {})
            info["flood_event_hit_rate"] = validation.get("hit_rate")
            info["optimal_threshold"] = validation.get("optimal_threshold")
            info["flood_event_total"] = validation.get("total_events")
            info["flood_event_hits"] = validation.get("hits")
            info["pre_event_window_days"] = validation.get("pre_event_window_days")

                                                    
            per_threshold = validation.get("per_threshold", {})
            if per_threshold:
                info["per_threshold_hit_rates"] = {
                    k: v.get("hit_rate", 0) for k, v in per_threshold.items()
                }

        return info

    def get_validation_report(self) -> dict:
        """Return the full training/validation report."""
        self._load_models()
        if self._fallback_mode:
            return {"status": "fallback_mode", "message": "Models not trained yet."}

        return self._report or {"status": "no_report"}