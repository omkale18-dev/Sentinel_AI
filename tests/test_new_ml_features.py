"""
Tests for newly added ML features:
1. Data Imputation & Validation
2. Empirical Fallback Mode
3. Feature Anomaly Explainability
4. Drift Monitoring
"""

import sys
import numpy as np
import pytest
from pathlib import Path

                          
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.flood_predictor import FloodPredictor
from ml.drift_monitor import DriftMonitor
from config.river_systems import RIVER_SYSTEMS


class TestNewMLFeatures:
    """Tests for the fallback, imputation, explainability, and drift modules."""

    @pytest.fixture
    def predictor(self):
        """Create a FloodPredictor instance."""
        return FloodPredictor()

    @pytest.fixture
    def drift_monitor(self):
        """Create a DriftMonitor instance with defaults."""
        return DriftMonitor()

    def test_data_imputation(self, predictor):
        """Test that invalid, NaN, or missing values are correctly imputed."""
        bad_upstream = {
            "discharge_m3s": np.nan,                                      
            "discharge_change_1d": None,                   
            "rolling_mean_7d": np.nan,                                   
            "downstream_discharge_current": -150.0,                                      
        }
        
        bad_weather = {
            "rainfall_1d": np.nan,                   
            "soil_moisture": 150.0,                      
            "temperature": np.nan,                        
        }

        clean_up, clean_we, quality = predictor._clean_and_impute_inputs(
            bad_upstream, bad_weather, current_quality="good"
        )

                                   
        assert clean_up["discharge_change_1d"] == 0.0
        assert clean_up["downstream_discharge_current"] == 0.0
        assert clean_up["discharge_m3s"] == 0.0
        assert clean_up["rolling_mean_7d"] == 0.0
        
                                 
        assert clean_we["rainfall_1d"] == 0.0
        assert clean_we["soil_moisture"] == 100.0
        assert clean_we["temperature"] == 25.0
        
                                                      
        assert quality == "degraded"

    def test_empirical_fallback_mode(self):
        """Test that predictor falls back to empirical formula if models are missing."""
        from pathlib import Path
                                                                                                               
        predictor = FloodPredictor(model_dir=Path("/nonexistent_directory"))

        upstream = {
            "discharge_m3s": 1000.0,
            "discharge_change_1d": 50.0,
            "discharge_change_3d": 100.0,
            "discharge_change_7d": 200.0,
            "rolling_mean_7d": 950.0,
            "rolling_max_7d": 1100.0,
            "downstream_discharge_current": 900.0,
        }
        weather = {
            "rainfall_1d": 5.0,
            "rainfall_3d": 20.0,
            "rainfall_7d": 45.0,
            "soil_moisture": 80.0,
            "temperature": 25.0,
        }

        # Brahmaputra has a danger discharge of 28000
        result = predictor.predict_upstream_to_downstream(
            upstream, weather, river_name="Brahmaputra"
        )

        assert result["model_type"] == "empirical_fallback"
        assert result["predicted_downstream_discharge"] > 900.0                             
        assert result["confidence"] == 0.2
        assert "explanations" in result
        assert isinstance(result["explanations"], list)
        assert len(result["explanations"]) > 0

    def test_explainability_generation(self, predictor):
        """Test explainability logic triggers for surges and heavy rains."""
                                                     
        predictor._fallback_mode = False                       
        
        upstream = {
            "discharge_m3s": 100.0,
            "discharge_change_1d": 0.0,
            "downstream_discharge_current": 100.0,
        }
        weather = {
            "rainfall_1d": 65.0,                               
            "soil_moisture": 90.0,                          
        }
        
        river = RIVER_SYSTEMS["Brahmaputra"]
        ds_station = river.downstream_stations[0]

        explanations = predictor._generate_explanations(upstream, weather, ds_station, "good")
        
        explain_str = " ".join(explanations)
        assert "Extremely heavy local rainfall" in explain_str
        assert "Catchment soil is almost fully saturated" in explain_str

                                   
        upstream_surge = {
            "discharge_m3s": 1000.0,
            "discharge_change_1d": 300.0,                         
            "downstream_discharge_current": 1000.0,
        }
        weather_normal = {
            "rainfall_1d": 0.0,
            "soil_moisture": 50.0,
        }
        
        explanations_surge = predictor._generate_explanations(upstream_surge, weather_normal, ds_station, "good")
        explain_str_surge = " ".join(explanations_surge)
        assert "Severe water surge upstream" in explain_str_surge

    def test_drift_monitoring_anomalies(self, drift_monitor):
        """Test that the drift monitor detects out-of-distribution values."""
        anomalous_features = {
            "upstream_discharge": 40000.0,                                                               
            "temperature": 27.0,                                
        }

        report = drift_monitor.check_point_anomalies(anomalous_features)
        
        assert report["upstream_discharge"]["is_anomaly"] is True
        assert report["upstream_discharge"]["anomaly_direction"] == "high"
        assert report["temperature"]["is_anomaly"] is False
        assert report["temperature"]["anomaly_direction"] == "normal"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])