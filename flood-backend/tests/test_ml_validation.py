"""
Tests for ML model validation, flood event detection, and pipeline integrity.

Validates:
1. Flood event validation runs without errors
2. Threshold calibration produces valid output
3. Drift monitor works with real baseline stats
4. Retrain pipeline imports and structure
5. Model info API returns expected fields
6. Dead LSTM code is properly deprecated
"""

import sys
import json
import pytest
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import MODEL_DIR, TRAINING_DIR


class TestFloodEventValidation:
    """Test the flood event validation script."""

    def test_validation_events_defined(self):
        """REAL_EVENTS should have entries for all 6 rivers."""
        from ml.validate_real_events import REAL_EVENTS

        rivers_in_events = set(e["river"] for e in REAL_EVENTS)
        expected_rivers = {"Brahmaputra", "Barak", "Kosi", "Gandak", "Bagmati", "Mahananda"}

        assert rivers_in_events == expected_rivers, (
            f"Missing rivers in REAL_EVENTS: {expected_rivers - rivers_in_events}"
        )

    def test_validation_events_have_required_fields(self):
        """Each event must have river, station, start_date, end_date, description."""
        from ml.validate_real_events import REAL_EVENTS

        required_fields = {"river", "station", "start_date", "end_date", "description"}
        for i, event in enumerate(REAL_EVENTS):
            missing = required_fields - set(event.keys())
            assert not missing, f"Event {i} missing fields: {missing}"

    def test_pre_event_window_is_14_days(self):
        """Pre-event window should be 14 days (matching longest travel time + buffer)."""
        from ml.validate_real_events import PRE_EVENT_WINDOW_DAYS

        assert PRE_EVENT_WINDOW_DAYS == 14

    @pytest.mark.skipif(
        not (TRAINING_DIR / "training_pairs.parquet").exists(),
        reason="Training data not available",
    )
    def test_validation_runs_without_error(self):
        """The validation script should run without crashing."""
        from ml.validate_real_events import load_validation_data, validate_event, REAL_EVENTS

        df, scaler, clf = load_validation_data()
        thresholds = [0.10, 0.30, 0.50]

                                         
        result = validate_event(REAL_EVENTS[0], df, scaler, clf, thresholds)

                                                                
        if result is not None:
            assert "peak_probability" in result
            assert "thresholds" in result
            assert isinstance(result["peak_probability"], float)

    @pytest.mark.skipif(
        not (MODEL_DIR / "flood_event_validation.json").exists(),
        reason="Validation results not yet generated",
    )
    def test_validation_results_structure(self):
        """Saved validation results should have expected structure."""
        with open(MODEL_DIR / "flood_event_validation.json") as f:
            results = json.load(f)

        assert "total_events" in results
        assert "optimal_threshold" in results
        assert "per_threshold" in results
        assert "per_river" in results

        # Optimal threshold should be a reasonable value
        assert 0.05 <= results["optimal_threshold"] <= 0.50


class TestThresholdCalibration:
    """Test the threshold calibration check."""

    @pytest.mark.skipif(
        not (MODEL_DIR / "threshold_calibration_report.json").exists(),
        reason="Calibration report not yet generated",
    )
    def test_calibration_report_structure(self):
        """Calibration report should have expected fields."""
        with open(MODEL_DIR / "threshold_calibration_report.json") as f:
            report = json.load(f)

        assert "optimal_threshold" in report
        assert "results" in report
        assert len(report["results"]) > 0

                                                                  
        for r in report["results"]:
            assert "threshold" in r
            assert "recall" in r
            assert "f1" in r

    @pytest.mark.skipif(
        not (MODEL_DIR / "threshold_calibration_report.json").exists(),
        reason="Calibration report not yet generated",
    )
    def test_optimal_threshold_reasonable(self):
        """Optimal threshold should be between 0.05 and 0.50."""
        with open(MODEL_DIR / "threshold_calibration_report.json") as f:
            report = json.load(f)

        optimal = report["optimal_threshold"]
        assert 0.05 <= optimal <= 0.50, f"Optimal threshold {optimal} out of range"


class TestDriftMonitor:
    """Test drift monitoring with real baseline stats."""

    def test_drift_monitor_initializes(self):
        """DriftMonitor should initialize without errors."""
        from ml.drift_monitor import DriftMonitor

        monitor = DriftMonitor()
        assert monitor.baseline_stats is not None
        assert len(monitor.baseline_stats) > 0

    def test_anomaly_detection_extreme_values(self):
        """Should detect extreme out-of-distribution values."""
        from ml.drift_monitor import DriftMonitor

        monitor = DriftMonitor()

                                                     
        report = monitor.check_point_anomalies({
            "upstream_discharge": 100000.0,           
            "temperature": 27.0,          
        })

        assert report["upstream_discharge"]["is_anomaly"] is True
        assert report["temperature"]["is_anomaly"] is False

    def test_anomaly_detection_normal_values(self):
        """Should not flag normal values."""
        from ml.drift_monitor import DriftMonitor

        monitor = DriftMonitor()

        report = monitor.check_point_anomalies({
            "upstream_discharge": 2500.0,             
            "soil_moisture": 60.0,             
        })

        assert report["upstream_discharge"]["is_anomaly"] is False
        assert report["soil_moisture"]["is_anomaly"] is False

    def test_batch_drift_requires_minimum_samples(self):
        """Batch drift check should require at least 10 observations."""
        from ml.drift_monitor import DriftMonitor

        monitor = DriftMonitor()

        result = monitor.check_batch_drift([{"upstream_discharge": 100}] * 5)
        assert result["status"] == "insufficient_data"


class TestRetrainPipeline:
    """Test retrain pipeline structure and imports."""

    def test_pipeline_functions_exist(self):
        """Retrain pipeline should have required functions."""
        from ml.retrain_pipeline import (
            get_active_model_performance,
            archive_active_models,
            promote_candidate_models,
            run_pipeline,
        )

        assert callable(get_active_model_performance)
        assert callable(archive_active_models)
        assert callable(promote_candidate_models)
        assert callable(run_pipeline)

    def test_get_active_model_performance(self):
        """Should return a dict (possibly empty if no report exists)."""
        from ml.retrain_pipeline import get_active_model_performance

        result = get_active_model_performance()
        assert isinstance(result, dict)


class TestModelInfo:
    """Test model info API endpoint returns expected fields."""

    def test_model_info_structure(self):
        """FloodPredictor.get_model_info() should return complete information."""
        from ml.flood_predictor import FloodPredictor

        predictor = FloodPredictor()
        info = predictor.get_model_info()

        assert "status" in info
        assert "model_type" in info
        assert "features" in info
        assert "n_features" in info

        if info["status"] == "loaded":
            assert "trained_at" in info
            assert "regression_mae" in info
            assert "classification_auc" in info
                                        
            assert "flood_event_hit_rate" in info

    def test_model_info_in_fallback(self):
        """Model info should work in fallback mode too."""
        from ml.flood_predictor import FloodPredictor

        predictor = FloodPredictor(model_dir=Path("/nonexistent"))
        info = predictor.get_model_info()

        assert info["status"] == "fallback_mode"
        assert info["model_type"] == "empirical_fallback"


class TestDeprecatedLSTMCode:
    """Test that deprecated LSTM code is properly handled."""

    def test_generate_flood_data_deprecated(self):
        """generate_flood_data should raise NotImplementedError."""
        from ml.generate_flood_data import build_sequences

        with pytest.raises(NotImplementedError):
            build_sequences()

    def test_train_flood_model_redirects(self):
        """train_flood_model LSTM functions should raise NotImplementedError."""
        from ml.train_flood_model import build_lstm_classifier, build_lstm_regressor

        with pytest.raises(NotImplementedError):
            build_lstm_classifier(30, 8)

        with pytest.raises(NotImplementedError):
            build_lstm_regressor(30, 8)


class TestTrainingReport:
    """Test training report integrity."""

    @pytest.mark.skipif(
        not (MODEL_DIR / "training_report.json").exists(),
        reason="Training report not available",
    )
    def test_report_has_required_sections(self):
        """Training report should have all required sections."""
        with open(MODEL_DIR / "training_report.json") as f:
            report = json.load(f)

        required_keys = [
            "trained_at", "n_train", "n_test", "features", "model_type",
            "regression", "classification", "flood_event_validation",
        ]

        for key in required_keys:
            assert key in report, f"Missing key in training report: {key}"

    @pytest.mark.skipif(
        not (MODEL_DIR / "training_report.json").exists(),
        reason="Training report not available",
    )
    def test_model_performance_acceptable(self):
        """Model should meet minimum performance standards."""
        with open(MODEL_DIR / "training_report.json") as f:
            report = json.load(f)

                                         
        r2 = report.get("regression", {}).get("r2", 0)
        assert r2 > 0.90, f"R² too low: {r2}"

                                              
        auc = report.get("classification", {}).get("auc", 0)
        assert auc > 0.95, f"AUC too low: {auc}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])