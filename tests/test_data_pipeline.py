"""
Tests for the data pipeline — download, reshape, training pair construction.

These tests validate data integrity without requiring actual API calls.
They use fixtures with sample data to test the processing logic.
"""

import sys
import json
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock

                          
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.river_systems import (
    RIVER_SYSTEMS, get_upstream_downstream_pairs, get_all_stations, get_station_by_name
)
from config.settings import (
    DATA_DIR, RAW_DATA_DIR, TRAINING_DIR, MODEL_DIR,
    ALERT_THRESHOLDS, XGBOOST_PARAMS
)


class TestRiverSystems:
    """Test river system configuration integrity."""

    def test_all_rivers_defined(self):
        """All 6 rivers should be defined."""
        expected = {"Brahmaputra", "Barak", "Kosi", "Gandak", "Bagmati", "Mahananda"}
        assert set(RIVER_SYSTEMS.keys()) == expected

    def test_each_river_has_stations(self):
        """Every river must have at least one upstream and one downstream station."""
        for name, river in RIVER_SYSTEMS.items():
            assert len(river.upstream_stations) >= 1, f"{name} has no upstream stations"
            assert len(river.downstream_stations) >= 1, f"{name} has no downstream stations"

    def test_upstream_stations_have_travel_time(self):
        """All upstream stations must have positive travel time."""
        for name, river in RIVER_SYSTEMS.items():
            for station in river.upstream_stations:
                assert station.travel_hours_to_downstream > 0, (
                    f"{station.name} on {name} has non-positive travel time: "
                    f"{station.travel_hours_to_downstream}"
                )

    def test_danger_levels_above_warning(self):
        """Danger level must be >= warning level for all stations."""
        for station in get_all_stations():
            assert station.danger_level_m >= station.warning_level_m, (
                f"{station.name}: danger ({station.danger_level_m}) < "
                f"warning ({station.warning_level_m})"
            )

    def test_station_coordinates_valid(self):
        """All stations must have valid Indian subcontinent coordinates."""
        for station in get_all_stations():
                                                      
            assert 8 <= station.lat <= 36, f"{station.name} lat {station.lat} out of range"
            assert 68 <= station.lon <= 98, f"{station.name} lon {station.lon} out of range"

    def test_upstream_downstream_pairs(self):
        """get_upstream_downstream_pairs should return valid pairs."""
        for river_name in RIVER_SYSTEMS:
            pairs = get_upstream_downstream_pairs(river_name)
            assert len(pairs) > 0, f"No pairs for {river_name}"
            for us, ds in pairs:
                assert us.is_upstream, f"{us.name} should be upstream"
                assert not ds.is_upstream, f"{ds.name} should be downstream"

    def test_station_lookup_by_name(self):
        """get_station_by_name should find stations case-insensitively."""
        station = get_station_by_name("guwahati")
        assert station is not None
        assert station.name == "Guwahati"
        assert station.river == "Brahmaputra"

    def test_total_station_count(self):
        """Should have 17 gauge stations total (9 upstream + 8 downstream)."""
        all_stations = get_all_stations()
        assert len(all_stations) == 17, f"Expected 17 stations, got {len(all_stations)}"

    def test_danger_discharge_defined(self):
        """All stations should have danger discharge in m³/s."""
        for station in get_all_stations():
            assert station.danger_discharge_m3s is not None, (
                f"{station.name} missing danger_discharge_m3s"
            )
            assert station.danger_discharge_m3s > 0


class TestSettings:
    """Test configuration settings."""

    def test_directories_exist(self):
        """All configured directories should be created."""
        assert DATA_DIR.exists()
        assert RAW_DATA_DIR.exists()
        assert TRAINING_DIR.exists()
        assert MODEL_DIR.exists()

    def test_alert_thresholds_ordered(self):
        """Alert thresholds must be in ascending order."""
        assert ALERT_THRESHOLDS["GREEN"] < ALERT_THRESHOLDS["YELLOW"]
        assert ALERT_THRESHOLDS["YELLOW"] < ALERT_THRESHOLDS["ORANGE"]
        assert ALERT_THRESHOLDS["ORANGE"] < ALERT_THRESHOLDS["RED"]

    def test_xgboost_params_valid(self):
        """XGBoost params should have required keys."""
        assert "n_estimators" in XGBOOST_PARAMS
        assert "max_depth" in XGBOOST_PARAMS
        assert "learning_rate" in XGBOOST_PARAMS
        assert XGBOOST_PARAMS["n_estimators"] > 0
        assert XGBOOST_PARAMS["max_depth"] > 0


class TestTrainingPairLogic:
    """Test the training pair construction logic (without actual data files)."""

    def _make_sample_discharge_df(self, n_days=100):
        """Create a sample discharge DataFrame for testing."""
        dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
        np.random.seed(42)
                                                  
        day_of_year = dates.dayofyear
        seasonal = 5000 + 3000 * np.sin(2 * np.pi * (day_of_year - 90) / 365)
        noise = np.random.normal(0, 500, n_days)
        discharge = np.maximum(seasonal + noise, 500)

        return pd.DataFrame({
            "date": dates,
            "discharge_m3s": discharge,
        })

    def test_temporal_alignment_with_lag(self):
        """Test that upstream-downstream pairs are aligned with correct time lag."""
        df_upstream = self._make_sample_discharge_df(100)
        df_downstream = self._make_sample_discharge_df(100)

        lag_hours = 48
        lag_days = lag_hours // 24

        # Align: upstream at day t should match downstream at day t + lag_days
        merged = pd.DataFrame({
            "date": df_upstream["date"].iloc[:-lag_days],
            "upstream_discharge": df_upstream["discharge_m3s"].iloc[:-lag_days].values,
            "downstream_discharge_target": df_downstream["discharge_m3s"].iloc[lag_days:].values,
        })

        assert len(merged) == len(df_upstream) - lag_days
        assert merged["date"].iloc[0] == pd.Timestamp("2020-01-01")

    def test_feature_engineering(self):
        """Test rolling features are computed correctly."""
        df = self._make_sample_discharge_df(30)
        discharge = df["discharge_m3s"]

        change_1d = discharge.diff(1)
        change_3d = discharge.diff(3)
        change_7d = discharge.diff(7)
        rolling_mean_7d = discharge.rolling(7).mean()
        rolling_max_7d = discharge.rolling(7).max()

                                                                 
        assert change_1d.iloc[7:].notna().all()
        assert change_3d.iloc[7:].notna().all()
        assert change_7d.iloc[7:].notna().all()
        assert rolling_mean_7d.iloc[7:].notna().all()
        assert rolling_max_7d.iloc[7:].notna().all()

    def test_flood_label_creation(self):
        """Test flood binary label is correctly assigned."""
        danger_level = 8000
        discharges = pd.Series([5000, 7500, 8000, 8500, 12000, 3000])
        flood_labels = (discharges > danger_level).astype(int)

        expected = pd.Series([0, 0, 0, 1, 1, 0])
        pd.testing.assert_series_equal(flood_labels, expected)

    def test_day_of_year_encoding(self):
        """Test sin/cos day-of-year encoding wraps correctly."""
        dates = pd.date_range("2020-01-01", "2020-12-31", freq="D")
        day_of_year = dates.dayofyear
        sin_doy = np.sin(2 * np.pi * day_of_year / 365)
        cos_doy = np.cos(2 * np.pi * day_of_year / 365)

                                                                   
        assert abs(sin_doy[0] - sin_doy[-1]) < 0.05
        assert abs(cos_doy[0] - cos_doy[-1]) < 0.05

                                           
        for s, c in zip(sin_doy, cos_doy):
            assert abs(s**2 + c**2 - 1.0) < 1e-10


class TestAlertClassification:
    """Test alert stage classification logic."""

    def test_green_alert(self):
        prob = 0.15
        if prob < ALERT_THRESHOLDS["YELLOW"]:
            stage = "GREEN"
        assert stage == "GREEN"

    def test_yellow_alert(self):
        prob = 0.45
        if prob >= ALERT_THRESHOLDS["RED"]:
            stage = "RED"
        elif prob >= ALERT_THRESHOLDS["ORANGE"]:
            stage = "ORANGE"
        elif prob >= ALERT_THRESHOLDS["YELLOW"]:
            stage = "YELLOW"
        else:
            stage = "GREEN"
        assert stage == "YELLOW"

    def test_orange_alert(self):
        prob = 0.72
        if prob >= ALERT_THRESHOLDS["RED"]:
            stage = "RED"
        elif prob >= ALERT_THRESHOLDS["ORANGE"]:
            stage = "ORANGE"
        elif prob >= ALERT_THRESHOLDS["YELLOW"]:
            stage = "YELLOW"
        else:
            stage = "GREEN"
        assert stage == "ORANGE"

    def test_red_alert(self):
        prob = 0.91
        if prob >= ALERT_THRESHOLDS["RED"]:
            stage = "RED"
        elif prob >= ALERT_THRESHOLDS["ORANGE"]:
            stage = "ORANGE"
        elif prob >= ALERT_THRESHOLDS["YELLOW"]:
            stage = "YELLOW"
        else:
            stage = "GREEN"
        assert stage == "RED"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])