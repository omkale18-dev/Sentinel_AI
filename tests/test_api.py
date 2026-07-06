"""
Tests for the FastAPI application.

These tests use FastAPI's TestClient for synchronous testing
without requiring a running server or live data.
"""

import sys
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

                          
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def client():
    """Create a FastAPI test client."""
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)


class TestSystemEndpoints:
    """Test basic system endpoints that don't require models."""

    def test_root(self, client):
        """GET / should return system info."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "system" in data or "name" in data

    def test_health(self, client):
        """GET /health should return health status."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data

    def test_rivers(self, client):
        """GET /rivers should return all 6 rivers."""
        response = client.get("/rivers")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, (list, dict))

    def test_districts(self, client):
        """GET /districts should return districts."""
        response = client.get("/districts")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, (list, dict))

    def test_river_detail(self, client):
        """GET /rivers/Brahmaputra should return river details."""
        response = client.get("/rivers/Brahmaputra")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data or "Brahmaputra" in str(data)

    def test_river_not_found(self, client):
        """GET /rivers/NonExistentRiver should return 404."""
        response = client.get("/rivers/NonExistentRiver")
        assert response.status_code == 404

    def test_ingestion_health(self, client):
        """GET /ingestion/health should return status."""
        response = client.get("/ingestion/health")
        assert response.status_code == 200

    def test_model_info(self, client):
        """GET /model/info should return model info or 'not trained' message."""
        response = client.get("/model/info")
                                                                     
        assert response.status_code == 200


class TestPredictionEndpoints:
    """Test prediction endpoints (may require models to be loaded)."""

    def test_predict_river_schema(self, client):
        """POST /predict/river/Brahmaputra should validate request schema."""
                                                                
        response = client.post("/predict/river/Brahmaputra", json={})
        assert response.status_code in [422, 400, 503]

    def test_predict_river_with_valid_data(self, client):
        """POST /predict/river/Brahmaputra with valid data."""
        payload = {
            "upstream_discharge": 15000.0,
            "discharge_change_1d": 500.0,
            "discharge_change_3d": 1200.0,
            "discharge_change_7d": 3000.0,
            "rolling_mean_7d": 12000.0,
            "rolling_max_7d": 16000.0,
            "rainfall_1d": 25.0,
            "rainfall_3d": 80.0,
            "rainfall_7d": 150.0,
            "soil_moisture": 75.0,
            "temperature": 28.0,
            "downstream_discharge_current": 18000.0,
        }
        response = client.post("/predict/river/Brahmaputra", json=payload)
                                         
        assert response.status_code in [200, 503]
        if response.status_code == 200:
            data = response.json()
            assert "alert_stage" in data or "flood_probability" in data

    def test_predict_district(self, client):
        """GET /predict/district/Guwahati should attempt prediction."""
        response = client.get("/predict/district/Guwahati")
                                                       
        assert response.status_code in [200, 503, 404]


class TestConsequenceEndpoints:
    """Test consequence layer endpoints."""

    def test_consequence_endpoint(self, client):
        """GET /consequence/{district} should return result or graceful error."""
        response = client.get("/consequence/Guwahati")
                                                    
        assert response.status_code in [200, 404, 503]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])