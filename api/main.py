"""
Flood Early Warning System — FastAPI Server (Rebuilt)

16 endpoints serving real-time flood predictions, alert generation,
consequence intelligence, and system health monitoring.

Usage:
    uvicorn api.main:app --host 0.0.0.0 --port 8001 --reload
    # or via run.py:
    python run.py
"""

import sys
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.river_systems import RIVER_SYSTEMS, get_all_stations, get_station_by_name, get_river_for_district
from config.settings import (
    CORS_ORIGINS, MODEL_DIR, ALERT_THRESHOLDS,
    PROJECT_VERSION, PROJECT_NAME,
)

logger = logging.getLogger(__name__)


def _find_river_system(river_name: str):
    """Find a river system case-insensitively. Returns (exact_name, river_obj)."""
    for k, v in RIVER_SYSTEMS.items():
        if k.lower() == river_name.lower():
            return k, v
    return None, None

                                                                             
app = FastAPI(
    title=PROJECT_NAME,
    version=PROJECT_VERSION,
    description=(
        "ML-powered upstream→downstream flood prediction for Indian district "
        "administrations. Real-time predictions with consequence intelligence."
    ),
)

if CORS_ORIGINS == ["*"]:
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex="https?://.*",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
else:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

                                                                             
_predictor = None
_meteo_client = None
_ingestion_monitor = None
_consequence_engine = None


def get_predictor():
    global _predictor
    if _predictor is None:
        from ml.flood_predictor import FloodPredictor
        _predictor = FloodPredictor()
    return _predictor


def get_meteo_client():
    global _meteo_client
    if _meteo_client is None:
        from ingestion.flood_open_meteo_client import FloodOpenMeteoClient
        _meteo_client = FloodOpenMeteoClient()
    return _meteo_client


def get_monitor():
    global _ingestion_monitor
    if _ingestion_monitor is None:
        from ingestion.ingestion_monitor import IngestionMonitor
        _ingestion_monitor = IngestionMonitor()
    return _ingestion_monitor


def get_consequence_engine():
    global _consequence_engine
    if _consequence_engine is None:
        from consequence.consequence_engine import ConsequenceEngine
        _consequence_engine = ConsequenceEngine()
    return _consequence_engine


class PredictionRequest(BaseModel):
    """Upstream + weather data for flood prediction."""
    upstream_discharge: float = Field(..., description="Current upstream discharge (m³/s)")
    discharge_change_1d: float = Field(0, description="Discharge change over 1 day")
    discharge_change_3d: float = Field(0, description="Discharge change over 3 days")
    discharge_change_7d: float = Field(0, description="Discharge change over 7 days")
    rolling_mean_7d: float = Field(0, description="7-day rolling mean discharge")
    rolling_max_7d: float = Field(0, description="7-day rolling max discharge")
    rainfall_1d: float = Field(0, description="Cumulative rainfall last 1 day (mm)")
    rainfall_3d: float = Field(0, description="Cumulative rainfall last 3 days (mm)")
    rainfall_7d: float = Field(0, description="Cumulative rainfall last 7 days (mm)")
    soil_moisture: float = Field(50, description="Soil moisture (%)")
    temperature: float = Field(25, description="Temperature (°C)")
    downstream_discharge_current: float = Field(0, description="Current downstream discharge (m³/s)")


@app.get("/")
def root():
    """System information and version."""
    return {
        "system": PROJECT_NAME,
        "version": PROJECT_VERSION,
        "description": "ML-powered upstream→downstream flood prediction",
        "rivers_monitored": len(RIVER_SYSTEMS),
        "total_stations": len(get_all_stations()),
        "model_type": "XGBoost (gradient boosting)",
        "data_sources": ["GloFAS (Copernicus)", "Open-Meteo", "CWC Bulletin"],
        "documentation": "/docs",
    }


@app.get("/health")
def health():
    """System health check."""
    model_loaded = False
    try:
        info = get_predictor().get_model_info()
        model_loaded = info.get("status") == "loaded"
    except Exception:
        pass

    monitor_summary = {}
    try:
        monitor_summary = get_monitor().get_summary()
    except Exception:
        pass

    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "ingestion": monitor_summary,
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/rivers")
def list_rivers():
    """List all monitored river systems."""
    rivers = []
    for name, river in RIVER_SYSTEMS.items():
        rivers.append({
            "name": name,
            "states": river.states,
            "n_upstream": len(river.upstream_stations),
            "n_downstream": len(river.downstream_stations),
            "primary_travel_hours": river.primary_travel_hours,
            "upstream_stations": [s.name for s in river.upstream_stations],
            "downstream_stations": [s.name for s in river.downstream_stations],
        })
    return rivers


@app.get("/rivers/{river_name}")
def get_river(river_name: str):
    """Detailed info for a specific river system."""
    exact_name, river = _find_river_system(river_name)
    if not river:
        raise HTTPException(404, f"River '{river_name}' not found. Available: {list(RIVER_SYSTEMS.keys())}")

    return {
        "name": exact_name,
        "states": river.states,
        "catchment_bbox": river.catchment_bbox,
        "primary_travel_hours": river.primary_travel_hours,
        "upstream_stations": [
            {
                "name": s.name,
                "lat": s.lat,
                "lon": s.lon,
                "travel_hours": s.travel_hours_to_downstream,
                "danger_level_m": s.danger_level_m,
                "danger_discharge_m3s": s.danger_discharge_m3s,
            }
            for s in river.upstream_stations
        ],
        "downstream_stations": [
            {
                "name": s.name,
                "lat": s.lat,
                "lon": s.lon,
                "danger_level_m": s.danger_level_m,
                "danger_discharge_m3s": s.danger_discharge_m3s,
            }
            for s in river.downstream_stations
        ],
    }


@app.get("/rivers/{river_name}/stations")
def get_river_stations(river_name: str):
    """All gauge stations for a river."""
    _, river = _find_river_system(river_name)
    if not river:
        raise HTTPException(404, f"River '{river_name}' not found")

    stations = []
    for s in river.upstream_stations + river.downstream_stations:
        stations.append({
            "name": s.name,
            "river": s.river,
            "lat": s.lat,
            "lon": s.lon,
            "is_upstream": s.is_upstream,
            "travel_hours": s.travel_hours_to_downstream,
            "danger_level_m": s.danger_level_m,
            "warning_level_m": s.warning_level_m,
            "danger_discharge_m3s": s.danger_discharge_m3s,
        })
    return stations


@app.post("/predict/river/{river_name}")
def predict_river(river_name: str, req: PredictionRequest):
    """Predict downstream flood from posted upstream + weather data."""
    exact_name, river = _find_river_system(river_name)
    if not river:
        raise HTTPException(404, f"River '{river_name}' not found")

    try:
        predictor = get_predictor()
        upstream = {
            "discharge_m3s": req.upstream_discharge,
            "discharge_change_1d": req.discharge_change_1d,
            "discharge_change_3d": req.discharge_change_3d,
            "discharge_change_7d": req.discharge_change_7d,
            "rolling_mean_7d": req.rolling_mean_7d or req.upstream_discharge,
            "rolling_max_7d": req.rolling_max_7d or req.upstream_discharge,
            "downstream_discharge_current": req.downstream_discharge_current,
        }
        weather = {
            "rainfall_1d": req.rainfall_1d,
            "rainfall_3d": req.rainfall_3d,
            "rainfall_7d": req.rainfall_7d,
            "soil_moisture": req.soil_moisture,
            "temperature": req.temperature,
        }
        result = predictor.predict_upstream_to_downstream(upstream, weather, exact_name)
        return result

    except FileNotFoundError as e:
        raise HTTPException(503, f"Models not trained yet: {e}")
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(500, f"Prediction failed: {e}")


@app.get("/predict/district/{district_name}")
def predict_district(district_name: str):
    """Live prediction: fetch data from Open-Meteo and run prediction."""
                                                        
                                                                              
    target_river = None
    for river_name, river in RIVER_SYSTEMS.items():
        for station in river.downstream_stations:
            if station.name.lower() == district_name.lower():
                target_river = river_name
                break
        if target_river:
            break

                                                
    if not target_river:
        try:
            from consequence.village_loader import get_district_centroids
            districts = get_district_centroids()
            for name, info in districts.items():
                if name.lower() == district_name.lower():
                    state = info.get("state", "")
                    target_river = get_river_for_district(district_name, state)
                    break
        except Exception:
            pass

    if not target_river:
        raise HTTPException(404, f"No river found for district '{district_name}'")

    try:
        client = get_meteo_client()
        predictor = get_predictor()
        monitor = get_monitor()

        river_data = client.fetch_river_data(target_river)
        upstream = river_data.get("upstream", {})
        weather = river_data.get("weather", {})
        data_quality = river_data.get("data_quality", "unknown")

                                 
        if upstream.get("status") == "ok":
            monitor.record_success("open_meteo", upstream.get("station_name", ""))
        else:
            monitor.record_failure("open_meteo", upstream.get("station_name", ""), upstream.get("error", ""))

        result = predictor.predict_upstream_to_downstream(
            upstream, weather, target_river, data_quality=data_quality
        )
        result["district"] = district_name
        result["data_source"] = "open_meteo_live"
        return result

    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        logger.error(f"Live prediction error: {e}", exc_info=True)
        raise HTTPException(500, f"Live prediction failed: {e}")


@app.get("/predict/live")
def predict_live():
    """Run live predictions for all rivers using Open-Meteo data."""
    try:
        client = get_meteo_client()
        predictor = get_predictor()

        live_data = {}
        for river_name in RIVER_SYSTEMS:
            river_data = client.fetch_river_data(river_name)
            live_data[river_name] = river_data

        results = predictor.predict_all_rivers(live_data)
        return {
            "predictions": results,
            "timestamp": datetime.now().isoformat(),
            "n_rivers": len(results),
        }

    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        logger.error(f"Live prediction error: {e}", exc_info=True)
        raise HTTPException(500, str(e))


# 9. GET /alerts/active — Non-GREEN alerts
                                                                             
@app.get("/alerts/active")
def active_alerts():
    """Return all current non-GREEN alerts."""
    try:
        client = get_meteo_client()
        predictor = get_predictor()

        alerts = []
        for river_name in RIVER_SYSTEMS:
            river_data = client.fetch_river_data(river_name)
            result = predictor.predict_upstream_to_downstream(
                river_data.get("upstream", {}),
                river_data.get("weather", {}),
                river_name,
                data_quality=river_data.get("data_quality", "unknown"),
            )

            if result.get("alert_stage", "GREEN") != "GREEN":
                alerts.append(result)

        return {
            "active_alerts": alerts,
            "count": len(alerts),
            "timestamp": datetime.now().isoformat(),
        }

    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        return {"active_alerts": [], "count": 0, "error": str(e)}


# 10. GET /alerts/generate — Force fresh predictions
                                                                             
@app.get("/alerts/generate")
def generate_alerts():
    """Force a fresh prediction run for all rivers."""
    return predict_live()


@app.get("/districts")
def list_districts():
    """List all 65 monitored districts with river associations."""
    try:
        from consequence.village_loader import get_district_centroids
        districts = get_district_centroids()

        result = []
        for name, info in districts.items():
                                                              
            assoc_river = get_river_for_district(name, info.get("state", ""))

            result.append({
                "name": name,
                "state": info.get("state", ""),
                "lat": info.get("lat"),
                "lon": info.get("lon"),
                "associated_river": assoc_river,
            })

        return result

    except Exception as e:
                                                      
        districts = []
        for river_name, river in RIVER_SYSTEMS.items():
            for station in river.downstream_stations:
                districts.append({
                    "name": station.name,
                    "state": station.state,
                    "lat": station.lat,
                    "lon": station.lon,
                    "associated_river": river_name,
                })
        return districts


@app.get("/districts/{district_name}")
def get_district(district_name: str):
    """District detail with river association and coordinates."""
    try:
        from consequence.village_loader import get_district_centroids
        districts = get_district_centroids()

        for name, info in districts.items():
            if name.lower() == district_name.lower():
                return {
                    "name": name,
                    "state": info.get("state", ""),
                    "lat": info.get("lat"),
                    "lon": info.get("lon"),
                }

        raise HTTPException(404, f"District '{district_name}' not found")

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(404, f"District lookup failed for '{district_name}'")


@app.get("/consequence/{district_name}")
def consequence_report(district_name: str):
    """Village/road impact report for a district."""
                                                       
    target_river = None
    for river_name, river in RIVER_SYSTEMS.items():
        for station in river.downstream_stations:
            if district_name.lower() in station.name.lower():
                target_river = river_name
                break
        if target_river:
            break

    if not target_river:
                                                                      
        try:
            from consequence.village_loader import get_district_centroids
            districts = get_district_centroids()
            for name, info in districts.items():
                if name.lower() == district_name.lower():
                    state = info.get("state", "")
                    target_river = get_river_for_district(district_name, state)
                    break
        except Exception:
            pass

    if not target_river:
        raise HTTPException(404, f"No river associated with district '{district_name}'")

    try:
        client = get_meteo_client()
        predictor = get_predictor()
        engine = get_consequence_engine()

        river_data = client.fetch_river_data(target_river)
        prediction = predictor.predict_upstream_to_downstream(
            river_data.get("upstream", {}),
            river_data.get("weather", {}),
            target_river,
            data_quality=river_data.get("data_quality", "unknown"),
        )

        report = engine.assess_impact(prediction, district_name)
        return report

    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        logger.error(f"Consequence error: {e}", exc_info=True)
        raise HTTPException(500, str(e))


@app.get("/ingestion/health")
def ingestion_health():
    """Data source health and freshness status."""
    try:
        monitor = get_monitor()
        return {
            "summary": monitor.get_summary(),
            "stations": monitor.get_health_status(),
            "staleness_alerts": monitor.check_staleness(),
            "discrepancy_alerts": monitor.check_discrepancies(),
        }
    except Exception as e:
        return {"status": "unknown", "error": str(e)}


@app.get("/model/info")
def model_info():
    """Model type, training date, and performance metrics."""
    try:
        return get_predictor().get_model_info()
    except Exception as e:
        return {"status": "not_trained", "error": str(e)}


@app.get("/model/validation")
def model_validation():
    """Flood event validation results from training."""
    try:
        return get_predictor().get_validation_report()
    except Exception as e:
        return {"status": "not_available", "error": str(e)}


@app.post("/model/reload")
def reload_models():
    """Reload prediction models from disk after retraining."""
    try:
        predictor = get_predictor()
        predictor.reload_models()
        info = predictor.get_model_info()
        return {
            "status": "reloaded",
            "model_info": info,
            "timestamp": datetime.now().isoformat(),
        }
    except Exception as e:
        logger.error(f"Model reload failed: {e}", exc_info=True)
        raise HTTPException(500, f"Model reload failed: {e}")


@app.on_event("startup")
async def startup():
    """Log startup info."""
    logger.info(f"Starting {PROJECT_NAME} v{PROJECT_VERSION}")
    logger.info(f"Rivers: {list(RIVER_SYSTEMS.keys())}")
    logger.info(f"Stations: {len(get_all_stations())}")
    logger.info(f"Docs: http://localhost:8001/docs")