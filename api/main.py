"""
main.py — Wildfire Early Warning Inference API
=================================================
Serves wildfire risk predictions using the 4-signal model:
NDVI dryness, temperature anomaly, wind, slope/terrain.

Implements the 3-stage warning system from our presentation script:
  Stage 1 (7-14 days out)  -> risk score 31-60  -> Yellow -> monitor advisory
  Stage 2 (2-3 days out)   -> risk score 61-75   -> Orange -> pre-position advisory
  Stage 3 (active fire)    -> NASA FIRMS hotspot detected -> Red -> evacuation

Run:
    uvicorn main:app --reload --port 8000
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import joblib
import json
import pandas as pd
import time
import sys
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "ml" / "models"
DATA_DIR = BASE_DIR / "data"

sys.path.insert(0, str(BASE_DIR / "geospatial"))
sys.path.insert(0, str(BASE_DIR / "consequence"))
from grid_risk_calculator import compute_district_grid_risk, compute_all_districts_grid_risk
from district_boundaries import DISTRICT_BOUNDARIES
from consequence_report import generate_consequence_report

app = FastAPI(title="Wildfire Early Warning API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- Load models at startup ----------------
clf = joblib.load(MODEL_DIR / "wildfire_classifier.joblib")
reg = joblib.load(MODEL_DIR / "wildfire_regressor.joblib")
bin_clf = joblib.load(MODEL_DIR / "wildfire_binary_classifier.joblib")
le = joblib.load(MODEL_DIR / "wildfire_label_encoder.joblib")
FEATURES = joblib.load(MODEL_DIR / "wildfire_features.joblib")
IMPORTANCE = joblib.load(MODEL_DIR / "wildfire_feature_importance.joblib")

with open(DATA_DIR / "wildfire_regions.json") as f:
    REGIONS = json.load(f)

# Alert thresholds per the 3-stage script: Green<31, Yellow 31-60, Orange 61-75, Red 76+
STAGE_THRESHOLDS = {"yellow": 0.31, "orange": 0.61, "red": 0.76}


# --------------- Inline FWI approximation (from weather inputs) ---------------
def _compute_fwi_approx(temp_c: float, rh: float, wind_kmh: float, precip_mm: float = 0.0):
    """Simplified FWI indices from weather — same physics as the training pipeline."""
    import math, numpy as np
    rh = max(1.0, min(99.0, rh))
    temp_c = max(-30.0, min(60.0, temp_c))
    wind_kmh = max(0.0, min(200.0, wind_kmh))

    # FFMC
    mo = 147.2 * (101.0 - 80.0) / (59.5 + 80.0)  # start from FFMC=80
    if precip_mm > 0.5:
        rf = precip_mm - 0.5
        mo = mo + 42.5 * rf * math.exp(-100.0 / (251.0 - mo)) * (1.0 - math.exp(-6.93 / rf))
        mo = min(mo, 250.0)
    ed = 0.942 * rh**0.679 + 11.0 * math.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - temp_c) * (1.0 - math.exp(-0.115 * rh))
    ew = 0.618 * rh**0.753 + 10.0 * math.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - temp_c) * (1.0 - math.exp(-0.115 * rh))
    if mo > ed:
        k = 0.424 * (1.0 - (rh / 100.0)**1.7) + 0.0694 * math.sqrt(wind_kmh) * (1.0 - (rh / 100.0)**8)
        k *= 0.581 * math.exp(0.0365 * temp_c)
        m = ed + (mo - ed) * 10.0 ** (-k)
    elif mo < ew:
        k = 0.424 * (1.0 - ((100.0 - rh) / 100.0)**1.7) + 0.0694 * math.sqrt(wind_kmh) * (1.0 - ((100.0 - rh) / 100.0)**8)
        k *= 0.581 * math.exp(0.0365 * temp_c)
        m = ew - (ew - mo) * 10.0 ** (-k)
    else:
        m = mo
    ffmc = float(np.clip(59.5 * (250.0 - m) / (147.2 + m), 0.0, 101.0))

    # DMC (simplified)
    k_dmc = 1.894 * (temp_c + 1.1) * (100.0 - rh) * 1.6e-4
    dmc = float(np.clip(40.0 + 100.0 * k_dmc, 0.0, 500.0))

    # DC (simplified)
    v = 0.36 * (temp_c + 2.8)
    dc = float(np.clip(250.0 + 0.5 * v, 0.0, 1000.0))

    # ISI
    fw = math.exp(0.05039 * wind_kmh)
    fm = math.exp(-0.1386 * m) * (1.0 + m**5.31 / 4.93e7)
    isi = float(np.clip(0.208 * fw * fm, 0.0, 100.0))

    return {"ffmc": round(ffmc, 2), "dmc": round(dmc, 2), "dc": round(dc, 2), "isi": round(isi, 2)}


# ---------------- Schemas ----------------
class WildfireInput(BaseModel):
    # --- Required: basic weather (minimum needed for prediction) ---
    current_temp_c: float = Field(..., description="Air temperature in Celsius")
    humidity_pct: float = Field(..., ge=0, le=100, description="Relative humidity %")
    wind_speed_kmh: float = Field(..., ge=0, description="Wind speed in km/h")

    # --- Optional weather (good to provide, defaults applied if missing) ---
    wind_gust_kmh: float = Field(0.0, ge=0, description="Wind gust speed km/h (defaults to 1.4x wind_speed)")
    temp_anomaly_c: float = Field(0.0, description="Temp vs 10-yr historical avg (0 if unknown)")

    # --- Optional terrain (defaults to moderate hill) ---
    slope_deg: float = Field(15.0, ge=0, le=90)
    south_facing_slope: int = Field(0, ge=0, le=1, description="1 if slope faces south/west")
    elevation_m: float = Field(800.0, ge=0)

    # --- Optional context ---
    human_activity_idx: float = Field(50.0, ge=0, le=100, description="Human pressure 0-100")
    historical_fire_freq: int = Field(3, ge=0, description="Historical fires in this area")

    # --- FWI indices: auto-computed from weather if not provided ---
    ffmc: Optional[float] = Field(None, ge=0, le=101, description="Fine Fuel Moisture Code (auto-computed if omitted)")
    dmc: Optional[float] = Field(None, ge=0, description="Duff Moisture Code (auto-computed if omitted)")
    dc: Optional[float] = Field(None, ge=0, description="Drought Code (auto-computed if omitted)")
    isi: Optional[float] = Field(None, ge=0, description="Initial Spread Index (auto-computed if omitted)")

    # --- Deprecated leakage fields: accepted but ignored by model ---
    ndvi: Optional[float] = Field(None, description="Deprecated — not used by model (was synthetic data)")
    ndvi_14d_trend: Optional[float] = Field(None, description="Deprecated — not used by model")
    days_since_rain: Optional[float] = Field(None, description="Deprecated — not used by model")


class ActiveFireInput(BaseModel):
    """Stage 3: NASA FIRMS hotspot already detected — calculate spread, not risk."""
    lat: float
    lon: float
    satellite_frp_mw: float = Field(..., ge=0, description="Fire Radiative Power from FIRMS")
    satellite_brightness_k: float = Field(..., ge=0)
    satellite_confidence_pct: float = Field(..., ge=0, le=100)
    wind_speed_kmh: float = Field(..., ge=0)
    wind_direction_deg: float = Field(..., ge=0, le=360)
    slope_deg: float = Field(..., ge=0, le=90)
    nearest_village_distance_km: float = Field(..., ge=0)


# ---------------- Core prediction logic ----------------
def predict_wildfire(data: dict):
    X = pd.DataFrame([data])[FEATURES]
    level_idx = clf.predict(X)[0]
    level = le.inverse_transform([level_idx])[0]
    proba = clf.predict_proba(X)[0]
    score = float(reg.predict(X)[0])
    score = max(0.0, min(1.0, score))
    fire_prob = float(bin_clf.predict_proba(X)[0][1])

    stage = classify_stage(score, level, fire_prob)
    spread_potential = classify_spread(data["wind_speed_kmh"], data["isi"])
    driving_factors = top_driving_factors(data)

    return {
        "risk_level": level,
        "risk_score_pct": round(score * 100, 1),
        "fire_occurrence_probability_pct": round(fire_prob * 100, 1),
        "class_probabilities": {
            cls: round(float(p), 3) for cls, p in zip(le.classes_, proba)
        },
        "warning_stage": stage,
        "spread_potential": spread_potential,
        "driving_factors": driving_factors,
        "alert_triggered": stage["stage"] >= 1
    }


def classify_stage(score: float, risk_level: str = "Low", fire_prob: float = 0.0):
    """
    Classify warning stage using classifier risk_level + fire probability as
    primary signals. The regressor score is secondary (used for tie-breaking).
    ERA5-trained model scores are compressed to 0.15-0.50 range, so the old
    absolute thresholds (0.61, 0.76) are never reached.

    Stage logic:
      RED    → risk=High AND fire_prob>=85%   (imminent threat)
      ORANGE → risk=High OR fire_prob>=70%    (high alert)
      YELLOW → risk=Medium OR fire_prob>=40%  (monitor)
      GREEN  → risk=Low                       (safe)
    """
    if risk_level == "High" and fire_prob >= 0.85:
        return {
            "stage": 3, "label": "RED - Critical",
            "window": "Imminent / Active risk",
            "action": "Suspend forest access. Pre-position fire trucks at entry points. "
                      "Put forest guards on continuous patrol. Notify district collector."
        }
    if risk_level == "High" or fire_prob >= 0.70:
        return {
            "stage": 2, "label": "ORANGE - High Alert",
            "window": "2-3 days",
            "action": "Pre-position fire trucks at forest entry points. "
                      "Suspend tourist entry to this zone. Increase patrol frequency."
        }
    if risk_level == "Medium" or fire_prob >= 0.40 or score >= 0.24:
        return {
            "stage": 1, "label": "YELLOW - Monitor",
            "window": "7-14 days",
            "action": "Inspect fire lines. Clear dry debris from forest floor. "
                      "Keep water tankers on standby."
        }
    return {
        "stage": 0, "label": "GREEN - Safe",
        "window": "N/A",
        "action": "No action needed. Routine monitoring continues."
    }


def classify_spread(wind_speed_kmh: float, isi: float):
    if wind_speed_kmh > 35 or isi > 25:
        return "Rapid"
    elif wind_speed_kmh > 18 or isi > 12:
        return "Moderate"
    return "Slow"


def top_driving_factors(data: dict, top_n=3):
    """Surfaces the highest-importance features with their actual current values,
    for the dashboard popup explainability requirement."""
    sorted_feats = sorted(IMPORTANCE.items(), key=lambda x: -x[1])[:top_n]
    return [
        {"feature": f, "value": data.get(f), "importance": round(w, 3)}
        for f, w in sorted_feats
    ]


def estimate_spread_time_to_village(frp_mw: float, wind_speed_kmh: float,
                                     slope_deg: float, distance_km: float):
    """Stage 3 active-fire spread estimate — simplified rate-of-spread model.
    Base ROS scaled by wind and slope (doubling per 10deg, per NPS research).
    Real-world forward ROS for wind-driven wildfires typically ranges 0.5-6 km/h
    (extreme wind-driven crown fires can exceed this, but 6 km/h is a reasonable
    operational ceiling for a simplified planning estimate). Capped accordingly."""
    base_ros_kmh = 0.15 + (frp_mw / 400)             # bigger fire = faster base spread
    wind_factor = 1 + (wind_speed_kmh / 60)
    slope_factor = 1 + (slope_deg / 35)               # gentler scaling than raw NPS doubling
    effective_ros_kmh = base_ros_kmh * wind_factor * slope_factor
    effective_ros_kmh = min(max(effective_ros_kmh, 0.05), 6.0)  # operational planning cap
    hours_to_reach = distance_km / effective_ros_kmh
    return round(hours_to_reach, 1), round(effective_ros_kmh, 2)


# ---------------- Routes ----------------
@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": True, "timestamp": time.time()}


@app.post("/predict/wildfire")
def predict_wildfire_route(payload: WildfireInput):
    data = payload.dict()

    # Auto-fill wind_gust if not provided
    if not data["wind_gust_kmh"]:
        data["wind_gust_kmh"] = data["wind_speed_kmh"] * 1.4

    # Auto-compute FWI indices if not provided by caller
    if any(data[v] is None for v in ["ffmc", "dmc", "dc", "isi"]):
        fwi = _compute_fwi_approx(
            temp_c=data["current_temp_c"],
            rh=data["humidity_pct"],
            wind_kmh=data["wind_speed_kmh"]
        )
        data["ffmc"] = data["ffmc"] if data["ffmc"] is not None else fwi["ffmc"]
        data["dmc"]  = data["dmc"]  if data["dmc"]  is not None else fwi["dmc"]
        data["dc"]   = data["dc"]   if data["dc"]   is not None else fwi["dc"]
        data["isi"]  = data["isi"]  if data["isi"]  is not None else fwi["isi"]

    result = predict_wildfire(data)
    result["fwi_computed"] = {"ffmc": data["ffmc"], "dmc": data["dmc"],
                               "dc": data["dc"], "isi": data["isi"]}
    return result


@app.post("/predict/active-fire")
def predict_active_fire_route(payload: ActiveFireInput):
    """Stage 3: fire already detected by NASA FIRMS - estimate time to reach nearest village."""
    hours, ros = estimate_spread_time_to_village(
        payload.satellite_frp_mw, payload.wind_speed_kmh,
        payload.slope_deg, payload.nearest_village_distance_km
    )
    return {
        "location": {"lat": payload.lat, "lon": payload.lon},
        "fire_radiative_power_mw": payload.satellite_frp_mw,
        "detection_confidence_pct": payload.satellite_confidence_pct,
        "effective_rate_of_spread_kmh": ros,
        "estimated_hours_to_nearest_village": hours,
        "recommended_action": (
            f"Active fire detected. At current wind and slope conditions, fire will reach "
            f"the nearest village in approximately {hours} hours. Begin evacuation immediately "
            f"and block access roads in the fire's path."
        ) if hours < 24 else (
            "Active fire detected but spread toward nearest village is slow under current "
            "conditions. Continue monitoring wind direction changes."
        )
    }


@app.get("/predict/district/{district_name}")
def predict_district_live(district_name: str):
    """
    ONE-CALL LIVE PREDICTION for any district.
    Fetches REAL weather from Open-Meteo (no API key needed),
    fills in the model features, and returns a full risk prediction.

    This is the endpoint that makes the system truly live — no manual
    sensor data entry required. Just pass a district name and get back
    a real prediction using today's actual weather.
    """
    sys.path.insert(0, str(BASE_DIR / "ingestion"))
    sys.path.insert(0, str(BASE_DIR / "geospatial"))

    from weather import (
        fetch_weather as fetch_weather_for_district, fetch_historical as fetch_historical_baseline,
        to_model_features as to_wildfire_features, WeatherClientError as OpenMeteoClientError
    )
    from district_boundaries import DISTRICT_BOUNDARIES

    # 1. Check district exists
    matched = next(
        (d for d in DISTRICT_BOUNDARIES if d.lower() == district_name.lower()),
        None
    )
    if not matched:
        raise HTTPException(
            status_code=404,
            detail=f"District '{district_name}' not found. Try: Chamoli, Nainital, Kullu, Shimla Rural, Similipal, Nayagarh"
        )

    # 2. Fetch live weather from Open-Meteo
    weather_source = "live_open_meteo"
    try:
        weather_json = fetch_weather_for_district(matched, forecast_days=7, timeout=10)

        # Fetch 30-day historical baseline for temp_anomaly_c
        try:
            hist = fetch_historical_baseline(matched, days_back=30, timeout=10)
            hist_temps = hist.get("daily", {}).get("temperature_2m_max", [])
            hist_avg = sum(hist_temps) / len(hist_temps) if hist_temps else None
        except Exception:
            hist_avg = None

        weather_features = to_wildfire_features(weather_json, historical_avg_temp_c=hist_avg)

    except (OpenMeteoClientError, Exception) as e:
        # Graceful fallback to district anchor data if Open-Meteo fails
        weather_source = "fallback_anchor_data"
        district_info = DISTRICT_BOUNDARIES[matched]
        anchor = district_info.get("anchor_weather", {})
        weather_features = {
            "current_temp_c": anchor.get("temp_c", 28.0),
            "temp_anomaly_c": anchor.get("temp_anomaly_c", 2.0),
            "humidity_pct": anchor.get("humidity_pct", 40.0),
            "wind_speed_kmh": anchor.get("wind_speed_kmh", 20.0),
            "wind_direction_deg": anchor.get("wind_direction_deg", 270.0),
            "days_since_rain": anchor.get("days_since_rain", 10),
            "_source": f"fallback (open-meteo error: {str(e)[:80]})"
        }

    # 3. Build full feature dict (weather + district static features)
    district_info = DISTRICT_BOUNDARIES[matched]
    static = district_info.get("static_features", {})

    feature_dict = {
        # Weather features (real from Open-Meteo)
        "current_temp_c": weather_features.get("current_temp_c") or 28.0,
        "temp_anomaly_c": weather_features.get("temp_anomaly_c") or 2.0,
        "humidity_pct": weather_features.get("humidity_pct") or 40.0,
        "wind_speed_kmh": weather_features.get("wind_speed_kmh") or 20.0,
        "wind_gust_kmh": (weather_features.get("wind_speed_kmh") or 20.0) * 1.4,
        "days_since_rain": weather_features.get("days_since_rain") or 10,

        # Static/anchor features from district profile
        "ndvi": static.get("ndvi", 0.35),
        "ndvi_14d_trend": static.get("ndvi_14d_trend", -0.02),
        "slope_deg": static.get("slope_deg", 15.0),
        "south_facing_slope": static.get("south_facing_slope", 0),
        "elevation_m": static.get("elevation_m", 1000.0),
        "ffmc": static.get("ffmc", 80.0),
        "dmc": static.get("dmc", 40.0),
        "dc": static.get("dc", 250.0),
        "isi": static.get("isi", 8.0),
        "human_activity_idx": static.get("human_activity_idx", 0.5),
        "historical_fire_freq": static.get("historical_fire_freq", 0.3),
    }

    # 4. Check NASA FIRMS for active fires in this district right now
    firms_stage3 = None
    try:
        from nasa_firms import get_map_key, fetch_hotspots as fetch_hotspots_for_district, FirmsClientError
        key = get_map_key()
        firms_df = fetch_hotspots_for_district(matched, map_key=key, day_range=1, timeout=8)
        if not firms_df.empty:
            # count confirmed hotspots (confidence >= nominal)
            confirmed = firms_df[firms_df.apply(
                lambda r: (
                    lambda c: c >= 50 if isinstance(c, (int, float))
                    else str(c).lower() in ("n", "h", "nominal", "high")
                )(r.get("confidence", r.get("CONFIDENCE", 0))),
                axis=1
            )]
            if len(confirmed) > 0:
                firms_stage3 = {
                    "confirmed_hotspots": len(confirmed),
                    "max_frp_mw": float(confirmed.get("frp", confirmed.get("FRP", pd.Series([0]))).max()),
                    "action": f"STAGE 3 RED — {len(confirmed)} confirmed NASA FIRMS hotspot(s) detected. "
                              "Evacuate nearest villages. Block access roads in fire path."
                }
    except Exception:
        pass  # FIRMS not configured or network error — continue with model-only prediction

    # 5. Run model prediction
    prediction = predict_wildfire(feature_dict)

    # Auto-escalate to Stage 3 RED if NASA confirms active fire
    if firms_stage3:
        prediction["warning_stage"] = {
            "stage": 3, "label": "RED - Critical (NASA FIRMS Confirmed)",
            "window": "NOW — Active fire detected by satellite",
            "action": firms_stage3["action"]
        }
        prediction["alert_triggered"] = True

    # 6. Return full response
    return {
        "district": matched,
        "state": district_info.get("state", ""),
        "weather_source": weather_source,
        "live_weather": {
            "temperature_c": feature_dict["current_temp_c"],
            "temp_anomaly_c": feature_dict["temp_anomaly_c"],
            "humidity_pct": feature_dict["humidity_pct"],
            "wind_speed_kmh": feature_dict["wind_speed_kmh"],
            "days_since_rain": feature_dict["days_since_rain"],
        },
        "prediction": prediction,
        "note": (
            "Weather fetched live from Open-Meteo. NDVI/slope/FWI from district anchor profile."
            if weather_source == "live_open_meteo"
            else f"Open-Meteo unavailable, used cached anchor data. ({weather_features.get('_source', '')})"
        )
    }



def run_prediction_for_region(r: dict):
    return predict_wildfire(r["sensor_data"])


@app.get("/regions")
def list_regions():
    results = []
    for r in REGIONS:
        pred = run_prediction_for_region(r)
        results.append({**{k: v for k, v in r.items() if k != "sensor_data"},
                         "sensor_data": r["sensor_data"], "prediction": pred})
    return {"count": len(results), "regions": results}


@app.get("/regions/{name}")
def get_region(name: str):
    r = next((r for r in REGIONS if r["name"].lower() == name.lower()), None)
    if not r:
        raise HTTPException(status_code=404, detail="Region not found")
    pred = run_prediction_for_region(r)
    return {**r, "prediction": pred}


@app.get("/alerts")
def get_alerts():
    active = []
    for r in REGIONS:
        pred = run_prediction_for_region(r)
        if pred["alert_triggered"]:
            active.append({
                "region": r["name"], "state": r["state"], "forest_range": r.get("forest_range"),
                "lat": r["lat"], "lon": r["lon"],
                "risk_level": pred["risk_level"], "risk_score_pct": pred["risk_score_pct"],
                "warning_stage": pred["warning_stage"],
                "message": generate_alert_message(r, pred)
            })
    active.sort(key=lambda a: -a["risk_score_pct"])
    return {"active_alerts": len(active), "alerts": active}


def generate_alert_message(region: dict, pred: dict):
    stage = pred["warning_stage"]
    return (
        f"WILDFIRE {stage['label']}: {region['name']}, {region['state']} "
        f"({region.get('forest_range', '')}) — {pred['risk_level']} risk ({pred['risk_score_pct']}%). "
        f"Window: {stage['window']}. Spread potential: {pred['spread_potential']}. "
        f"Action: {stage['action']}"
    )


@app.get("/national/districts")
def list_national_districts(state: str = None):
    """Lists all wildfire-relevant districts nationally (real Census 2011
    boundaries, filtered by state forest cover) — optionally filtered to
    one state. Each entry shows whether it's a Tier-1 pilot district
    (hand-tuned data) or Tier-2 (coarse state-fallback data)."""
    sys.path.insert(0, str(BASE_DIR / "geospatial"))
    from national_district_loader import build_national_district_registry

    result = build_national_district_registry()
    registry = result["registry"]
    if state:
        registry = {k: v for k, v in registry.items() if v["state"].lower() == state.lower()}

    return {
        "total_districts": len(registry),
        "relevant_states": result["relevant_states"],
        "scope_note": result["scope_note"],
        "districts": [
            {"name": name, "state": d["state"], "center": d["center"],
             "is_pilot_district": d["is_pilot_district"],
             "data_quality_tier": "pilot_district_tuned" if d["is_pilot_district"] else "state_fallback"}
            for name, d in registry.items()
        ]
    }


@app.get("/national/districts/{district_name}/grid")
def get_national_district_grid(district_name: str):
    """Full H3 grid risk map for any of the 275 nationally wildfire-
    relevant districts (not just the original 6 pilots), using real
    Census 2011 boundaries. Data quality is honestly tiered per cell —
    pilot districts use hand-tuned anchors, all others use coarse
    state-level climate fallback pending real GEE/IMD ingestion."""
    sys.path.insert(0, str(BASE_DIR / "geospatial"))
    from national_district_loader import build_national_district_registry
    from grid_risk_calculator import compute_national_district_grid_risk

    result = build_national_district_registry()
    matched = next((d for d in result["registry"] if d.lower() == district_name.lower()), None)
    if not matched:
        raise HTTPException(
            status_code=404,
            detail=f"District '{district_name}' not found in wildfire-relevant national registry "
                   f"({result['total_districts']} districts across {len(result['relevant_states'])} states)"
        )

    cells = compute_national_district_grid_risk(matched, result["registry"][matched])
    risk_counts = {}
    tier_counts = {}
    for c in cells:
        risk_counts[c["risk_level"]] = risk_counts.get(c["risk_level"], 0) + 1
        tier_counts[c["data_quality_tier"]] = tier_counts.get(c["data_quality_tier"], 0) + 1

    return {
        "district": matched,
        "state": result["registry"][matched]["state"],
        "total_cells": len(cells),
        "risk_distribution": risk_counts,
        "data_quality_distribution": tier_counts,
        "cells": cells
    }


@app.get("/ingestion/openmeteo-status")
def openmeteo_ingestion_status():
    """Reports whether live Open-Meteo weather data is active, or the
    system has fallen back to synthetic/anchor weather data. Open-Meteo
    replaces IMD as the weather source - chosen because IMD requires a
    gov.in/nic.in email and institutional permission letter, while
    Open-Meteo needs no authentication or approval at all."""
    try:
        sys.path.insert(0, str(BASE_DIR / "ingestion"))
        from weather import fetch_weather as fetch_weather_for_district, WeatherClientError as OpenMeteoClientError

        try:
            data = fetch_weather_for_district("Chamoli", forecast_days=1, timeout=8)
            current = data.get("current", {})
            return {
                "live_data_active": True, "mode": "live",
                "source": "open-meteo.com (no-auth, replaces IMD)",
                "sample_check": f"Chamoli current: {current.get('temperature_2m')}C, "
                                 f"{current.get('relative_humidity_2m')}% humidity"
            }
        except OpenMeteoClientError as e:
            return {"live_data_active": False, "mode": "synthetic", "reason": str(e)}
    except ImportError:
        return {"live_data_active": False, "reason": "ingestion module not available", "mode": "synthetic"}


@app.get("/ingestion/gee-status")
def gee_ingestion_status():
    """Reports whether live Google Earth Engine NDVI data is actually
    being used right now, or whether the system is falling back to
    synthetic/interpolated NDVI. Mirrors the FIRMS status pattern."""
    try:
        sys.path.insert(0, str(BASE_DIR / "ingestion"))
        from gee_ndvi import get_ndvi_for_district, GeeClientError, GEE_PROJECT_ID

        try:
            result = get_ndvi_for_district("Chamoli")
            return {
                "live_data_active": True, "mode": "live",
                "project": GEE_PROJECT_ID,
                "sample_check": f"Chamoli mean NDVI: {result['mean_ndvi']}"
            }
        except GeeClientError as e:
            return {
                "live_data_active": False, "mode": "synthetic",
                "project": GEE_PROJECT_ID, "reason": str(e)
            }
    except ImportError:
        return {"live_data_active": False, "reason": "ingestion module not available", "mode": "synthetic"}


@app.get("/ingestion/firms-status")
def firms_ingestion_status():
    """Reports whether live NASA FIRMS data is actually being used right
    now, or whether the system is falling back to synthetic grid data.
    Designed to be shown honestly on the dashboard (e.g. a small badge)
    rather than silently presenting synthetic data as if it were live."""
    try:
        sys.path.insert(0, str(BASE_DIR / "ingestion"))
        from nasa_firms import get_map_key, fetch_hotspots as fetch_hotspots_for_district, FirmsClientError
        try:
            key = get_map_key()
        except FirmsClientError as e:
            return {"live_data_active": False, "reason": str(e), "mode": "synthetic"}

        try:
            df = fetch_hotspots_for_district("Chamoli", map_key=key, timeout=8)
            return {
                "live_data_active": True, "mode": "live",
                "sample_check": f"Chamoli: {len(df)} hotspot(s) in live FIRMS data"
            }
        except FirmsClientError as e:
            return {"live_data_active": False, "reason": str(e), "mode": "synthetic"}
    except ImportError:
        return {"live_data_active": False, "reason": "ingestion module not available", "mode": "synthetic"}


@app.get("/live/active-fires")
def get_live_active_fires(day_range: int = 1):
    """
    Live NASA FIRMS satellite fire detections for all 275 wildfire-relevant
    districts across India (Uttarakhand, Himachal Pradesh, Madhya Pradesh,
    Odisha, Jharkhand, Assam, Kerala, Chhattisgarh and more).
    Returns active hotspots detected within the last `day_range` days (1-5).
    Zero hotspots = no active fires right now (expected most of the time).
    Source: VIIRS SNPP NRT (375m resolution, ~3hr latency after overpass).
    Requires FIRMS_MAP_KEY environment variable.
    """
    sys.path.insert(0, str(BASE_DIR / "ingestion"))
    from nasa_firms import get_map_key, fetch_all_districts as fetch_hotspots_all_districts, FirmsClientError

    try:
        key = get_map_key()
    except FirmsClientError as e:
        raise HTTPException(status_code=503, detail=f"FIRMS not configured: {e}")

    try:
        df = fetch_hotspots_all_districts(map_key=key, day_range=day_range)
    except FirmsClientError as e:
        raise HTTPException(status_code=502, detail=f"FIRMS fetch failed: {e}")

    if df.empty:
        return {
            "active_fires_detected": 0,
            "day_range": day_range,
            "source": "NASA FIRMS VIIRS SNPP NRT",
            "message": "No active fire hotspots detected in any monitored district",
            "hotspots": []
        }

    hotspots = []
    for _, row in df.iterrows():
        frp = row.get("frp", row.get("FRP", 0))
        confidence = row.get("confidence", row.get("CONFIDENCE", 50))
        if isinstance(confidence, str):
            confidence_map = {"l": 30, "low": 30, "n": 70, "nominal": 70, "h": 90, "high": 90}
            confidence = confidence_map.get(str(confidence).lower(), 50)
        bright = row.get("bright_ti4", row.get("brightness", row.get("BRIGHTNESS", 330)))
        hotspots.append({
            "district": row.get("district", "unknown"),
            "lat": float(row.get("latitude", 0)),
            "lon": float(row.get("longitude", 0)),
            "frp_mw": float(frp) if pd.notna(frp) else 0.0,
            "brightness_k": float(bright) if pd.notna(bright) else 330.0,
            "confidence_pct": float(confidence),
            "acq_date": str(row.get("acq_date", "")),
            "acq_time": str(row.get("acq_time", "")),
            "satellite": str(row.get("satellite", "SNPP")),
            "daynight": str(row.get("daynight", "D")),
            "warning": "STAGE 3 — ACTIVE FIRE DETECTED" if float(confidence) >= 50 else "low confidence detection"
        })

    return {
        "active_fires_detected": len(hotspots),
        "day_range": day_range,
        "source": "NASA FIRMS VIIRS SNPP NRT",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "hotspots": sorted(hotspots, key=lambda h: -h["frp_mw"])
    }


@app.get("/live/active-fires/{district_name}")
def get_district_active_fires(district_name: str, day_range: int = 1):
    """
    Live NASA FIRMS fire detections for one district only.
    Use this to check a specific district before or after a risk prediction.
    """
    matched = next((d for d in DISTRICT_BOUNDARIES if d.lower() == district_name.lower()), None)
    if not matched:
        raise HTTPException(status_code=404, detail=f"District '{district_name}' not monitored")

    sys.path.insert(0, str(BASE_DIR / "ingestion"))
    from nasa_firms import get_map_key, fetch_hotspots as fetch_hotspots_for_district, FirmsClientError

    try:
        key = get_map_key()
        df = fetch_hotspots_for_district(matched, map_key=key, day_range=day_range)
    except FirmsClientError as e:
        raise HTTPException(status_code=502, detail=f"FIRMS error: {e}")

    confirmed = df[df.apply(
        lambda r: (
            lambda c: c >= 50 if isinstance(c, (int, float))
            else c.lower() in ("n", "h", "nominal", "high")
        )(r.get("confidence", r.get("CONFIDENCE", 0))),
        axis=1
    )] if not df.empty else df

    return {
        "district": matched,
        "state": DISTRICT_BOUNDARIES[matched]["state"],
        "active_fire_confirmed": len(confirmed) > 0,
        "total_hotspots": len(df),
        "confirmed_hotspots": len(confirmed),
        "day_range": day_range,
        "source": "NASA FIRMS VIIRS SNPP NRT",
        "action": (
            f"STAGE 3 RED — {len(confirmed)} confirmed NASA hotspot(s). "
            "Evacuate nearest villages. Block access roads in fire path."
            if len(confirmed) > 0 else
            "No confirmed active fires. Continue model-based risk monitoring."
        )
    }


@app.get("/analytics/feature-importance")
def feature_importance():
    return {"hazard": "wildfire", "feature_importance": IMPORTANCE}


@app.get("/analytics/model-info")
def model_info():
    return {
        "wildfire_model": {
            "algorithm": "XGBoost",
            "features": FEATURES,
            "classes": list(le.classes_),
            "signals": ["NDVI (vegetation dryness)", "Temperature anomaly", "Wind speed/direction",
                        "Slope angle & aspect"]
        }
    }


# ==================== GRID MAPPING (Module 2) ====================

@app.get("/districts")
def list_districts():
    """Lists all monitored districts with their state and forest range."""
    return {
        "count": len(DISTRICT_BOUNDARIES),
        "districts": [
            {"name": name, "state": d["state"], "forest_range": d["forest_range"],
             "center": d["center"]}
            for name, d in DISTRICT_BOUNDARIES.items()
        ]
    }


@app.get("/districts/{district_name}/grid")
def get_district_grid(district_name: str):
    """Full H3 hexagonal grid risk map for one district — replaces the
    old 6-point /regions endpoint with true area coverage. Returns every
    grid cell with its risk score, polygon boundary (for Leaflet), and
    sensor snapshot, computed via one vectorized batch prediction call."""
    matched = next((d for d in DISTRICT_BOUNDARIES if d.lower() == district_name.lower()), None)
    if not matched:
        raise HTTPException(status_code=404, detail=f"District '{district_name}' not monitored")
    cells = compute_district_grid_risk(matched)
    risk_counts = {}
    for c in cells:
        risk_counts[c["risk_level"]] = risk_counts.get(c["risk_level"], 0) + 1
    return {
        "district": matched,
        "total_cells": len(cells),
        "risk_distribution": risk_counts,
        "cells": cells
    }


@app.get("/grid/national")
def get_national_grid():
    """Full grid risk map across all 6 monitored districts in one call —
    powers the national/multi-district overview map."""
    all_results = compute_all_districts_grid_risk()
    total_cells = sum(len(v) for v in all_results.values())
    return {
        "total_districts": len(all_results),
        "total_cells": total_cells,
        "districts": all_results
    }


# ==================== CONSEQUENCE LAYER (Module 3) ====================

class ConsequenceRequest(BaseModel):
    lat: float
    lon: float
    district: str
    risk_score_pct: float = Field(..., ge=0, le=100)
    risk_level: str
    wind_speed_kmh: float = Field(..., ge=0)
    wind_direction_deg: float = Field(..., ge=0, le=360, description="Direction wind is blowing TOWARD")
    slope_deg: float = Field(..., ge=0, le=90)


@app.post("/consequence/report")
def consequence_report_route(payload: ConsequenceRequest):
    """Full operational consequence report: which villages are threatened
    and when, which roads become impassable and when, and the threat cone
    polygon for map rendering. Uses real GeoNames village data and real
    OpenStreetMap road data when cached (see village_loader.py and
    road_fetcher.py). Resource/depot recommendations removed - no reliable
    public data source exists for fire truck depot locations."""
    matched = next((d for d in DISTRICT_BOUNDARIES if d.lower() == payload.district.lower()), None)
    if not matched:
        raise HTTPException(status_code=404, detail=f"District '{payload.district}' not monitored")

    report = generate_consequence_report(
        source_lat=payload.lat, source_lon=payload.lon, district_name=matched,
        risk_score_pct=payload.risk_score_pct, risk_level=payload.risk_level,
        wind_speed_kmh=payload.wind_speed_kmh, wind_direction_deg=payload.wind_direction_deg,
        slope_deg=payload.slope_deg
    )
    return report


@app.get("/consequence/district-summary/{district_name}")
def district_consequence_summary(district_name: str):
    """Convenience endpoint: finds the highest-risk cell in a district's
    grid and automatically generates its consequence report — one call to
    get from 'what's the worst spot right now' to 'who needs to evacuate'."""
    matched = next((d for d in DISTRICT_BOUNDARIES if d.lower() == district_name.lower()), None)
    if not matched:
        raise HTTPException(status_code=404, detail=f"District '{district_name}' not monitored")

    cells = compute_district_grid_risk(matched)
    if not cells:
        raise HTTPException(status_code=404, detail="No grid cells found for this district")

    worst_cell = max(cells, key=lambda c: c["risk_score_pct"])
    if worst_cell["risk_score_pct"] < 31:
        return {
            "district": matched,
            "status": "No significant risk currently detected in this district",
            "highest_risk_cell": worst_cell
        }

    snap = worst_cell["sensor_snapshot"]
    # assume worst-case wind blows toward the nearest village direction —
    # in a real system this comes from the actual IMD wind direction forecast
    report = generate_consequence_report(
        source_lat=worst_cell["lat"], source_lon=worst_cell["lon"], district_name=matched,
        risk_score_pct=worst_cell["risk_score_pct"], risk_level=worst_cell["risk_level"],
        wind_speed_kmh=snap["wind_speed_kmh"], wind_direction_deg=90,  # placeholder direction
        slope_deg=snap["slope_deg"]
    )
    report["note"] = (
        "Wind direction for this auto-summary defaults to due-east (90°) as a "
        "placeholder since this grid cell has no live wind-direction sensor reading. "
        "Use POST /consequence/report with a real wind_direction_deg for accurate results."
    )
    return report

