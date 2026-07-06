"""
State-level climate fallback values for districts without specific data.
Used as a baseline when live weather or NDVI is unavailable.
"""

STATE_CLIMATE_FALLBACK = {
    "Uttarakhand": {"ndvi": 0.35, "current_temp_c": 26, "humidity_pct": 42, "wind_speed_kmh": 18},
    "Himachal Pradesh": {"ndvi": 0.38, "current_temp_c": 24, "humidity_pct": 45, "wind_speed_kmh": 16},
    "Jammu & Kashmir": {"ndvi": 0.32, "current_temp_c": 22, "humidity_pct": 40, "wind_speed_kmh": 17},
    "Sikkim": {"ndvi": 0.42, "current_temp_c": 23, "humidity_pct": 55, "wind_speed_kmh": 14},
    "Arunachal Pradesh": {"ndvi": 0.50, "current_temp_c": 25, "humidity_pct": 65, "wind_speed_kmh": 12},
    "Assam": {"ndvi": 0.40, "current_temp_c": 29, "humidity_pct": 70, "wind_speed_kmh": 11},
    "Meghalaya": {"ndvi": 0.48, "current_temp_c": 24, "humidity_pct": 72, "wind_speed_kmh": 13},
    "Nagaland": {"ndvi": 0.46, "current_temp_c": 24, "humidity_pct": 68, "wind_speed_kmh": 12},
    "Manipur": {"ndvi": 0.44, "current_temp_c": 24, "humidity_pct": 66, "wind_speed_kmh": 11},
    "Mizoram": {"ndvi": 0.50, "current_temp_c": 23, "humidity_pct": 70, "wind_speed_kmh": 10},
    "Tripura": {"ndvi": 0.43, "current_temp_c": 28, "humidity_pct": 70, "wind_speed_kmh": 10},
    "Madhya Pradesh": {"ndvi": 0.28, "current_temp_c": 33, "humidity_pct": 35, "wind_speed_kmh": 15},
    "Chhattisgarh": {"ndvi": 0.32, "current_temp_c": 33, "humidity_pct": 40, "wind_speed_kmh": 13},
    "Odisha": {"ndvi": 0.30, "current_temp_c": 34, "humidity_pct": 45, "wind_speed_kmh": 18},
    "Jharkhand": {"ndvi": 0.29, "current_temp_c": 32, "humidity_pct": 42, "wind_speed_kmh": 14},
    "Kerala": {"ndvi": 0.45, "current_temp_c": 30, "humidity_pct": 75, "wind_speed_kmh": 12},
    "Karnataka": {"ndvi": 0.25, "current_temp_c": 31, "humidity_pct": 50, "wind_speed_kmh": 15},
    "Goa": {"ndvi": 0.40, "current_temp_c": 30, "humidity_pct": 75, "wind_speed_kmh": 14},
    "Andaman & Nicobar Island": {"ndvi": 0.55, "current_temp_c": 28, "humidity_pct": 78, "wind_speed_kmh": 16},
    "Lakshadweep": {"ndvi": 0.30, "current_temp_c": 29, "humidity_pct": 75, "wind_speed_kmh": 18}
}

DEFAULT_FALLBACK = {"ndvi": 0.30, "current_temp_c": 28, "humidity_pct": 45, "wind_speed_kmh": 15}


def get_fallback_anchor(state_name: str):
    """Returns the coarse fallback anchor for a state, or a generic
    default if the state isn't in our fallback table either (should be
    rare given the forest-cover filter applied upstream, but defensive
    code rather than a crash)."""
    base = STATE_CLIMATE_FALLBACK.get(state_name, DEFAULT_FALLBACK)
    return {
        "ndvi": base["ndvi"],
        "ndvi_14d_trend": -0.05,
        "days_since_rain": 7,
        "current_temp_c": base["current_temp_c"],
        "historical_avg_temp_c": base["current_temp_c"] - 2,
        "humidity_pct": base["humidity_pct"],
        "wind_speed_kmh": base["wind_speed_kmh"],
        "human_activity_idx": 40,
        "historical_fire_freq": 1,
        "data_quality_tier": "state_fallback"
    }
