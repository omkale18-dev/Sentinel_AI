"""
grid_sensor_assignment.py
----------------------------
Assigns realistic sensor values (NDVI, temperature, wind, fire-weather
indices) to every H3 grid cell in a district.

APPROACH: Rather than pure random noise per cell, each district has a known
"anchor" reading (the same hand-tuned values used in generate_regions.py,
representing the district's currently observed average conditions). Each
grid cell's values are the anchor value plus small smooth spatial variation
(correlated with the cell's terrain from dem_processor.py) — e.g. higher
elevation cells run slightly cooler and damper, steeper south-facing cells
run slightly drier. This produces a spatially coherent risk map instead of
visual noise, which is what real NDVI/weather rasters look like.
"""
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dem_processor import generate_terrain_for_cells, get_cell_centroid

# District anchor conditions — same values used in generate_regions.py,
# representing currently-observed average sensor readings for that district.
DISTRICT_ANCHORS = {
    "Chamoli": {
        "ndvi": 0.18, "ndvi_14d_trend": -0.22, "days_since_rain": 16,
        "current_temp_c": 34.5, "historical_avg_temp_c": 23.0,
        "humidity_pct": 19.0, "wind_speed_kmh": 42.0,
        "human_activity_idx": 35.0, "historical_fire_freq": 4
    },
    "Nainital": {
        "ndvi": 0.31, "ndvi_14d_trend": -0.08, "days_since_rain": 6,
        "current_temp_c": 28.0, "historical_avg_temp_c": 24.5,
        "humidity_pct": 41.0, "wind_speed_kmh": 18.0,
        "human_activity_idx": 58.0, "historical_fire_freq": 2
    },
    "Shimla Rural": {
        "ndvi": 0.40, "ndvi_14d_trend": -0.04, "days_since_rain": 4,
        "current_temp_c": 26.0, "historical_avg_temp_c": 23.5,
        "humidity_pct": 48.0, "wind_speed_kmh": 14.0,
        "human_activity_idx": 44.0, "historical_fire_freq": 1
    },
    "Kullu": {
        "ndvi": 0.22, "ndvi_14d_trend": -0.17, "days_since_rain": 13,
        "current_temp_c": 33.0, "historical_avg_temp_c": 24.0,
        "humidity_pct": 23.0, "wind_speed_kmh": 38.0,
        "human_activity_idx": 30.0, "historical_fire_freq": 3
    },
    "Similipal": {
        "ndvi": 0.16, "ndvi_14d_trend": -0.25, "days_since_rain": 21,
        "current_temp_c": 39.0, "historical_avg_temp_c": 31.0,
        "humidity_pct": 21.0, "wind_speed_kmh": 33.0,
        "human_activity_idx": 41.0, "historical_fire_freq": 5
    },
    "Nayagarh": {
        "ndvi": 0.45, "ndvi_14d_trend": -0.03, "days_since_rain": 3,
        "current_temp_c": 30.0, "historical_avg_temp_c": 29.5,
        "humidity_pct": 55.0, "wind_speed_kmh": 12.0,
        "human_activity_idx": 50.0, "historical_fire_freq": 1
    }
}


def _compute_fire_weather_indices(current_temp_c, humidity_pct, days_since_rain, wind_speed_kmh):
    """Same FWI-style formulas used in generate_wildfire_data.py, kept
    consistent so grid predictions and training data share the same logic."""
    ffmc = np.clip(85 + (current_temp_c - 26) * 0.6 - (humidity_pct - 38) * 0.25, 20, 99)
    dmc = np.clip(95 + (days_since_rain - 7) * 8, 0, 290)
    dc = np.clip(350 + days_since_rain * 6, 0, 850)
    isi = np.clip(wind_speed_kmh * 0.35 + (ffmc - 70) * 0.4, 0, 56)
    return round(float(ffmc), 1), round(float(dmc), 1), round(float(dc), 1), round(float(isi), 1)


def assign_sensors_to_grid(h3_cells: list, district_name: str):
    """Returns {h3_index: {full 17-feature dict}} ready for model inference."""
    anchor = DISTRICT_ANCHORS[district_name]
    terrain = generate_terrain_for_cells(h3_cells, district_name)

    rng = np.random.default_rng(abs(hash(district_name + "_sensors")) % (2**32))
    results = {}

    for cell in h3_cells:
        t = terrain[cell]
        elev_factor = (t["elevation_m"] - 1000) / 2000

        local_temp_c = anchor["current_temp_c"] - elev_factor * 4 + rng.normal(0, 0.8)
        local_humidity = anchor["humidity_pct"] + elev_factor * 6 + rng.normal(0, 2)
        local_humidity = float(np.clip(local_humidity, 5, 95))

        ndvi_adjustment = -0.05 if t["south_facing_slope"] == 1 else 0.02
        local_ndvi = float(np.clip(anchor["ndvi"] + ndvi_adjustment + rng.normal(0, 0.03), -0.1, 0.85))

        local_wind = float(max(anchor["wind_speed_kmh"] + rng.normal(0, 3), 0))
        wind_gust = local_wind * float(rng.uniform(1.1, 1.5))

        temp_anomaly = local_temp_c - anchor["historical_avg_temp_c"]

        ffmc, dmc, dc, isi = _compute_fire_weather_indices(
            local_temp_c, local_humidity, anchor["days_since_rain"], local_wind
        )

        results[cell] = {
            "ndvi": round(local_ndvi, 3),
            "ndvi_14d_trend": anchor["ndvi_14d_trend"],
            "days_since_rain": anchor["days_since_rain"],
            "current_temp_c": round(float(local_temp_c), 1),
            "temp_anomaly_c": round(float(temp_anomaly), 1),
            "humidity_pct": round(local_humidity, 1),
            "wind_speed_kmh": round(local_wind, 1),
            "wind_gust_kmh": round(float(wind_gust), 1),
            "slope_deg": t["slope_deg"],
            "south_facing_slope": t["south_facing_slope"],
            "elevation_m": t["elevation_m"],
            "ffmc": ffmc, "dmc": dmc, "dc": dc, "isi": isi,
            "human_activity_idx": anchor["human_activity_idx"],
            "historical_fire_freq": anchor["historical_fire_freq"]
        }
    return results


def assign_sensors_to_grid_national(h3_cells: list, district_name: str, state_name: str):
    """National-scale variant: uses the hand-tuned DISTRICT_ANCHORS if this
    district is one of our 6 original pilot districts (best data quality);
    otherwise falls back to the coarse state-level climate estimate from
    state_climate_fallback.py (lower data quality, explicitly flagged).

    This is the function the national grid endpoints should call instead
    of assign_sensors_to_grid() directly, since that one would KeyError on
    any of the 269 non-pilot districts."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from state_climate_fallback import get_fallback_anchor

    if district_name in DISTRICT_ANCHORS:
        anchor = DISTRICT_ANCHORS[district_name]
        quality_tier = "pilot_district_tuned"
    else:
        anchor = get_fallback_anchor(state_name)
        quality_tier = anchor.pop("data_quality_tier", "state_fallback")

    terrain = generate_terrain_for_cells(h3_cells, district_name)
    rng = np.random.default_rng(abs(hash(district_name + "_sensors")) % (2**32))
    results = {}

    for cell in h3_cells:
        t = terrain[cell]
        elev_factor = (t["elevation_m"] - 1000) / 2000

        local_temp_c = anchor["current_temp_c"] - elev_factor * 4 + rng.normal(0, 0.8)
        local_humidity = anchor["humidity_pct"] + elev_factor * 6 + rng.normal(0, 2)
        local_humidity = float(np.clip(local_humidity, 5, 95))

        ndvi_adjustment = -0.05 if t["south_facing_slope"] == 1 else 0.02
        local_ndvi = float(np.clip(anchor["ndvi"] + ndvi_adjustment + rng.normal(0, 0.03), -0.1, 0.85))

        local_wind = float(max(anchor["wind_speed_kmh"] + rng.normal(0, 3), 0))
        wind_gust = local_wind * float(rng.uniform(1.1, 1.5))
        temp_anomaly = local_temp_c - anchor["historical_avg_temp_c"]

        ffmc, dmc, dc, isi = _compute_fire_weather_indices(
            local_temp_c, local_humidity, anchor["days_since_rain"], local_wind
        )

        results[cell] = {
            "ndvi": round(local_ndvi, 3),
            "ndvi_14d_trend": anchor["ndvi_14d_trend"],
            "days_since_rain": anchor["days_since_rain"],
            "current_temp_c": round(float(local_temp_c), 1),
            "temp_anomaly_c": round(float(temp_anomaly), 1),
            "humidity_pct": round(local_humidity, 1),
            "wind_speed_kmh": round(local_wind, 1),
            "wind_gust_kmh": round(float(wind_gust), 1),
            "slope_deg": t["slope_deg"],
            "south_facing_slope": t["south_facing_slope"],
            "elevation_m": t["elevation_m"],
            "ffmc": ffmc, "dmc": dmc, "dc": dc, "isi": isi,
            "human_activity_idx": anchor["human_activity_idx"],
            "historical_fire_freq": anchor["historical_fire_freq"],
            "_data_quality_tier": quality_tier
        }
    return results
