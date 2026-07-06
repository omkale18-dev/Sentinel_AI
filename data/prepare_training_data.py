"""
Build Upstream→Downstream Training Pairs.

Joins GloFAS discharge + ERA5 weather into correctly time-lagged training
pairs for the flood prediction model:
    upstream_discharge(t) + weather(t-7..t) → downstream_discharge(t + lag)

Usage:
    python build_training_pairs.py
    python build_training_pairs.py --river Brahmaputra  # One river only
"""

import sys
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.river_systems import (
    RIVER_SYSTEMS, get_upstream_downstream_pairs, GaugeStation,
)
from config.settings import RAW_DATA_DIR, TRAINING_DIR

logger = logging.getLogger(__name__)

GLOFAS_DIR = RAW_DATA_DIR / "glofas" / "processed"
ERA5_DIR = RAW_DATA_DIR / "era5"

                                   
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


def load_discharge_csv(station_name: str) -> pd.DataFrame:
    """Load GloFAS discharge CSV for a station."""
    csv_file = GLOFAS_DIR / f"{station_name.lower()}_discharge.csv"
    if not csv_file.exists():
        logger.warning(f"Discharge file not found: {csv_file}")
        return pd.DataFrame()

    df = pd.read_csv(csv_file, parse_dates=["date"])
    df = df.sort_values("date").drop_duplicates(subset="date")
    df = df.set_index("date")
    return df


def load_era5_csv(location_name: str) -> pd.DataFrame:
    """Load ERA5 weather CSV for a station or catchment."""
    csv_file = ERA5_DIR / f"{location_name.lower().replace(' ', '_')}_era5.csv"
    if not csv_file.exists():
        logger.warning(f"ERA5 file not found: {csv_file}")
        return pd.DataFrame()

    df = pd.read_csv(csv_file, parse_dates=["date"])
    df = df.sort_values("date").drop_duplicates(subset="date")
    df = df.set_index("date")
    return df


def build_features(
    upstream_discharge: pd.Series,
    downstream_discharge: pd.Series,
    weather_df: pd.DataFrame,
    lag_days: int,
    danger_discharge: float,
) -> pd.DataFrame:
    """
    Build feature matrix from raw time series.

    Args:
        upstream_discharge: Daily discharge at upstream station
        downstream_discharge: Daily discharge at downstream station
        weather_df: ERA5 weather data (rainfall, soil moisture, temperature)
        lag_days: Travel time in days from upstream to downstream
        danger_discharge: Danger level discharge (m³/s) for flood classification

    Returns:
        DataFrame with features + target + label, aligned by date
    """
                                       
    features = pd.DataFrame(index=upstream_discharge.index)
    features["upstream_discharge"] = upstream_discharge
    features["upstream_discharge_change_1d"] = upstream_discharge.diff(1)
    features["upstream_discharge_change_3d"] = upstream_discharge.diff(3)
    features["upstream_discharge_change_7d"] = upstream_discharge.diff(7)
    features["upstream_discharge_rolling_mean_7d"] = upstream_discharge.rolling(7).mean()
    features["upstream_discharge_rolling_max_7d"] = upstream_discharge.rolling(7).max()

                                                                           
    if not weather_df.empty:
        precip = weather_df.get("precipitation_sum", pd.Series(dtype=float))
        if not precip.empty:
                                                   
            features["catchment_rainfall_1d"] = precip.reindex(features.index)
            features["catchment_rainfall_3d"] = precip.rolling(3).sum().reindex(features.index)
            features["catchment_rainfall_7d"] = precip.rolling(7).sum().reindex(features.index)
        else:
            features["catchment_rainfall_1d"] = 0
            features["catchment_rainfall_3d"] = 0
            features["catchment_rainfall_7d"] = 0

                                                     
        sm_shallow = weather_df.get("soil_moisture_shallow", pd.Series(dtype=float))
        sm_deep = weather_df.get("soil_moisture_deep", pd.Series(dtype=float))
        if not sm_shallow.empty and not sm_deep.empty:
            soil = ((sm_shallow.fillna(0) + sm_deep.fillna(0)) / 2 * 100)                         
            features["soil_moisture"] = soil.reindex(features.index)
        else:
            features["soil_moisture"] = 50.0           

                     
        temp = weather_df.get("temperature_mean", pd.Series(dtype=float))
        if not temp.empty:
            features["temperature"] = temp.reindex(features.index)
        else:
            features["temperature"] = 25.0
    else:
        features["catchment_rainfall_1d"] = 0
        features["catchment_rainfall_3d"] = 0
        features["catchment_rainfall_7d"] = 0
        features["soil_moisture"] = 50.0
        features["temperature"] = 25.0

                                  
    day_of_year = features.index.dayofyear
    features["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365)
    features["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365)

                                                                                         
    features["downstream_discharge_current"] = downstream_discharge.reindex(features.index)

    # Target: downstream discharge at t + lag
    target = downstream_discharge.shift(-lag_days)
    features["target_downstream_discharge"] = target.reindex(features.index)

                        
    features["flood_label"] = (features["target_downstream_discharge"] > danger_discharge).astype(int)

    # Drop rows with NaN (from rolling windows and lag alignment)
    features = features.dropna()

    return features


def build_pairs_for_river(river_name: str) -> pd.DataFrame:
    """Build training pairs for all upstream→downstream pairs of a river."""
    river = RIVER_SYSTEMS[river_name]
    pairs = get_upstream_downstream_pairs(river_name)

    all_pairs = []

                                 
    catchment_weather = load_era5_csv(f"{river_name}_catchment")

    for upstream, downstream in pairs:
        logger.info(f"  Pair: {upstream.name} → {downstream.name} (lag: {upstream.travel_hours_to_downstream}h)")

                             
        us_discharge_df = load_discharge_csv(upstream.name)
        ds_discharge_df = load_discharge_csv(downstream.name)

        if us_discharge_df.empty or ds_discharge_df.empty:
            logger.warning(f"    Missing discharge data, skipping pair")
            continue

        us_discharge = us_discharge_df["discharge_m3s"].astype(float)
        ds_discharge = ds_discharge_df["discharge_m3s"].astype(float)

                                                                    
        if catchment_weather.empty:
            weather = load_era5_csv(upstream.name)
        else:
            weather = catchment_weather

                                                
        lag_days = max(1, int(np.ceil(upstream.travel_hours_to_downstream / 24)))

        # Danger discharge for flood classification
        danger = downstream.danger_discharge_m3s or downstream.danger_level_m * 100                  

                        
        pair_df = build_features(us_discharge, ds_discharge, weather, lag_days, danger)

        if pair_df.empty:
            logger.warning(f"    No valid training pairs after alignment")
            continue

                              
        pair_df["river_name"] = river_name
        pair_df["upstream_station"] = upstream.name
        pair_df["downstream_station"] = downstream.name
        pair_df["travel_hours"] = upstream.travel_hours_to_downstream
        pair_df["danger_discharge_m3s"] = danger
        pair_df["date"] = pair_df.index

        all_pairs.append(pair_df)
        logger.info(f"    ✓ {len(pair_df)} training pairs")

    if not all_pairs:
        return pd.DataFrame()

    combined = pd.concat(all_pairs, ignore_index=True)
    return combined


def identify_flood_events(df: pd.DataFrame) -> list:
    """Identify distinct flood events from training data."""
    flood_rows = df[df["flood_label"] == 1].copy()
    if flood_rows.empty:
        return []

    events = []
    
                                                                                           
    for station_name, station_rows in flood_rows.groupby("downstream_station"):
        station_rows = station_rows.sort_values("date")
        
        current_event = None
        unique_dates = set()
        
        for _, row in station_rows.iterrows():
            date = pd.Timestamp(row["date"])
            date_str = str(date.date())
            
            if current_event is None:
                current_event = {
                    "start_date": date_str,
                    "end_date": date_str,
                    "river": row["river_name"],
                    "downstream_station": station_name,
                    "peak_discharge": row["target_downstream_discharge"],
                    "danger_discharge": row["danger_discharge_m3s"],
                    "days": 1,
                }
                unique_dates = {date_str}
            elif (
                (date - pd.Timestamp(current_event["end_date"])).days <= 3
                and row["river_name"] == current_event["river"]
            ):
                current_event["end_date"] = date_str
                current_event["peak_discharge"] = max(
                    current_event["peak_discharge"], row["target_downstream_discharge"]
                )
                unique_dates.add(date_str)
                current_event["days"] = len(unique_dates)
            else:
                events.append(current_event)
                current_event = {
                    "start_date": date_str,
                    "end_date": date_str,
                    "river": row["river_name"],
                    "downstream_station": station_name,
                    "peak_discharge": row["target_downstream_discharge"],
                    "danger_discharge": row["danger_discharge_m3s"],
                    "days": 1,
                }
                unique_dates = {date_str}
                
        if current_event:
            events.append(current_event)

                                                                  
    events.sort(key=lambda e: e["start_date"])
    return events


def main():
    parser = argparse.ArgumentParser(description="Build upstream→downstream training pairs")
    parser.add_argument("--river", type=str, help="Build pairs for one river only")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

                           
    if not GLOFAS_DIR.exists() or not list(GLOFAS_DIR.glob("*.csv")):
        logger.error(
            "GloFAS discharge data not found. Run 'python data/download_glofas.py' first."
        )
        sys.exit(1)

    if not ERA5_DIR.exists() or not list(ERA5_DIR.glob("*.csv")):
        logger.error(
            "ERA5 weather data not found. Run 'python data/download_era5_rainfall.py' first."
        )
        sys.exit(1)

    rivers = [args.river] if args.river else list(RIVER_SYSTEMS.keys())

    logger.info(f"Building training pairs for {len(rivers)} rivers")

    all_data = []
    for river_name in rivers:
        logger.info(f"\n{'=' * 50}")
        logger.info(f"River: {river_name}")
        logger.info(f"{'=' * 50}")

        river_df = build_pairs_for_river(river_name)
        if not river_df.empty:
            all_data.append(river_df)

    if not all_data:
        logger.error("No training pairs created. Check raw data files.")
        sys.exit(1)

    combined = pd.concat(all_data, ignore_index=True)

                               
    dates_dt = pd.to_datetime(combined["date"])
    min_year = dates_dt.dt.year.min()
    max_year = dates_dt.dt.year.max()
    
    if min_year >= 2018:
        split_year = max_year
    else:
        split_year = 2020
        
    combined["split"] = "train"
    combined.loc[dates_dt.dt.year >= split_year, "split"] = "test"
    
    logger.info(f"Split boundary determined: {min_year}-{split_year-1} (Train) vs {split_year}-{max_year} (Test)")

                         
    output_file = TRAINING_DIR / "training_pairs.parquet"
    combined.to_parquet(output_file, index=False, engine="pyarrow")
    logger.info(f"\n✓ Saved {len(combined)} training pairs to {output_file}")

                                    
    flood_events = identify_flood_events(combined)
    events_file = TRAINING_DIR / "flood_events.json"
    with open(events_file, "w") as f:
        json.dump({"events": flood_events, "total": len(flood_events)}, f, indent=2)
    logger.info(f"✓ Identified {len(flood_events)} flood events → {events_file}")

                         
    train_data = combined[combined["split"] == "train"]
    test_data = combined[combined["split"] == "test"]

    logger.info(f"\n{'=' * 60}")
    logger.info("DATA QUALITY REPORT")
    logger.info(f"{'=' * 60}")
    logger.info(f"  Total pairs:        {len(combined):,}")
    logger.info(f"  Training set:       {len(train_data):,} ({min_year}-{split_year-1})")
    logger.info(f"  Test set:           {len(test_data):,} ({split_year}-{max_year})")
    logger.info(f"  Flood events:       {len(flood_events)}")
    logger.info(f"  Flood ratio:        {combined['flood_label'].mean():.4f} ({combined['flood_label'].mean()*100:.2f}%)")

                         
    logger.info(f"\n  Per-river breakdown:")
    for river_name in combined["river_name"].unique():
        river_data = combined[combined["river_name"] == river_name]
        flood_pct = river_data["flood_label"].mean() * 100
        logger.info(f"    {river_name}: {len(river_data):,} pairs, {flood_pct:.2f}% flood")

                           
    logger.info(f"\n  Feature distributions (train):")
    for col in FEATURE_COLUMNS:
        if col in train_data.columns:
            vals = train_data[col].dropna()
            logger.info(
                f"    {col}: mean={vals.mean():.1f}, std={vals.std():.1f}, "
                f"min={vals.min():.1f}, max={vals.max():.1f}"
            )

    missing_pct = combined[FEATURE_COLUMNS].isna().mean() * 100
    if missing_pct.any():
        logger.info(f"\n  Missing data %:")
        for col, pct in missing_pct.items():
            if pct > 0:
                logger.info(f"    {col}: {pct:.2f}%")


if __name__ == "__main__":
    main()