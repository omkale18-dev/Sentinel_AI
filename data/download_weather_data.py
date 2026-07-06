"""
Download ERA5 Historical Weather Data from Open-Meteo Archive API.

Downloads daily rainfall, soil moisture, and temperature (2000-2023) for all
gauge stations and catchment area centroids. Free, no API key required.

Usage:
    python download_era5_rainfall.py                # Download all
    python download_era5_rainfall.py --station Pasighat  # One station
"""

import sys
import argparse
import logging
import csv
import time
from pathlib import Path
from datetime import datetime

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.river_systems import RIVER_SYSTEMS, get_all_stations, GaugeStation
from config.settings import (
    RAW_DATA_DIR, OPEN_METEO_ARCHIVE_URL,
    GLOFAS_START_YEAR, GLOFAS_END_YEAR,
    HTTP_TIMEOUT_SECONDS, HTTP_MAX_RETRIES, HTTP_RETRY_BACKOFF,
)

logger = logging.getLogger(__name__)

ERA5_DIR = RAW_DATA_DIR / "era5"
ERA5_DIR.mkdir(parents=True, exist_ok=True)

                                               
DAILY_VARIABLES = [
    "precipitation_sum",
    "rain_sum",
    "temperature_2m_mean",
    "temperature_2m_max",
    "et0_fao_evapotranspiration",
]

# Soil moisture is hourly-only in Open-Meteo; we'll use daily aggregation
HOURLY_VARIABLES = [
    "soil_moisture_0_to_7cm",
    "soil_moisture_7_to_28cm",
]


def fetch_year_data(
    lat: float, lon: float, year: int, location_name: str
) -> dict:
    """
    Fetch one year of ERA5 data from Open-Meteo archive API.

    Returns dict with date-keyed daily records, or None on failure.
    """
    start_date = f"{year}-01-01"
    end_date = f"{year}-12-31"

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": "auto",
    }

    for attempt in range(HTTP_MAX_RETRIES):
        try:
            resp = requests.get(
                OPEN_METEO_ARCHIVE_URL,
                params=params,
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            resp.raise_for_status()
            data = resp.json()

            if "daily" not in data:
                logger.warning(f"  No daily data in response for {location_name} {year}")
                return None

            daily = data["daily"]
            dates = daily.get("time", [])

            records = {}
            for i, date_str in enumerate(dates):
                records[date_str] = {
                    "precipitation_sum": _safe_float(daily.get("precipitation_sum", []), i),
                    "rain_sum": _safe_float(daily.get("rain_sum", []), i),
                    "temperature_mean": _safe_float(daily.get("temperature_2m_mean", []), i),
                    "temperature_max": _safe_float(daily.get("temperature_2m_max", []), i),
                    "evapotranspiration": _safe_float(daily.get("et0_fao_evapotranspiration", []), i),
                }

            return records

        except requests.exceptions.RequestException as e:
            status_code = getattr(e.response, "status_code", None) if hasattr(e, "response") and e.response is not None else None
            if status_code == 429:
                wait = 15.0 * (attempt + 1)
                logger.warning(f"  Rate limited (429) for {location_name} {year}. Waiting {wait:.0f}s before retrying...")
                time.sleep(wait)
            elif attempt < HTTP_MAX_RETRIES - 1:
                wait = HTTP_RETRY_BACKOFF ** (attempt + 1)
                logger.warning(
                    f"  Attempt {attempt + 1} failed for {location_name} {year}: {e}. "
                    f"Retrying in {wait:.0f}s..."
                )
                time.sleep(wait)
            else:
                logger.error(f"  ✗ Failed after {HTTP_MAX_RETRIES} attempts: {e}")
                return None

    return None


def fetch_soil_moisture_year(
    lat: float, lon: float, year: int, location_name: str
) -> dict:
    """
    Fetch hourly soil moisture and compute daily means.

    Open-Meteo archive provides soil moisture only as hourly data.
    We fetch hourly and aggregate to daily means.
    """
    start_date = f"{year}-01-01"
    end_date = f"{year}-12-31"

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "auto",
    }

    for attempt in range(HTTP_MAX_RETRIES):
        try:
            resp = requests.get(
                OPEN_METEO_ARCHIVE_URL,
                params=params,
                timeout=HTTP_TIMEOUT_SECONDS * 2,  # Hourly data is larger
            )
            resp.raise_for_status()
            data = resp.json()

            if "hourly" not in data:
                logger.warning(f"  No hourly soil moisture for {location_name} {year}")
                return {}

            hourly = data["hourly"]
            times = hourly.get("time", [])
            sm_shallow = hourly.get("soil_moisture_0_to_7cm", [])
            sm_deep = hourly.get("soil_moisture_7_to_28cm", [])

            # Aggregate hourly to daily means
            daily_sm = {}
            for i, t in enumerate(times):
                date_str = t[:10]                                      
                if date_str not in daily_sm:
                    daily_sm[date_str] = {"shallow": [], "deep": []}

                val_s = sm_shallow[i] if i < len(sm_shallow) else None
                val_d = sm_deep[i] if i < len(sm_deep) else None
                if val_s is not None:
                    daily_sm[date_str]["shallow"].append(val_s)
                if val_d is not None:
                    daily_sm[date_str]["deep"].append(val_d)

            result = {}
            for date_str, vals in daily_sm.items():
                sh_list = vals["shallow"]
                dp_list = vals["deep"]
                result[date_str] = {
                    "soil_moisture_shallow": sum(sh_list) / len(sh_list) if sh_list else None,
                    "soil_moisture_deep": sum(dp_list) / len(dp_list) if dp_list else None,
                }

            return result

        except requests.exceptions.RequestException as e:
            status_code = getattr(e.response, "status_code", None) if hasattr(e, "response") and e.response is not None else None
            if status_code == 429:
                wait = 15.0 * (attempt + 1)
                logger.warning(f"  Rate limited (429) for {location_name} {year}. Waiting {wait:.0f}s before retrying...")
                time.sleep(wait)
            elif attempt < HTTP_MAX_RETRIES - 1:
                wait = HTTP_RETRY_BACKOFF ** (attempt + 1) * 2
                logger.warning(f"  Soil moisture attempt {attempt + 1} failed: {e}. Retrying in {wait:.0f}s...")
                time.sleep(wait)
            else:
                logger.error(f"  ✗ Soil moisture failed after {HTTP_MAX_RETRIES} attempts: {e}")
                return {}

    return {}


def _safe_float(arr: list, idx: int) -> float:
    """Safely extract float from list, returning None for missing values."""
    if idx < len(arr) and arr[idx] is not None:
        return float(arr[idx])
    return None


def _float_or_empty(val):
    if val is None or val == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def process_location(
    name: str, lat: float, lon: float, start_year: int, end_year: int,
    river_name: str = "", location_type: str = "station"
) -> Path:
    """
    Download and save ERA5 data for a single location across all years.
    If partial cache exists, loads it and only downloads missing years.
    """
    csv_file = ERA5_DIR / f"{name.lower().replace(' ', '_')}_era5.csv"
    all_records = {}

    if csv_file.exists() and csv_file.stat().st_size > 0:
                                                                                
                                                                  
        try:
            with open(csv_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    d = row.get("date")
                    if d:
                        all_records[d] = {
                            "precipitation_sum": _float_or_empty(row.get("precipitation_sum")),
                            "rain_sum": _float_or_empty(row.get("rain_sum")),
                            "soil_moisture_shallow": _float_or_empty(row.get("soil_moisture_shallow")),
                            "soil_moisture_deep": _float_or_empty(row.get("soil_moisture_deep")),
                            "temperature_mean": _float_or_empty(row.get("temperature_mean")),
                            "temperature_max": _float_or_empty(row.get("temperature_max")),
                            "evapotranspiration": _float_or_empty(row.get("evapotranspiration")),
                        }
            
            if all_records:
                dates = sorted(all_records.keys())
                cached_min_year = int(dates[0][:4])
                cached_max_year = int(dates[-1][:4])
                if cached_min_year <= start_year and cached_max_year >= end_year:
                    logger.info(
                        f"  Already exists: {csv_file.name} "
                        f"(covers {cached_min_year}-{cached_max_year}, "
                        f"requested {start_year}-{end_year})"
                    )
                    return csv_file
                else:
                    logger.info(
                        f"  Partial cache: {csv_file.name} covers "
                        f"{cached_min_year}-{cached_max_year}, "
                        f"need {start_year}-{end_year}. Will download missing years..."
                    )
        except Exception as e:
            logger.warning(f"  Could not read cached file dates: {e}. Re-downloading...")
            all_records = {}

    logger.info(f"\n--- {name} ({location_type}) ---")
    logger.info(f"  Coordinates: {lat}°N, {lon}°E")

    for year in range(start_year, end_year + 1):
                                                        
        year_prefix = f"{year}-"
        existing_days = sum(1 for d in all_records if d.startswith(year_prefix))
        if existing_days >= 360:
            logger.info(f"  Year {year} already fully covered in cache ({existing_days} days). Skipping download.")
            continue

        logger.info(f"  Downloading {year}...")

                             
        weather = fetch_year_data(lat, lon, year, name)
        if weather:
            for date_str, vals in weather.items():
                all_records.setdefault(date_str, {}).update(vals)

        # Fetch soil moisture (hourly → daily mean)
        soil = fetch_soil_moisture_year(lat, lon, year, name)
        if soil:
            for date_str, vals in soil.items():
                all_records.setdefault(date_str, {}).update(vals)

                                             
        time.sleep(2.5)

    if not all_records:
        logger.warning(f"  No data downloaded or cached for {name}")
        return None

               
    sorted_dates = sorted(all_records.keys())

    fieldnames = [
        "date", "precipitation_sum", "rain_sum",
        "soil_moisture_shallow", "soil_moisture_deep",
        "temperature_mean", "temperature_max", "evapotranspiration",
        "location_name", "location_type", "river_name", "lat", "lon",
    ]

    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for date_str in sorted_dates:
            rec = all_records[date_str]
            row = {
                "date": date_str,
                "precipitation_sum": rec.get("precipitation_sum") if rec.get("precipitation_sum") is not None else "",
                "rain_sum": rec.get("rain_sum") if rec.get("rain_sum") is not None else "",
                "soil_moisture_shallow": rec.get("soil_moisture_shallow") if rec.get("soil_moisture_shallow") is not None else "",
                "soil_moisture_deep": rec.get("soil_moisture_deep") if rec.get("soil_moisture_deep") is not None else "",
                "temperature_mean": rec.get("temperature_mean") if rec.get("temperature_mean") is not None else "",
                "temperature_max": rec.get("temperature_max") if rec.get("temperature_max") is not None else "",
                "evapotranspiration": rec.get("evapotranspiration") if rec.get("evapotranspiration") is not None else "",
                "location_name": name,
                "location_type": location_type,
                "river_name": river_name,
                "lat": lat,
                "lon": lon,
            }
            writer.writerow(row)

    logger.info(f"  ✓ Saved {len(sorted_dates)} days to {csv_file.name}")
    return csv_file


def main(args_list=None):
    parser = argparse.ArgumentParser(description="Download ERA5 weather data from Open-Meteo")
    parser.add_argument("--station", type=str, help="Download for a specific station only")
    parser.add_argument("--start-year", type=int, default=GLOFAS_START_YEAR)
    parser.add_argument("--end-year", type=int, default=GLOFAS_END_YEAR)
    parser.add_argument("--skip-catchments", action="store_true", help="Skip catchment centroids")
    args = parser.parse_args(args_list)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    all_stations = get_all_stations()

                                          
    if args.station:
        stations = [s for s in all_stations if s.name.lower() == args.station.lower()]
        if not stations:
            logger.error(f"Station '{args.station}' not found.")
            sys.exit(1)
    else:
        stations = all_stations

    logger.info(f"Downloading ERA5 weather for {len(stations)} stations, {args.start_year}-{args.end_year}")
    logger.info(f"Output directory: {ERA5_DIR}")
    logger.info("(Open-Meteo Archive API — free, no API key required)")

    results = []

                                     
    for station in stations:
        csv_path = process_location(
            name=station.name,
            lat=station.lat,
            lon=station.lon,
            start_year=args.start_year,
            end_year=args.end_year,
            river_name=station.river,
            location_type="upstream" if station.is_upstream else "downstream",
        )
        results.append((station.name, csv_path))

                                                                      
    if not args.skip_catchments and not args.station:
        logger.info("\n--- Downloading catchment area centroids ---")
        for river_name, river in RIVER_SYSTEMS.items():
            bbox = river.catchment_bbox
            centroid_lat = (bbox[0] + bbox[1]) / 2
            centroid_lon = (bbox[2] + bbox[3]) / 2

            csv_path = process_location(
                name=f"{river_name}_catchment",
                lat=centroid_lat,
                lon=centroid_lon,
                start_year=args.start_year,
                end_year=args.end_year,
                river_name=river_name,
                location_type="catchment_centroid",
            )
            results.append((f"{river_name}_catchment", csv_path))

             
    success = sum(1 for _, p in results if p)
    logger.info(f"\n{'=' * 50}")
    logger.info(f"ERA5 DOWNLOAD SUMMARY")
    logger.info(f"{'=' * 50}")
    logger.info(f"  Successful: {success}/{len(results)}")
    logger.info(f"  Output directory: {ERA5_DIR}")


if __name__ == "__main__":
    main()