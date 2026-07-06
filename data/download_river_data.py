"""
Download GloFAS Historical River Discharge from Copernicus CDS.

Downloads daily river discharge reanalysis data (2000-2023) for all gauge
stations defined in config/river_systems.py. Uses the Copernicus Climate
Data Store API (cdsapi).

Prerequisites:
    1. Free account at https://cds.climate.copernicus.eu
    2. API key in ~/.cdsapirc:
       url: https://cds.climate.copernicus.eu/api
       key: YOUR-API-KEY

Usage:
    python download_glofas.py                  # Download all stations
    python download_glofas.py --station Pasighat  # Download one station
    python download_glofas.py --start-year 2015   # Custom date range
"""

import sys
import os
import argparse
import logging
import time
import csv
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.river_systems import RIVER_SYSTEMS, get_all_stations, GaugeStation
from config.settings import RAW_DATA_DIR, GLOFAS_START_YEAR, GLOFAS_END_YEAR

logger = logging.getLogger(__name__)

GLOFAS_DIR = RAW_DATA_DIR / "glofas"
GLOFAS_DIR.mkdir(parents=True, exist_ok=True)

PROCESSED_DIR = RAW_DATA_DIR / "glofas" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def download_station_year(station: GaugeStation, year: int, output_dir: Path) -> Path:
    """
    Download GloFAS discharge data for one station for one year.

    Uses cdsapi to request 'cems-glofas-historical' dataset.
    Downloads a small bounding box (±0.5°) around the station coordinates.

    Returns:
        Path to the downloaded GRIB file, or None if download failed.
    """
    try:
        import cdsapi
    except ImportError:
        logger.error(
            "cdsapi not installed. Run: pip install cdsapi\n"
            "Then configure ~/.cdsapirc with your Copernicus CDS API key."
        )
        sys.exit(1)

    output_file = output_dir / f"{station.name.lower()}_{year}.nc"
    if output_file.exists() and output_file.stat().st_size > 0:
        logger.info(f"  Already downloaded: {output_file.name}")
        return output_file

                                               
    north = round(station.lat + 0.5, 2)
    south = round(station.lat - 0.5, 2)
    east = round(station.lon + 0.5, 2)
    west = round(station.lon - 0.5, 2)

    months = [f"{m:02d}" for m in range(1, 13)]
    days = [f"{d:02d}" for d in range(1, 32)]

    request_params = {
        "system_version": ["version_4_0"],
        "hydrological_model": ["lisflood"],
        "product_type": ["consolidated"],
        "variable": ["river_discharge_in_the_last_24_hours"],
        "hyear": [str(year)],
        "hmonth": months,
        "hday": days,
        "area": [north, west, south, east],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }

    logger.info(f"  Requesting {station.name} {year} from CDS...")

    client = cdsapi.Client(quiet=True)
    max_retries = 3

    for attempt in range(max_retries):
        try:
            client.retrieve(
                "cems-glofas-historical",
                request_params,
                str(output_file),
            )
            logger.info(f"  ✓ Downloaded: {output_file.name} ({output_file.stat().st_size / 1024:.0f} KB)")
            return output_file

        except Exception as e:
            if attempt < max_retries - 1:
                wait = 30 * (attempt + 1)
                logger.warning(f"  Attempt {attempt + 1} failed: {e}. Retrying in {wait}s...")
                time.sleep(wait)
            else:
                logger.error(f"  ✗ Failed after {max_retries} attempts: {e}")
                return None


def extract_discharge_from_nc(nc_file: Path, station: GaugeStation) -> list:
    """
    Extract the nearest grid point discharge values from a NetCDF file.

    Returns list of dicts: [{'date': '2020-01-01', 'discharge_m3s': 1234.5}, ...]
    """
    records = []

    try:
        import xarray as xr
        ds = xr.open_dataset(str(nc_file))

                                 
        if "latitude" in ds.dims and "longitude" in ds.dims:
            ds_point = ds.sel(
                latitude=station.lat, longitude=station.lon, method="nearest"
            )
        else:
            ds_point = ds

                                                               
        var_name = None
        for vn in ["dis24", "river_discharge", "dis"]:
            if vn in ds_point:
                var_name = vn
                break

        if var_name is None:
                                         
            var_name = list(ds_point.data_vars)[0]

        discharge = ds_point[var_name]

                                                
        time_dim = None
        for td in ["valid_time", "time", "step"]:
            if td in discharge.dims:
                time_dim = td
                break
        
        if time_dim is None and len(discharge.dims) > 0:
            time_dim = discharge.dims[0]

        if time_dim == "step":
            valid_time = ds_point.get("valid_time", discharge.coords.get("valid_time"))
            if valid_time is not None:
                for i in range(len(discharge.step)):
                    date_str = str(valid_time.values[i])[:10] if hasattr(valid_time, "values") else str(valid_time)[:10]
                    val = float(discharge.values[i])
                    records.append({"date": date_str, "discharge_m3s": val})
        elif time_dim is not None:
            time_values = ds_point[time_dim].values
            for t_idx in range(len(time_values)):
                date_val = time_values[t_idx]
                date_str = str(date_val)[:10]
                val = float(discharge.values[t_idx])
                records.append({"date": date_str, "discharge_m3s": val})

        ds.close()

    except ImportError:
        logger.error(
            "xarray or netcdf4 is not installed. Please run:\n"
            "  pip install xarray netcdf4"
        )
    except Exception as e:
        logger.error(f"NetCDF extraction failed: {e}")

    return records


def process_station(station: GaugeStation, start_year: int, end_year: int) -> Path:
    """
    Download and process all years for a single station.
    Saves a combined CSV with daily discharge.
    """
    csv_file = PROCESSED_DIR / f"{station.name.lower()}_discharge.csv"

    logger.info(f"\n{'=' * 50}")
    logger.info(f"Station: {station.name} ({station.river})")
    logger.info(f"  Coordinates: {station.lat}°N, {station.lon}°E")
    logger.info(f"  Date range: {start_year}-{end_year}")
    logger.info(f"{'=' * 50}")

    all_records = []

    for year in range(start_year, end_year + 1):
        nc_file = download_station_year(station, year, GLOFAS_DIR)
        if nc_file and nc_file.exists():
            records = extract_discharge_from_nc(nc_file, station)
            all_records.extend(records)
            logger.info(f"  Extracted {len(records)} days for {year}")

    if not all_records:
        logger.warning(f"  No data extracted for {station.name}")
        return None

                                  
    all_records.sort(key=lambda r: r["date"])
    seen_dates = set()
    unique_records = []
    for rec in all_records:
        if rec["date"] not in seen_dates:
            seen_dates.add(rec["date"])
            unique_records.append(rec)

               
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "date", "discharge_m3s", "station_name", "river_name", "lat", "lon"
        ])
        writer.writeheader()
        for rec in unique_records:
            writer.writerow({
                "date": rec["date"],
                "discharge_m3s": f"{rec['discharge_m3s']:.2f}",
                "station_name": station.name,
                "river_name": station.river,
                "lat": station.lat,
                "lon": station.lon,
            })

    logger.info(f"  ✓ Saved {len(unique_records)} days to {csv_file.name}")

                          
    if unique_records:
        first_date = unique_records[0]["date"]
        last_date = unique_records[-1]["date"]
        expected_days = (end_year - start_year + 1) * 365
        coverage = len(unique_records) / expected_days * 100
        logger.info(f"  Date range: {first_date} to {last_date}")
        logger.info(f"  Coverage: {coverage:.1f}% ({len(unique_records)}/{expected_days} days)")

    return csv_file


def main(args_list=None):
    parser = argparse.ArgumentParser(description="Download GloFAS historical discharge data")
    parser.add_argument("--station", type=str, help="Download for a specific station only")
    parser.add_argument("--start-year", type=int, default=GLOFAS_START_YEAR)
    parser.add_argument("--end-year", type=int, default=GLOFAS_END_YEAR)
    parser.add_argument("--list-stations", action="store_true", help="List all stations and exit")
    args = parser.parse_args(args_list)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    all_stations = get_all_stations()

    if args.list_stations:
        logger.info(f"Total stations: {len(all_stations)}")
        for s in all_stations:
            role = "upstream" if s.is_upstream else "downstream"
            logger.info(f"  {s.name} ({s.river}, {role}) — {s.lat}°N, {s.lon}°E")
        return

    if args.station:
        stations = [s for s in all_stations if s.name.lower() == args.station.lower()]
        if not stations:
            logger.error(f"Station '{args.station}' not found. Use --list-stations to see available.")
            sys.exit(1)
    else:
        stations = all_stations

    logger.info(f"Downloading GloFAS discharge for {len(stations)} stations, {args.start_year}-{args.end_year}")

    results = []
    for station in stations:
        csv_path = process_station(station, args.start_year, args.end_year)
        results.append((station.name, csv_path))

             
    logger.info(f"\n{'=' * 60}")
    logger.info("DOWNLOAD SUMMARY")
    logger.info(f"{'=' * 60}")
    success = [(name, path) for name, path in results if path]
    failed = [(name, path) for name, path in results if not path]
    logger.info(f"  Successful: {len(success)}/{len(results)}")
    if failed:
        logger.info(f"  Failed: {[name for name, _ in failed]}")
    logger.info(f"  Output directory: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()