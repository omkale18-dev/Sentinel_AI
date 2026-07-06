"""
Village Loader — Downloads and Caches Village Data from GeoNames.

Builds a per-district JSON cache of populated places for the consequence
engine to identify which villages are at risk during floods.

Usage:
    python village_loader.py --build-cache    # Download and build full cache
    python village_loader.py --status         # Show cache status
    python village_loader.py --district Kamrup  # Build for one district
"""

import sys
import os
import io
import json
import zipfile
import logging
import argparse
import math
from pathlib import Path
from typing import List, Dict

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    GEONAMES_COUNTRY_URL, GEONAMES_FILE,
    VILLAGE_CACHE_DIR, DATA_DIR,
    HTTP_TIMEOUT_SECONDS,
)

logger = logging.getLogger(__name__)

                                                
# See: https://download.geonames.org/export/dump/readme.txt
COL_GEONAMEID = 0
COL_NAME = 1
COL_ASCIINAME = 2
COL_LAT = 4
COL_LON = 5
COL_FEATURE_CLASS = 6
COL_FEATURE_CODE = 7
COL_COUNTRY = 8
COL_ADMIN1 = 10              
COL_POPULATION = 14
COL_ELEVATION = 15

                                                                   
STATE_CODES = {
    "03": "Assam",                                 
    "34": "Bihar",                                 
}

# Maximum distance from district centroid to include villages (km)
MAX_VILLAGE_RADIUS_KM = 50


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance between two points in kilometers."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def download_geonames() -> Path:
    """Download India GeoNames data if not already present."""
    if GEONAMES_FILE.exists():
        logger.info(f"GeoNames file already exists: {GEONAMES_FILE}")
        return GEONAMES_FILE

    zip_file = DATA_DIR / "IN.zip"

    logger.info(f"Downloading GeoNames India data from {GEONAMES_COUNTRY_URL}...")
    try:
        resp = requests.get(GEONAMES_COUNTRY_URL, timeout=120, stream=True)
        resp.raise_for_status()

        with open(zip_file, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)

        logger.info(f"Downloaded {zip_file.stat().st_size / 1024 / 1024:.1f} MB")

                                 
        with zipfile.ZipFile(zip_file, "r") as z:
            z.extract("IN.txt", DATA_DIR)

        logger.info(f"Extracted to {GEONAMES_FILE}")

                      
        zip_file.unlink()

        return GEONAMES_FILE

    except Exception as e:
        logger.error(f"Failed to download GeoNames data: {e}")
        logger.error("Check your internet connection and try again.")
        raise


def load_all_populated_places(geonames_file: Path) -> List[dict]:
    """Load all populated places from GeoNames IN.txt."""
    places = []
    logger.info(f"Loading populated places from {geonames_file.name}...")

    with open(geonames_file, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            parts = line.strip().split("\t")
            if len(parts) < 15:
                continue

                                                                    
            if parts[COL_FEATURE_CLASS] != "P":
                continue

            try:
                lat = float(parts[COL_LAT])
                lon = float(parts[COL_LON])
                population = int(parts[COL_POPULATION]) if parts[COL_POPULATION] else 0
                elevation_str = parts[COL_ELEVATION] if len(parts) > COL_ELEVATION else ""
                elevation = int(elevation_str) if elevation_str.strip().lstrip('-').isdigit() else 0

                places.append({
                    "geonameid": parts[COL_GEONAMEID],
                    "name": parts[COL_NAME],
                    "ascii_name": parts[COL_ASCIINAME],
                    "lat": lat,
                    "lon": lon,
                    "feature_code": parts[COL_FEATURE_CODE],
                    "admin1": parts[COL_ADMIN1],
                    "population": population,
                    "elevation": elevation,
                })
            except (ValueError, IndexError):
                continue

    logger.info(f"Loaded {len(places):,} populated places")
    return places


def get_district_centroids() -> Dict[str, dict]:
    """
    Get district centroids from the geospatial config.

    Tries to load from Census 2011 shapefile first, falls back to
    river system station coordinates.
    """
    districts = {}

                                
    try:
        import geopandas as gpd
        from config.settings import BOUNDARY_DIR

        shp_files = list(BOUNDARY_DIR.glob("*.shp"))
        if shp_files:
            gdf = gpd.read_file(shp_files[0])

                                        
            state_col = None
            for col in gdf.columns:
                if "state" in col.lower() or "st_nm" in col.lower():
                    state_col = col
                    break

            district_col = None
            for col in gdf.columns:
                if "district" in col.lower() or "dt_nm" in col.lower() or "name" in col.lower():
                    district_col = col
                    break

            if state_col and district_col:
                for _, row in gdf.iterrows():
                    state = str(row[state_col]).strip()
                    if state in ("Assam", "Bihar"):
                        name = str(row[district_col]).strip()
                        centroid = row.geometry.centroid
                        districts[name] = {
                            "name": name,
                            "state": state,
                            "lat": centroid.y,
                            "lon": centroid.x,
                        }

            if districts:
                logger.info(f"Loaded {len(districts)} districts from shapefile")
                return districts

    except Exception as e:
        logger.debug(f"Shapefile loading failed: {e}")

                                                   
    try:
        from geospatial.flood_districts import RIVER_SYSTEMS as OLD_RIVERS
    except ImportError:
        pass

                                                                        
    from config.river_systems import RIVER_SYSTEMS, STATE_RIVERS

                                                             
    assam_districts = [
        ("Baksa", 26.70, 91.25), ("Barpeta", 26.32, 91.00),
        ("Bongaigaon", 26.48, 90.56), ("Cachar", 24.82, 92.82),
        ("Chirang", 26.51, 90.22), ("Darrang", 26.51, 92.17),
        ("Dhemaji", 27.48, 94.58), ("Dhubri", 26.02, 89.97),
        ("Dibrugarh", 27.47, 94.91), ("Dima Hasao", 25.50, 93.02),
        ("Goalpara", 26.17, 90.63), ("Golaghat", 26.52, 93.97),
        ("Hailakandi", 24.68, 92.57), ("Jorhat", 26.75, 94.22),
        ("Kamrup", 26.22, 91.67), ("Kamrup Metropolitan", 26.14, 91.74),
        ("Karbi Anglong", 26.00, 93.50), ("Karimganj", 24.87, 92.35),
        ("Kokrajhar", 26.40, 90.27), ("Lakhimpur", 27.24, 94.10),
        ("Morigaon", 26.25, 92.34), ("Nagaon", 26.35, 92.68),
        ("Nalbari", 26.44, 91.44), ("Sivasagar", 26.98, 94.64),
        ("Sonitpur", 26.77, 92.98), ("Tinsukia", 27.50, 95.36),
        ("Udalguri", 26.75, 92.10),
    ]

    bihar_districts = [
        ("Araria", 26.15, 87.46), ("Arwal", 25.25, 84.69),
        ("Aurangabad", 24.75, 84.37), ("Banka", 24.89, 86.92),
        ("Begusarai", 25.42, 86.13), ("Bhagalpur", 25.24, 86.97),
        ("Bhojpur", 25.56, 84.52), ("Buxar", 25.56, 83.98),
        ("Darbhanga", 26.17, 85.90), ("East Champaran", 26.65, 84.91),
        ("Gaya", 24.80, 85.01), ("Gopalganj", 26.47, 84.44),
        ("Jamui", 24.93, 86.22), ("Jehanabad", 25.21, 84.99),
        ("Kaimur", 25.05, 83.58), ("Katihar", 25.54, 87.58),
        ("Khagaria", 25.50, 86.47), ("Kishanganj", 26.10, 87.95),
        ("Lakhisarai", 25.16, 86.09), ("Madhepura", 25.92, 86.79),
        ("Madhubani", 26.35, 86.07), ("Munger", 25.38, 86.47),
        ("Muzaffarpur", 26.12, 85.39), ("Nalanda", 25.13, 85.44),
        ("Nawada", 24.89, 85.54), ("Patna", 25.61, 85.14),
        ("Purnia", 25.78, 87.47), ("Rohtas", 24.97, 83.82),
        ("Saharsa", 25.88, 86.60), ("Samastipur", 25.86, 85.78),
        ("Saran", 25.87, 84.78), ("Sheikhpura", 25.14, 85.84),
        ("Sheohar", 26.52, 85.30), ("Sitamarhi", 26.59, 85.49),
        ("Siwan", 26.22, 84.36), ("Supaul", 26.12, 86.60),
        ("Vaishali", 25.69, 85.22), ("West Champaran", 26.73, 84.43),
    ]

    for name, lat, lon in assam_districts:
        districts[name] = {"name": name, "state": "Assam", "lat": lat, "lon": lon}
    for name, lat, lon in bihar_districts:
        districts[name] = {"name": name, "state": "Bihar", "lat": lat, "lon": lon}

    logger.info(f"Using {len(districts)} hardcoded district centroids")
    return districts


def build_cache_for_district(
    district: dict, all_places: List[dict]
) -> List[dict]:
    """Filter villages within radius of a district centroid."""
    lat, lon = district["lat"], district["lon"]
    nearby = []

    for place in all_places:
        dist = haversine_km(lat, lon, place["lat"], place["lon"])
        if dist <= MAX_VILLAGE_RADIUS_KM:
            nearby.append({
                "name": place["name"],
                "lat": place["lat"],
                "lon": place["lon"],
                "population": place["population"],
                "elevation": place["elevation"],
                "feature_code": place["feature_code"],
                "distance_from_center_km": round(dist, 2),
            })

                                        
    nearby.sort(key=lambda v: v.get("population", 0), reverse=True)
    return nearby


def main():
    parser = argparse.ArgumentParser(description="Build village cache from GeoNames")
    parser.add_argument("--build-cache", action="store_true", help="Download data and build cache")
    parser.add_argument("--status", action="store_true", help="Show cache status")
    parser.add_argument("--district", type=str, help="Build cache for one district only")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.status:
        districts = get_district_centroids()
        logger.info(f"Districts configured: {len(districts)}")
        cached = list(VILLAGE_CACHE_DIR.glob("*.json"))
        logger.info(f"Cached districts: {len(cached)}")
        for f in sorted(cached):
            with open(f, encoding="utf-8") as fp:
                data = json.load(fp)
            logger.info(f"  {f.stem}: {len(data)} villages")
        uncached = [
            d for d in districts
            if not (VILLAGE_CACHE_DIR / f"{d.lower().replace(' ', '_')}.json").exists()
        ]
        if uncached:
            logger.info(f"  Uncached: {len(uncached)} districts")
        return

    if args.build_cache or args.district:
                                
        geonames_file = download_geonames()

                                   
        all_places = load_all_populated_places(geonames_file)

                                
        districts = get_district_centroids()

        if args.district:
            if args.district not in districts:
                logger.error(f"District '{args.district}' not found")
                sys.exit(1)
            target_districts = {args.district: districts[args.district]}
        else:
            target_districts = districts

                                       
        total_villages = 0
        for name, district in target_districts.items():
            villages = build_cache_for_district(district, all_places)
            total_villages += len(villages)

            cache_file = VILLAGE_CACHE_DIR / f"{name.lower().replace(' ', '_')}.json"
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(villages, f, indent=2, ensure_ascii=False)

            logger.info(f"  {name}: {len(villages)} villages → {cache_file.name}")

        logger.info(f"\n✓ Cached {total_villages:,} villages across {len(target_districts)} districts")
        return

    parser.print_help()


if __name__ == "__main__":
    main()