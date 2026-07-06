"""
Road Fetcher — Downloads and Caches Road Network from OpenStreetMap.

Uses the Overpass API to query OSM for major roads within each district,
then caches them for the consequence engine to identify roads that need
blocking/diversion during floods.

Usage:
    python road_fetcher.py --build-cache              # All districts
    python road_fetcher.py --district Kamrup           # One district
    python road_fetcher.py --status                    # Show cache status
"""

import sys
import json
import time
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Optional

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import OVERPASS_API_URL, ROAD_CACHE_DIR, HTTP_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)

                                                          
ROAD_TYPES = ["motorway", "trunk", "primary", "secondary", "tertiary"]

                                                      
BBOX_HALF_SIZE = 0.5                                               

                                                                 
REQUEST_INTERVAL_SECONDS = 5


def build_overpass_query(lat: float, lon: float, bbox_half: float = BBOX_HALF_SIZE) -> str:
    """Build Overpass QL query for major roads within a bounding box."""
    south = lat - bbox_half
    north = lat + bbox_half
    west = lon - bbox_half
    east = lon + bbox_half

    highway_filter = "|".join(ROAD_TYPES)

    query = f"""
    [out:json][timeout:60];
    (
      way["highway"~"^({highway_filter})$"]({south},{west},{north},{east});
    );
    out body;
    >;
    out skel qt;
    """
    return query


def fetch_roads(lat: float, lon: float) -> Optional[List[dict]]:
    """
    Fetch roads from Overpass API for a bounding box around lat/lon.
    Includes rate limit retry logic.

    Returns list of road dicts, or None if request failed.
    """
    query = build_overpass_query(lat, lon)
    retries = 3
    backoff = 10.0

    for attempt in range(retries):
        try:
            resp = requests.post(
                OVERPASS_API_URL,
                data={"data": query},
                timeout=HTTP_TIMEOUT_SECONDS * 2,
                headers={"User-Agent": "FloodWarningSystem/2.0"},
            )
            if resp.status_code == 429:
                logger.warning(f"    Rate limit (429) hit. Waiting {backoff}s before retry {attempt+1}/{retries}...")
                time.sleep(backoff)
                backoff *= 1.5
                continue
                
            resp.raise_for_status()
            data = resp.json()
            break
        except requests.exceptions.RequestException as e:
            if attempt == retries - 1:
                logger.error(f"Overpass API request failed after {retries} attempts: {e}")
                return None
            logger.warning(f"    Request failed: {e}. Retrying in {backoff}s...")
            time.sleep(backoff)
            backoff *= 1.5
    else:
        return None

                                              
    nodes = {}
    ways = []

    for element in data.get("elements", []):
        if element["type"] == "node":
            nodes[element["id"]] = [element["lat"], element["lon"]]
        elif element["type"] == "way":
            ways.append(element)

                        
    roads = []
    for way in ways:
        tags = way.get("tags", {})
        node_ids = way.get("nodes", [])

                                  
        coordinates = []
        for nid in node_ids:
            if nid in nodes:
                coordinates.append(nodes[nid])

        if not coordinates:
            continue

        road = {
            "name": tags.get("name", "Unnamed"),
            "type": tags.get("highway", "unknown"),
            "ref": tags.get("ref", ""),
            "surface": tags.get("surface", "unknown"),
            "lanes": tags.get("lanes", ""),
            "coordinates": coordinates,
            "osm_id": way["id"],
        }
        roads.append(road)

    return roads


def get_district_centroids() -> Dict[str, dict]:
    """Get district centroids (reuses village_loader logic)."""
    try:
        from consequence.village_loader import get_district_centroids as _get
        return _get()
    except ImportError:
                         
        from config.river_systems import RIVER_SYSTEMS
        districts = {}

                                                                      
        for river in RIVER_SYSTEMS.values():
            for station in river.downstream_stations:
                districts[station.name] = {
                    "name": station.name,
                    "state": station.state,
                    "lat": station.lat,
                    "lon": station.lon,
                }
        return districts


def main():
    parser = argparse.ArgumentParser(description="Build road cache from OpenStreetMap")
    parser.add_argument("--build-cache", action="store_true", help="Build cache for all districts")
    parser.add_argument("--district", type=str, help="Build cache for one district")
    parser.add_argument("--status", action="store_true", help="Show cache status")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.status:
        cached = list(ROAD_CACHE_DIR.glob("*.json"))
        logger.info(f"Cached districts: {len(cached)}")
        total_roads = 0
        for f in sorted(cached):
            with open(f, encoding="utf-8") as fp:
                data = json.load(fp)
            total_roads += len(data)
            logger.info(f"  {f.stem}: {len(data)} roads")
        logger.info(f"  Total roads cached: {total_roads}")
        return

    if args.build_cache or args.district:
        districts = get_district_centroids()

        if args.district:
            matching = {
                k: v for k, v in districts.items()
                if k.lower() == args.district.lower()
            }
            if not matching:
                logger.error(f"District '{args.district}' not found")
                sys.exit(1)
            target_districts = matching
        else:
            target_districts = districts

        logger.info(f"Fetching roads for {len(target_districts)} districts from Overpass API")
        logger.info(f"Road types: {', '.join(ROAD_TYPES)}")
        logger.info(f"Rate limit: 1 request per {REQUEST_INTERVAL_SECONDS}s")

        total_roads = 0
        for i, (name, district) in enumerate(target_districts.items()):
            cache_file = ROAD_CACHE_DIR / f"{name.lower().replace(' ', '_')}.json"

            if cache_file.exists() and not args.district:
                with open(cache_file, encoding="utf-8") as f:
                    existing = json.load(f)
                                                                         
                if len(existing) > 0:
                    logger.info(f"  [{i+1}/{len(target_districts)}] {name}: already cached ({len(existing)} roads)")
                    total_roads += len(existing)
                    continue

            logger.info(f"  [{i+1}/{len(target_districts)}] {name} ({district['lat']:.2f}°N, {district['lon']:.2f}°E)...")

            roads = fetch_roads(district["lat"], district["lon"])

            if roads is None:
                logger.error(f"    ✗ Failed to fetch roads for {name}. Skipping cache write.")
                                                                                                      
                if cache_file.exists():
                    cache_file.unlink()
                continue

            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(roads, f, indent=2, ensure_ascii=False)

            total_roads += len(roads)
            logger.info(f"    ✓ {len(roads)} roads → {cache_file.name}")

                           
            if i < len(target_districts) - 1:
                time.sleep(REQUEST_INTERVAL_SECONDS)

        logger.info(f"\n✓ Cached {total_roads:,} roads across {len(target_districts)} districts")
        return

    parser.print_help()


if __name__ == "__main__":
    main()