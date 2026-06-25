"""
road_fetcher.py
------------------
Fetches real road network data from OpenStreetMap for any district,
replacing the hand-built simplified road segments that only covered
6 districts. Uses osmnx library which queries OpenStreetMap's Overpass
API.

This file is designed to be run on YOUR MACHINE (not this sandbox) since
OpenStreetMap's servers are blocked by this sandbox's network policy
(confirmed: osmnx requests returned 403 host_not_allowed earlier).
Your machine has confirmed internet access (proven by Open-Meteo and
FIRMS tests) so osmnx will work there.

USAGE (run on your machine, in the wildfire-system folder):
    python consequence/road_fetcher.py --district Chamoli
    python consequence/road_fetcher.py --all-districts
    python consequence/road_fetcher.py --test

After running --all-districts, road data is cached as JSON files in
data/road_cache/ and loaded automatically by the consequence layer.
"""
import sys
import json
import time
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "road_cache"

ROAD_TYPES_TO_INCLUDE = [
    "motorway", "trunk", "primary", "secondary",
    "tertiary", "unclassified", "residential",
    "motorway_link", "trunk_link", "primary_link"
]


class RoadFetcherError(Exception):
    pass


def fetch_roads_for_district(district_name: str, district_info: dict):
    """Fetches real road network from OpenStreetMap for a district.
    Uses the district's real boundary polygon (from national_district_loader)
    as the query area, so roads are fetched exactly within the real
    district boundary, not a rough bounding box."""
    try:
        import osmnx as ox
    except ImportError:
        raise RoadFetcherError("osmnx not installed. Run: pip install osmnx")

    from shapely.geometry import Polygon

    coords_lonlat = [(lon, lat) for lon, lat in district_info["polygon"]]
    district_polygon = Polygon(coords_lonlat)

    try:
        G = ox.graph_from_polygon(
            district_polygon,
            network_type="drive",
            retain_all=False
        )
    except Exception as e:
        raise RoadFetcherError(f"OSM fetch failed for {district_name}: {e}")

    edges = ox.graph_to_gdfs(G, nodes=False)
    road_segments = []

    for _, row in edges.iterrows():
        highway = row.get("highway", "")
        if isinstance(highway, list):
            highway = highway[0]
        if highway not in ROAD_TYPES_TO_INCLUDE:
            continue

        name = row.get("name", "Unnamed road")
        if isinstance(name, list):
            name = name[0]

        geom = row.geometry
        if geom is None:
            continue

        coords = list(geom.coords)
        if len(coords) < 2:
            continue

        mid_idx = len(coords) // 2
        mid_lat = coords[mid_idx][1]
        mid_lon = coords[mid_idx][0]

        road_segments.append({
            "name": str(name) if name else "Unnamed road",
            "road_class": str(highway),
            "from_coord": [coords[0][1], coords[0][0]],
            "to_coord": [coords[-1][1], coords[-1][0]],
            "mid_lat": round(mid_lat, 5),
            "mid_lon": round(mid_lon, 5),
            "length_m": round(row.get("length", 0), 0)
        })

    return road_segments


def build_district_road_cache(district_name: str, district_info: dict):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    roads = fetch_roads_for_district(district_name, district_info)
    cache_file = CACHE_DIR / f"{district_name.replace(' ', '_')}.json"
    with open(cache_file, "w") as f:
        json.dump(roads, f)
    return roads


def get_roads_for_district(district_name: str):
    """Public API used by threat_zone_calculator.py.
    Returns cached road segments if available, empty list otherwise."""
    cache_file = CACHE_DIR / f"{district_name.replace(' ', '_')}.json"
    if cache_file.exists():
        with open(cache_file) as f:
            return json.load(f)
    return []


def build_all_road_caches(pause_seconds: float = 2.0):
    """Fetches and caches roads for all 275 wildfire-relevant districts.
    pause_seconds: polite delay between OSM requests (OSM's Overpass API
    has rate limits - 2 seconds between requests is safe and respectful).
    Network timeouts are caught and retried once before marking as failed.
    Re-running this command is always safe -- cached districts are skipped."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "geospatial"))
    from national_district_loader import build_national_district_registry

    result = build_national_district_registry()
    registry = result["registry"]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Fetching roads for {len(registry)} districts from OpenStreetMap...")
    print("This will take approximately 10-15 minutes (2s pause per district).")
    print("Already-cached districts will be skipped. Safe to re-run if interrupted.")

    success = 0
    failed = []

    for i, (district_name, info) in enumerate(registry.items(), 1):
        cache_file = CACHE_DIR / f"{district_name.replace(' ', '_')}.json"
        if cache_file.exists():
            print(f"  [{i}/{len(registry)}] {district_name}: already cached, skipping")
            success += 1
            continue

        # Try once, retry once on any network/OSM error
        fetched = False
        for attempt in range(2):
            try:
                roads = build_district_road_cache(district_name, info)
                print(f"  [{i}/{len(registry)}] {district_name}: {len(roads)} road segments")
                success += 1
                time.sleep(pause_seconds)
                fetched = True
                break
            except KeyboardInterrupt:
                # User pressed Ctrl+C — stop gracefully and report progress
                print(f"\nInterrupted by user. Progress so far: {success} cached, {len(failed)} failed.")
                print("Re-run the command to resume — already-cached districts will be skipped.")
                return
            except Exception as e:
                err_str = str(e)[:120]
                if attempt == 0:
                    print(f"  [{i}/{len(registry)}] {district_name}: timeout/error, retrying in 10s... ({err_str})")
                    time.sleep(10)
                else:
                    print(f"  [{i}/{len(registry)}] {district_name}: FAILED after retry - {err_str}")
                    failed.append(district_name)
                    time.sleep(pause_seconds)

    print(f"\nDone. {success} succeeded, {len(failed)} failed.")
    if failed:
        print(f"Failed districts ({len(failed)}): {', '.join(failed[:15])}")
        print("Re-run the command to retry failed districts.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="OSM road network fetcher")
    parser.add_argument("--district", metavar="NAME",
                        help="Fetch roads for one specific district")
    parser.add_argument("--all-districts", action="store_true",
                        help="Fetch roads for all 275 wildfire-relevant districts")
    parser.add_argument("--test", action="store_true",
                        help="Quick test: fetch roads for Chamoli only")
    args = parser.parse_args()

    if args.test or args.district == "Chamoli":
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "geospatial"))
        from national_district_loader import build_national_district_registry
        result = build_national_district_registry()
        info = result["registry"]["Chamoli"]
        print("Fetching roads for Chamoli from OpenStreetMap...")
        roads = fetch_roads_for_district("Chamoli", info)
        print(f"Found {len(roads)} road segments")
        for r in roads[:5]:
            print(f"  {r['name']} ({r['road_class']}): {r['length_m']}m")
    elif args.district:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "geospatial"))
        from national_district_loader import build_national_district_registry
        result = build_national_district_registry()
        if args.district not in result["registry"]:
            print(f"District '{args.district}' not in national registry")
            sys.exit(1)
        roads = build_district_road_cache(args.district, result["registry"][args.district])
        print(f"Cached {len(roads)} road segments for {args.district}")
    elif args.all_districts:
        build_all_road_caches()
    else:
        parser.print_help()
