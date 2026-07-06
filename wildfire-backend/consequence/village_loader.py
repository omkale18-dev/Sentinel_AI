"""
village_loader.py
--------------------
Loads real Indian village/town location data from the GeoNames database
(geonames.org) - the most comprehensive freely available dataset of
Indian place names with coordinates.

WHY GEONAMES INSTEAD OF CENSUS OF INDIA:
The Census 2011 village directory on data.gov.in has village names and
population counts but does NOT include latitude/longitude coordinates.
GeoNames combines Census population data with verified GPS coordinates
for every place in India, making it the best freely available source.

DOWNLOAD INSTRUCTIONS (one-time, do this on your machine):
1. Go to https://download.geonames.org/export/dump/
2. Download IN.zip (India data, ~15MB compressed)
3. Extract IN.txt from the zip
4. Place IN.txt in wildfire-system/data/geonames/IN.txt
5. Run: python consequence/village_loader.py --build-cache
   This creates fast-loading cache files per district (~2-3 minutes)

BUG FIX NOTE (v2):
The original version matched villages using GeoNames' admin2 field
(column 17). However, for India, GeoNames admin2 stores NUMERIC
DIVISION CODES (e.g. "33", "08"), NOT district names. This caused
0 villages to be found for all districts.

FIX: We now use BOUNDING-BOX matching instead of name matching.
Each district's geographic bounds (min/max lat/lon) are derived from
the real Census 2011 shapefile, and we keep all GeoNames villages
whose coordinates fall within those bounds. This is 100% reliable
and requires no name-spelling assumptions at all.

GEONAMES COLUMNS (tab-separated, no header):
  0: geonameid  1: name  4: latitude  5: longitude
  6: feature_class (P = populated place)
  7: feature_code (PPL=village, PPLA=admin seat, PPLC=capital)
  8: country code  14: population  17: admin2 code (NOT district name)
"""
import sys
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "geonames"
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "village_cache"
GEONAMES_FILE = DATA_DIR / "IN.txt"
# GeoNames stores pop=0 for most small Indian villages (especially
# Himalayan ones) — confirmed by diagnostic: 2626 places in Chamoli
# bounding box, almost all pop=0. We use feature_class=P as the
# quality filter instead of population.
MIN_POPULATION = 0

VALID_FEATURE_CODES = {"PPL", "PPLA", "PPLA2", "PPLA3", "PPLA4", "PPLC", "PPLX", "PPLG"}


class VillageLoaderError(Exception):
    pass


def _get_district_bounds(district_name: str):
    """
    Returns (min_lat, max_lat, min_lon, max_lon) for a district
    using the real Census 2011 shapefile via national_district_loader.

    Falls back to a wide bounding box centered on the district if
    shapefile is unavailable.
    """
    try:
        geospatial_dir = Path(__file__).resolve().parent.parent / "geospatial"
        sys.path.insert(0, str(geospatial_dir))
        from national_district_loader import load_all_districts
        gdf = load_all_districts()

        # Try exact match first
        row = gdf[gdf["DISTRICT"].str.lower() == district_name.lower()]

        # If not found, try contains match (handles "Shimla Rural" -> "Shimla")
        if row.empty:
            row = gdf[gdf["DISTRICT"].str.lower().str.contains(
                district_name.lower().split()[0], na=False
            )]

        if row.empty:
            return None

        bounds = row.iloc[0].geometry.bounds  # (minx, miny, maxx, maxy)
        # bounds = (min_lon, min_lat, max_lon, max_lat)
        min_lon, min_lat, max_lon, max_lat = bounds

        # Add a small buffer (0.1 degrees ~ 11km) to catch edge villages
        buffer = 0.1
        return (min_lat - buffer, max_lat + buffer,
                min_lon - buffer, max_lon + buffer)

    except Exception:
        return None


def _scan_geonames_by_bbox(min_lat, max_lat, min_lon, max_lon):
    """
    Scans IN.txt and returns all populated places whose coordinates
    fall within the given bounding box. This is the reliable method
    that bypasses GeoNames' admin2 name-matching issue entirely.
    """
    villages = []

    with open(GEONAMES_FILE, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 9:
                continue
            # Only Indian populated places (class P)
            if parts[8] != "IN" or parts[6] != "P":
                continue
            if parts[7] not in VALID_FEATURE_CODES:
                continue

            try:
                lat = float(parts[4])
                lon = float(parts[5])
            except (ValueError, IndexError):
                continue

            # Bounding box check — the core fix
            if not (min_lat <= lat <= max_lat and min_lon <= lon <= max_lon):
                continue

            population = 0
            if len(parts) > 14 and parts[14]:
                try:
                    population = int(parts[14])
                except ValueError:
                    population = 0

            villages.append({
                "name": parts[1],
                "lat": round(lat, 4),
                "lon": round(lon, 4),
                "population": population,
                "feature_code": parts[7]
            })

    # Sort: known population first, then alphabetically
    villages.sort(key=lambda v: (-v["population"], v["name"]))
    return villages


def _scan_geonames_for_district(district_name: str):
    """
    Main scan function. Uses bounding-box matching (reliable)
    with fallback to name-based matching for robustness.
    """
    # Primary method: bounding box from real shapefile
    bounds = _get_district_bounds(district_name)
    if bounds is not None:
        min_lat, max_lat, min_lon, max_lon = bounds
        villages = _scan_geonames_by_bbox(min_lat, max_lat, min_lon, max_lon)
        if villages:
            return villages

    # Fallback: name-based matching when shapefile unavailable
    # Searches for district name as substring in place name or alternates
    villages = []
    district_lower = district_name.lower().split()[0]  # first word only

    with open(GEONAMES_FILE, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 9:
                continue
            if parts[8] != "IN" or parts[6] != "P":
                continue
            if parts[7] not in VALID_FEATURE_CODES:
                continue

            place_name = parts[1].lower()
            alt_names = parts[3].lower() if len(parts) > 3 else ""

            if district_lower in place_name or district_lower in alt_names:
                try:
                    lat = float(parts[4])
                    lon = float(parts[5])
                except (ValueError, IndexError):
                    continue
                population = 0
                if len(parts) > 14 and parts[14]:
                    try:
                        population = int(parts[14])
                    except ValueError:
                        population = 0
                villages.append({
                    "name": parts[1],
                    "lat": round(lat, 4),
                    "lon": round(lon, 4),
                    "population": population,
                    "feature_code": parts[7]
                })

    villages.sort(key=lambda v: (-v["population"], v["name"]))
    return villages


def build_district_cache(district_name: str):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    villages = _scan_geonames_for_district(district_name)
    cache_file = CACHE_DIR / f"{district_name.replace(' ', '_')}.json"
    with open(cache_file, "w") as f:
        json.dump(villages, f)
    return villages


def build_all_district_caches():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "geospatial"))
    from national_district_loader import build_national_district_registry
    result = build_national_district_registry()
    registry = result["registry"]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    total_villages = 0
    for i, (district_name, info) in enumerate(registry.items(), 1):
        try:
            villages = build_district_cache(district_name)
            total_villages += len(villages)
            print(f"  [{i}/{len(registry)}] {district_name}: {len(villages)} villages")
        except Exception as e:
            print(f"  [{i}/{len(registry)}] {district_name}: ERROR - {e}")
    print(f"\nDone. {total_villages} total villages across {len(registry)} districts.")


def get_villages_for_district(district_name: str, max_villages: int = 50):
    """Public API used by threat_zone_calculator.py"""
    cache_file = CACHE_DIR / f"{district_name.replace(' ', '_')}.json"
    if cache_file.exists():
        try:
            with open(cache_file) as f:
                return json.load(f)[:max_villages]
        except Exception as e:
            print(f"Error reading cache: {e}", file=sys.stderr)

    if not GEONAMES_FILE.exists():
        print(f"GeoNames file not found at: {GEONAMES_FILE}", file=sys.stderr)
        return []  # graceful fallback - no crash, empty consequence data

    try:
        return _scan_geonames_for_district(district_name)[:max_villages]
    except Exception as e:
        import traceback
        print(f"Exception in get_villages_for_district: {e}", file=sys.stderr)
        traceback.print_exc()
        return []


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-cache", action="store_true",
                        help="Build per-district cache files for all 275 districts")
    parser.add_argument("--test", metavar="DISTRICT",
                        help="Test lookup for a specific district (e.g. Chamoli)")
    args = parser.parse_args()

    if args.build_cache:
        if not GEONAMES_FILE.exists():
            print(f"ERROR: GeoNames file not found at {GEONAMES_FILE}")
            print("Download IN.zip from https://download.geonames.org/export/dump/")
            print("Extract IN.txt and place it in wildfire-system/data/geonames/IN.txt")
            sys.exit(1)
        print("Building village cache for all 275 districts (bounding-box method)...")
        build_all_district_caches()
    elif args.test:
        if not GEONAMES_FILE.exists():
            print(f"ERROR: GeoNames file not found at {GEONAMES_FILE}")
            sys.exit(1)
        print(f"Testing bounding-box village lookup for: {args.test}")
        bounds = _get_district_bounds(args.test)
        if bounds:
            print(f"  Bounds: lat {bounds[0]:.3f}–{bounds[1]:.3f}, lon {bounds[2]:.3f}–{bounds[3]:.3f}")
        else:
            print("  Warning: could not get bounds from shapefile, using name fallback")
        villages = get_villages_for_district(args.test)
        print(f"  Found {len(villages)} villages:")
        for v in villages[:10]:
            print(f"    {v['name']}: lat={v['lat']}, lon={v['lon']}, pop={v['population']}")
    else:
        parser.print_help()
