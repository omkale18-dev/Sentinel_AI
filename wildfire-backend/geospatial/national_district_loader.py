"""
national_district_loader.py
-------------------------------
Replaces the 6 hand-built approximate district polygons with real
boundaries for all 641 Indian districts (Census 2011), loaded from an
actual shapefile - then filters to a wildfire-relevant subset using
state-level forest cover data, rather than monitoring all 641 districts
uniformly (most of which have no meaningful wildfire risk - deserts,
dense urban areas, etc).

DATA SOURCE: datameet/maps GitHub repository (Districts/Census_2011/),
a well-known open-source India administrative boundary dataset, fetched
via codeload.github.com (on this sandbox's allowed domain list) - this is
REAL Census 2011 district boundary data, not approximated or fabricated.

CORRECTION FROM EARLIER BUILD: "Similipal" was used as a district name in
the original 6-district hand-built list. It is not actually a district -
it's a tiger reserve located inside Mayurbhanj district, Odisha. This
loader uses the correct real district name (Mayurbhanj) going forward.
"""
import sys
from pathlib import Path
import geopandas as gpd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forest_cover_data import get_relevant_states, STATE_FOREST_COVER_PCT, get_unlisted_states_note

SHAPEFILE_PATH = Path(__file__).resolve().parent.parent / "data" / "boundaries" / "2011_Dist.shp"

# Our original 6 pilot districts, now mapped to their REAL district names
# (correcting the Similipal -> Mayurbhanj issue) - kept as the priority
# "Tier 1" pilot set even within the national dataset.
PILOT_DISTRICTS = {
    "Chamoli": "Uttarakhand",
    "Nainital": "Uttarakhand",
    "Shimla": "Himachal Pradesh",
    "Kullu": "Himachal Pradesh",
    "Mayurbhanj": "Odisha",
    "Nayagarh": "Odisha"
}


class DistrictLoaderError(Exception):
    pass


def load_all_districts():
    """Loads the full real 641-district dataset. Returns a GeoDataFrame
    with columns DISTRICT, ST_NM, geometry (WGS84/EPSG:4326)."""
    if not SHAPEFILE_PATH.exists():
        raise DistrictLoaderError(
            f"Shapefile not found at {SHAPEFILE_PATH}. Run the data fetch step "
            f"(see README) to download Census 2011 district boundaries first."
        )
    gdf = gpd.read_file(SHAPEFILE_PATH)
    return gdf


def load_wildfire_relevant_districts(threshold_pct: float = 25.0):
    """Returns a GeoDataFrame filtered to districts in states meeting the
    forest-cover relevance threshold. This is the actual national-scope
    district list the wildfire system should monitor - real boundaries,
    filtered to where wildfire risk is meaningful, not all 641 uniformly."""
    gdf = load_all_districts()
    relevant_states = get_relevant_states(threshold_pct)
    filtered = gdf[gdf["ST_NM"].isin(relevant_states)].copy()
    return filtered, relevant_states


def get_district_polygon_coords(gdf_row):
    """Converts a GeoDataFrame row's geometry into the [lon, lat] polygon
    coordinate list format used throughout this project's existing
    district_boundaries.py / grid_generator.py code, so the national
    dataset is a drop-in for the same downstream H3 grid pipeline.

    Handles MultiPolygon districts by taking the largest constituent
    polygon - a reasonable simplification for grid generation purposes,
    since H3 tessellation needs a single polygon boundary."""
    geom = gdf_row.geometry
    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda g: g.area)
    coords = list(geom.exterior.coords)
    return [[round(lon, 4), round(lat, 4)] for lon, lat in coords]


def build_national_district_registry(threshold_pct: float = 25.0, simplify_tolerance: float = 0.01):
    """Builds the full national district registry in the same schema as
    the original DISTRICT_BOUNDARIES dict, ready to replace/extend it.

    simplify_tolerance: degrees of geometry simplification (Douglas-Peucker)
    applied before extracting coordinates - real district polygons can have
    thousands of vertices, which would make H3 polyfill slow and the
    coordinate lists unwieldy. 0.01 degrees (~1km) is a reasonable
    simplification for grid-generation purposes."""
    filtered_gdf, relevant_states = load_wildfire_relevant_districts(threshold_pct)
    filtered_gdf["geometry"] = filtered_gdf.geometry.simplify(simplify_tolerance, preserve_topology=True)

    registry = {}
    skipped = []
    for _, row in filtered_gdf.iterrows():
        try:
            coords = get_district_polygon_coords(row)
            if len(coords) < 4:
                skipped.append(row["DISTRICT"])
                continue
            district_name = row["DISTRICT"]
            registry[district_name] = {
                "state": row["ST_NM"],
                "forest_range": f"{district_name} Forest Division",
                "center": {
                    "lat": round(row.geometry.centroid.y, 4),
                    "lon": round(row.geometry.centroid.x, 4)
                },
                "polygon": coords,
                "is_pilot_district": district_name in PILOT_DISTRICTS,
                "forest_cover_pct_state_level": STATE_FOREST_COVER_PCT.get(row["ST_NM"])
            }
        except Exception as e:
            skipped.append(f"{row.get('DISTRICT', 'unknown')} ({e})")

    return {
        "registry": registry,
        "total_districts": len(registry),
        "relevant_states": relevant_states,
        "skipped_districts": skipped,
        "scope_note": get_unlisted_states_note()
    }


if __name__ == "__main__":
    print("Loading real Census 2011 district boundaries...")
    all_gdf = load_all_districts()
    print(f"  Total districts in dataset: {len(all_gdf)}")
    print(f"  Total states/UTs: {all_gdf['ST_NM'].nunique()}")
    print()

    print("Building wildfire-relevant national registry...")
    result = build_national_district_registry()
    print(f"  Relevant states ({len(result['relevant_states'])}): {sorted(result['relevant_states'])}")
    print(f"  Districts included: {result['total_districts']}")
    print(f"  Districts skipped (degenerate geometry): {len(result['skipped_districts'])}")
    if result["skipped_districts"]:
        print(f"    {result['skipped_districts'][:5]}...")
    print()
    print("  Pilot districts found in registry:")
    for name in PILOT_DISTRICTS:
        status = "FOUND" if name in result["registry"] else "MISSING"
        print(f"    {name}: {status}")
    print()
    print("SCOPE NOTE:", result["scope_note"])
