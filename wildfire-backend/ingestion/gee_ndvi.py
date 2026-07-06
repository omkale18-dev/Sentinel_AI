import sys
import argparse
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "geospatial"))
from district_boundaries import DISTRICT_BOUNDARIES

GEE_PROJECT_ID = "concrete-flight-460320-k6"
SENTINEL2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_COVER_MAX_PCT = 20
COMPOSITE_WINDOW_DAYS = 14


class GeeClientError(Exception):
    pass


def initialize_earth_engine(project_id: str = GEE_PROJECT_ID):
    try:
        import ee
    except ImportError:
        raise GeeClientError("earthengine-api not installed. Run: pip install earthengine-api")

    try:
        ee.Initialize(project=project_id)
    except Exception:
        try:
            ee.Authenticate()
            ee.Initialize(project=project_id)
        except Exception as e:
            raise GeeClientError(f"Earth Engine authentication failed: {e}")
    return ee


def _district_geometry(ee_module, district_name: str):
    district = DISTRICT_BOUNDARIES[district_name]
    coords = [district["polygon"]]
    return ee_module.Geometry.Polygon(coords)


def compute_ndvi_image(ee_module, geometry, end_date: str = None, window_days: int = COMPOSITE_WINDOW_DAYS):
    if end_date is None:
        end_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    end = ee_module.Date(end_date)
    start = end.advance(-window_days, "day")

    def mask_clouds(image):
        qa = image.select("QA60")
        cloud_bit_mask = 1 << 10
        cirrus_bit_mask = 1 << 11
        mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))
        return image.updateMask(mask)

    collection = (
        ee_module.ImageCollection(SENTINEL2_COLLECTION)
        .filterDate(start, end)
        .filterBounds(geometry)
        .filter(ee_module.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD_COVER_MAX_PCT))
        .map(mask_clouds)
    )

    composite = collection.median().clip(geometry)
    ndvi = composite.normalizedDifference(["B8", "B4"]).rename("NDVI")
    return ndvi


def get_ndvi_for_district(district_name: str, project_id: str = GEE_PROJECT_ID, end_date: str = None):
    ee = initialize_earth_engine(project_id)
    geometry = _district_geometry(ee, district_name)
    ndvi_image = compute_ndvi_image(ee, geometry, end_date)

    try:
        stats = ndvi_image.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=geometry,
            scale=10,
            maxPixels=1e9
        ).getInfo()
    except Exception as e:
        raise GeeClientError(f"Earth Engine computation failed for {district_name}: {e}")

    mean_ndvi = stats.get("NDVI")
    if mean_ndvi is None:
        raise GeeClientError(
            f"No valid NDVI pixels for {district_name} — likely full cloud cover. Try a wider window."
        )

    return {
        "district": district_name,
        "mean_ndvi": round(mean_ndvi, 4),
        "window_days": COMPOSITE_WINDOW_DAYS,
        "end_date": end_date or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "source": SENTINEL2_COLLECTION
    }


def sample_ndvi_at_points(district_name: str, points: list, project_id: str = GEE_PROJECT_ID,
                           end_date: str = None):
    ee = initialize_earth_engine(project_id)
    geometry = _district_geometry(ee, district_name)
    ndvi_image = compute_ndvi_image(ee, geometry, end_date)

    features = [
        ee.Feature(ee.Geometry.Point([lon, lat]), {"point_id": i})
        for i, (lat, lon) in enumerate(points)
    ]
    fc = ee.FeatureCollection(features)
    sampled = ndvi_image.sampleRegions(collection=fc, scale=10, geometries=False)

    try:
        results_raw = sampled.getInfo()["features"]
    except Exception as e:
        raise GeeClientError(f"Batch NDVI sampling failed for {district_name}: {e}")

    results = [None] * len(points)
    for feat in results_raw:
        props = feat["properties"]
        idx = props["point_id"]
        lat, lon = points[idx]
        results[idx] = {"lat": lat, "lon": lon, "ndvi": props.get("NDVI")}

    return results


def test_connection():
    print("Testing Earth Engine connection...")
    print(f"  Project: {GEE_PROJECT_ID}")
    try:
        result = get_ndvi_for_district("Chamoli")
        print(f"  SUCCESS: {result}")
        return True
    except GeeClientError as e:
        print(f"  FAILED: {e}")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Google Earth Engine NDVI client")
    parser.add_argument("--auth", action="store_true", help="One-time browser authentication")
    parser.add_argument("--test", action="store_true", help="Quick test for Chamoli")
    parser.add_argument("--fetch-all", action="store_true", help="Fetch NDVI for all districts")
    args = parser.parse_args()

    if args.auth:
        try:
            import ee
            ee.Authenticate()
            print("Authentication complete.")
        except Exception as e:
            print(f"Authentication failed: {e}")
            sys.exit(1)
    elif args.test:
        sys.exit(0 if test_connection() else 1)
    elif args.fetch_all:
        print("Fetching NDVI for all monitored districts...")
        for district_name in DISTRICT_BOUNDARIES:
            try:
                result = get_ndvi_for_district(district_name)
                print(f"  {district_name}: mean NDVI = {result['mean_ndvi']}")
            except GeeClientError as e:
                print(f"  {district_name}: ERROR - {e}")
    else:
        parser.print_help()
