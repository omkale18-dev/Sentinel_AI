# -*- coding: utf-8 -*-
"""
fetch_gee_ndvi_cache.py
========================
Fetches real historical Sentinel-2 NDVI from Google Earth Engine for all
30 fire training locations across 3 years and all relevant months.

Results cached to data/ndvi_cache.json so fetch_era5_training_data.py
can use real NDVI instead of synthetic values.

USAGE:
    python ml/fetch_gee_ndvi_cache.py

Estimated time: ~20-30 minutes (180+ GEE queries, ~5s each)
"""
import sys
import json
import time
from pathlib import Path
from datetime import datetime, timedelta

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "ingestion"))
sys.path.insert(0, str(BASE_DIR / "geospatial"))

DATA_DIR  = BASE_DIR / "data"
CACHE_FILE = DATA_DIR / "ndvi_cache.json"

GEE_PROJECT_ID     = "concrete-flight-460320-k6"
SENTINEL2          = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_MAX_PCT      = 25
COMPOSITE_DAYS     = 20   # wider window for better cloud coverage

# Same locations as fetch_era5_training_data.py
FIRE_LOCATIONS = [
    {"name":"Chamoli",       "lat":30.40,"lon":79.32,"state":"Uttarakhand"},
    {"name":"Uttarkashi",    "lat":30.73,"lon":78.44,"state":"Uttarakhand"},
    {"name":"Tehri",         "lat":30.38,"lon":78.48,"state":"Uttarakhand"},
    {"name":"Pauri",         "lat":29.87,"lon":78.78,"state":"Uttarakhand"},
    {"name":"Rudraprayag",   "lat":30.28,"lon":78.98,"state":"Uttarakhand"},
    {"name":"Shimla_HP",     "lat":31.10,"lon":77.17,"state":"Himachal Pradesh"},
    {"name":"Kangra",        "lat":32.09,"lon":76.26,"state":"Himachal Pradesh"},
    {"name":"Kullu",         "lat":31.95,"lon":77.11,"state":"Himachal Pradesh"},
    {"name":"Sundargarh",    "lat":22.13,"lon":84.03,"state":"Odisha"},
    {"name":"Keonjhar",      "lat":21.62,"lon":85.58,"state":"Odisha"},
    {"name":"Mayurbhanj",    "lat":21.94,"lon":86.27,"state":"Odisha"},
    {"name":"Visakhapatnam", "lat":17.68,"lon":82.89,"state":"Andhra Pradesh"},
    {"name":"East_Godavari", "lat":17.32,"lon":82.00,"state":"Andhra Pradesh"},
    {"name":"Balaghat",      "lat":21.82,"lon":80.19,"state":"Madhya Pradesh"},
    {"name":"Mandla",        "lat":22.60,"lon":80.38,"state":"Madhya Pradesh"},
    {"name":"Bastar",        "lat":19.12,"lon":82.00,"state":"Chhattisgarh"},
    {"name":"Lohardaga",     "lat":23.43,"lon":84.68,"state":"Jharkhand"},
    {"name":"Singhbhum",     "lat":22.80,"lon":86.18,"state":"Jharkhand"},
    {"name":"Gadchiroli",    "lat":20.13,"lon":80.00,"state":"Maharashtra"},
    {"name":"Chandrapur",    "lat":19.96,"lon":79.29,"state":"Maharashtra"},
    {"name":"Aizawl",        "lat":23.72,"lon":92.71,"state":"Mizoram"},
    {"name":"Churachandpur", "lat":24.33,"lon":93.67,"state":"Manipur"},
    {"name":"Nilgiris",      "lat":11.40,"lon":76.73,"state":"Tamil Nadu"},
    {"name":"Wayanad",       "lat":11.60,"lon":76.07,"state":"Kerala"},
    {"name":"Kodagu",        "lat":12.32,"lon":75.77,"state":"Karnataka"},
    {"name":"Chikkamagaluru","lat":13.32,"lon":75.77,"state":"Karnataka"},
    {"name":"Alwar_forest",  "lat":27.55,"lon":76.62,"state":"Rajasthan"},
    {"name":"Dangs",         "lat":20.83,"lon":73.73,"state":"Gujarat"},
    {"name":"Goalpara",      "lat":26.17,"lon":90.62,"state":"Assam"},
    {"name":"Coimbatore_F",  "lat":11.30,"lon":76.95,"state":"Tamil Nadu"},
]

FIRE_MONTHS = {
    "Uttarakhand":      [3, 4, 5],
    "Himachal Pradesh": [3, 4, 5],
    "Odisha":           [2, 3, 4],
    "Andhra Pradesh":   [2, 3, 4],
    "Madhya Pradesh":   [2, 3, 4, 5],
    "Chhattisgarh":     [2, 3, 4, 5],
    "Jharkhand":        [2, 3, 4],
    "Maharashtra":      [3, 4, 5],
    "Mizoram":          [2, 3, 4],
    "Manipur":          [2, 3, 4],
    "Tamil Nadu":       [2, 3, 4],
    "Kerala":           [2, 3, 4],
    "Karnataka":        [2, 3, 4],
    "Rajasthan":        [4, 5, 6],
    "Gujarat":          [3, 4, 5],
    "Assam":            [2, 3, 4],
}
NO_FIRE_MONTHS = [7, 8]
YEARS = [2021, 2022, 2023]


def init_ee():
    import ee
    try:
        ee.Initialize(project=GEE_PROJECT_ID)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=GEE_PROJECT_ID)
    return ee


def fetch_ndvi_point(ee, lat, lon, year, month, window_days=COMPOSITE_DAYS):
    """Fetch median NDVI at a point for a month using Sentinel-2."""
    end_dt   = datetime(year, month, 28)
    start_dt = end_dt - timedelta(days=window_days)
    end_str  = end_dt.strftime("%Y-%m-%d")
    start_str = start_dt.strftime("%Y-%m-%d")

    point = ee.Geometry.Point([lon, lat])
    buf   = point.buffer(2000)   # 2km buffer around point

    def mask_clouds(img):
        qa = img.select("QA60")
        mask = (qa.bitwiseAnd(1 << 10).eq(0)
                  .And(qa.bitwiseAnd(1 << 11).eq(0)))
        return img.updateMask(mask)

    col = (
        ee.ImageCollection(SENTINEL2)
        .filterDate(start_str, end_str)
        .filterBounds(buf)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD_MAX_PCT))
        .map(mask_clouds)
    )

    if col.size().getInfo() == 0:
        return None   # no valid scenes in this window

    composite = col.median().clip(buf)
    ndvi_img  = composite.normalizedDifference(["B8", "B4"]).rename("NDVI")

    stats = ndvi_img.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=buf,
        scale=20,
        maxPixels=1e8
    ).getInfo()
    return stats.get("NDVI")


def main():
    print("Initialising Google Earth Engine ...")
    ee = init_ee()
    print(f"  Project: {GEE_PROJECT_ID}  OK\n")

    # Load existing cache if any
    cache = {}
    if CACHE_FILE.exists():
        with open(CACHE_FILE) as f:
            cache = json.load(f)
        print(f"  Loaded {len(cache)} existing entries from cache\n")

    total_queries = 0
    fetched = 0
    skipped = 0
    failed  = 0

    for loc in FIRE_LOCATIONS:
        lat, lon   = loc["lat"], loc["lon"]
        state      = loc["state"]
        fire_mos   = FIRE_MONTHS.get(state, [3, 4, 5])
        all_months = list(set(fire_mos + NO_FIRE_MONTHS))

        for year in YEARS:
            for month in all_months:
                key = f"{lat:.2f}_{lon:.2f}_{year}_{month:02d}"
                total_queries += 1

                if key in cache:
                    skipped += 1
                    continue

                try:
                    ndvi = fetch_ndvi_point(ee, lat, lon, year, month)
                    cache[key] = round(ndvi, 4) if ndvi is not None else None
                    status = f"NDVI={cache[key]}" if cache[key] is not None else "no data (cloudy)"
                    fetched += 1
                    print(f"  [{fetched+skipped}/{total_queries}] {loc['name']} {year}-{month:02d}: {status}")
                except Exception as e:
                    cache[key] = None
                    failed += 1
                    print(f"  [{fetched+skipped}/{total_queries}] {loc['name']} {year}-{month:02d}: ERROR — {e}")

                # Save after every 10 fetches
                if (fetched + failed) % 10 == 0:
                    with open(CACHE_FILE, "w") as f:
                        json.dump(cache, f, indent=2)

                time.sleep(1.0)   # polite rate limiting

    # Final save
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)

    valid = sum(1 for v in cache.values() if v is not None)
    print(f"\nDone! {fetched} fetched, {skipped} skipped, {failed} failed")
    print(f"Cache: {valid}/{len(cache)} valid NDVI values → {CACHE_FILE}")


if __name__ == "__main__":
    main()
