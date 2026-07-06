import os
import sys
import time
import argparse
from io import StringIO
from pathlib import Path
from datetime import datetime, timezone

import requests
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "geospatial"))
from district_boundaries import DISTRICT_BOUNDARIES

FIRMS_BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
DEFAULT_SOURCE = "VIIRS_SNPP_NRT"
DEFAULT_DAY_RANGE = 1


class FirmsClientError(Exception):
    pass


def _district_bbox(district_name: str, buffer_deg: float = 0.1):
    district = DISTRICT_BOUNDARIES[district_name]
    lons = [pt[0] for pt in district["polygon"]]
    lats = [pt[1] for pt in district["polygon"]]
    west, east = min(lons) - buffer_deg, max(lons) + buffer_deg
    south, north = min(lats) - buffer_deg, max(lats) + buffer_deg
    return f"{west:.4f},{south:.4f},{east:.4f},{north:.4f}"


def get_map_key():
    key = os.environ.get("FIRMS_MAP_KEY")
    if not key:
        raise FirmsClientError(
            "FIRMS_MAP_KEY not set. Get a free key at https://firms.modaps.eosdis.nasa.gov/api/area/"
        )
    return key


def check_transaction_status(map_key: str = None):
    key = map_key or get_map_key()
    url = f"https://firms.modaps.eosdis.nasa.gov/mapserver/mapkey_status/?MAP_KEY={key}"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    return resp.json()


def fetch_hotspots(district_name: str, source: str = DEFAULT_SOURCE,
                   day_range: int = DEFAULT_DAY_RANGE, map_key: str = None,
                   date: str = None, timeout: int = 30):
    key = map_key or get_map_key()
    bbox = _district_bbox(district_name)
    url = f"{FIRMS_BASE_URL}/{key}/{source}/{bbox}/{day_range}"
    if date:
        url += f"/{date}"

    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise FirmsClientError(f"Network error for {district_name}: {e}")

    text = resp.text.strip()
    if not text or "Invalid MAP_KEY" in text or text.lower().startswith("error"):
        raise FirmsClientError(f"FIRMS API error for {district_name}: '{text[:200]}'")

    try:
        df = pd.read_csv(StringIO(text))
    except Exception as e:
        raise FirmsClientError(f"Could not parse FIRMS response for {district_name}: {e}")

    df["district"] = district_name
    df["fetched_at_utc"] = datetime.now(timezone.utc).isoformat()
    return df


def fetch_all_districts(source: str = DEFAULT_SOURCE, day_range: int = DEFAULT_DAY_RANGE,
                        map_key: str = None, pause_seconds: float = 1.0):
    key = map_key or get_map_key()
    all_dfs = []
    errors = []

    for district_name in DISTRICT_BOUNDARIES:
        try:
            df = fetch_hotspots(district_name, source, day_range, key)
            if not df.empty:
                all_dfs.append(df)
            print(f"  {district_name}: {len(df)} hotspot(s)")
        except FirmsClientError as e:
            errors.append((district_name, str(e)))
            print(f"  {district_name}: FAILED - {e}")
        time.sleep(pause_seconds)

    if errors:
        print(f"\n{len(errors)} district(s) failed.")

    return pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()


def hotspot_to_api_input(row: pd.Series, district_name: str):
    frp = row.get("frp", row.get("FRP", 0))
    confidence = row.get("confidence", row.get("CONFIDENCE", 50))
    if isinstance(confidence, str):
        confidence_map = {"l": 30, "low": 30, "n": 70, "nominal": 70, "h": 90, "high": 90}
        confidence = confidence_map.get(str(confidence).lower(), 50)
    bright = row.get("bright_ti4", row.get("brightness", row.get("BRIGHTNESS", 330)))
    return {
        "lat": float(row["latitude"]),
        "lon": float(row["longitude"]),
        "satellite_frp_mw": float(frp) if pd.notna(frp) else 0.0,
        "satellite_brightness_k": float(bright) if pd.notna(bright) else 330.0,
        "satellite_confidence_pct": float(confidence),
        "district": district_name,
    }


def test_connection():
    print("Testing NASA FIRMS connection...")
    try:
        key = get_map_key()
        print(f"  API key found")
    except FirmsClientError as e:
        print(f"  FAILED: {e}")
        return False

    try:
        df = fetch_hotspots("Chamoli", map_key=key)
        print(f"  SUCCESS: {len(df)} hotspot(s) for Chamoli")
        if not df.empty:
            print(df.head(3).to_string())
        return True
    except FirmsClientError as e:
        print(f"  FAILED: {e}")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NASA FIRMS fire hotspot client")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--fetch-all", action="store_true")
    args = parser.parse_args()

    if args.test:
        sys.exit(0 if test_connection() else 1)
    elif args.fetch_all:
        df = fetch_all_districts()
        if df.empty:
            print("No active fire hotspots detected.")
        else:
            out = Path(__file__).resolve().parent.parent / "data" / "live_hotspots.csv"
            df.to_csv(out, index=False)
            print(f"Saved {len(df)} hotspots → {out}")
    else:
        parser.print_help()
