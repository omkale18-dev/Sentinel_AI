import sys
import argparse
from pathlib import Path
from datetime import datetime, timedelta, timezone

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "geospatial"))
from district_boundaries import DISTRICT_BOUNDARIES

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

CURRENT_VARS = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation"
HOURLY_VARS = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation"
DAILY_VARS = "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max"


class WeatherClientError(Exception):
    pass


def fetch_weather(district_name: str, forecast_days: int = 7, timeout: int = 20):
    if district_name not in DISTRICT_BOUNDARIES:
        raise WeatherClientError(f"Unknown district: {district_name}")

    center = DISTRICT_BOUNDARIES[district_name]["center"]
    params = {
        "latitude": center["lat"],
        "longitude": center["lon"],
        "current": CURRENT_VARS,
        "hourly": HOURLY_VARS,
        "daily": DAILY_VARS,
        "timezone": "Asia/Kolkata",
        "forecast_days": forecast_days
    }

    try:
        resp = requests.get(FORECAST_URL, params=params, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise WeatherClientError(f"Network error for {district_name}: {e}")

    data = resp.json()
    if "error" in data and data["error"]:
        raise WeatherClientError(f"Open-Meteo error for {district_name}: {data.get('reason', 'unknown')}")

    data["district"] = district_name
    return data


def fetch_weather_batch(forecast_days: int = 7, timeout: int = 25):
    names = list(DISTRICT_BOUNDARIES.keys())
    lats = ",".join(str(DISTRICT_BOUNDARIES[n]["center"]["lat"]) for n in names)
    lons = ",".join(str(DISTRICT_BOUNDARIES[n]["center"]["lon"]) for n in names)

    params = {
        "latitude": lats,
        "longitude": lons,
        "current": CURRENT_VARS,
        "hourly": HOURLY_VARS,
        "daily": DAILY_VARS,
        "timezone": "Asia/Kolkata",
        "forecast_days": forecast_days
    }

    try:
        resp = requests.get(FORECAST_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        data_list = resp.json()
    except requests.RequestException as e:
        raise WeatherClientError(f"Batch fetch failed: {e}")

    if not isinstance(data_list, list):
        raise WeatherClientError(f"Expected array for multi-location request, got: {type(data_list)}")

    return dict(zip(names, data_list))


def fetch_historical(district_name: str, days_back: int = 365, timeout: int = 20):
    if district_name not in DISTRICT_BOUNDARIES:
        raise WeatherClientError(f"Unknown district: {district_name}")

    center = DISTRICT_BOUNDARIES[district_name]["center"]
    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - timedelta(days=days_back)

    params = {
        "latitude": center["lat"],
        "longitude": center["lon"],
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": "Asia/Kolkata"
    }

    try:
        resp = requests.get(ARCHIVE_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        raise WeatherClientError(f"Historical fetch failed for {district_name}: {e}")


def to_model_features(weather_json: dict, historical_avg_temp_c: float = None):
    current = weather_json.get("current", {})
    daily = weather_json.get("daily", {})

    current_temp_c = current.get("temperature_2m")
    humidity_pct = current.get("relative_humidity_2m")
    wind_speed_kmh = current.get("wind_speed_10m")
    wind_direction_deg = current.get("wind_direction_10m")

    temp_anomaly_c = None
    if current_temp_c is not None and historical_avg_temp_c is not None:
        temp_anomaly_c = round(current_temp_c - historical_avg_temp_c, 1)

    days_since_rain = None
    precip_daily = daily.get("precipitation_sum", [])
    for i, p in enumerate(reversed(precip_daily)):
        if p and p > 1.0:
            days_since_rain = i
            break
    if days_since_rain is None and precip_daily:
        days_since_rain = len(precip_daily)

    return {
        "current_temp_c": current_temp_c,
        "temp_anomaly_c": temp_anomaly_c,
        "humidity_pct": humidity_pct,
        "wind_speed_kmh": wind_speed_kmh,
        "wind_direction_deg": wind_direction_deg,
        "days_since_rain": days_since_rain,
        "_source": "open_meteo_live"
    }


def test_connection():
    print("Testing Open-Meteo connection...")
    try:
        data = fetch_weather("Chamoli")
        print(f"  SUCCESS: {data.get('current', {})}")
        print(f"  Features: {to_model_features(data)}")
        return True
    except WeatherClientError as e:
        print(f"  FAILED: {e}")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open-Meteo weather client")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--fetch-all", action="store_true")
    args = parser.parse_args()

    if args.test:
        sys.exit(0 if test_connection() else 1)
    elif args.fetch_all:
        print("Fetching weather for all districts...")
        try:
            results = fetch_weather_batch()
            for name, data in results.items():
                c = data.get("current", {})
                print(f"  {name}: {c.get('temperature_2m')}°C, {c.get('relative_humidity_2m')}% humidity, {c.get('wind_speed_10m')} km/h")
        except WeatherClientError as e:
            print(f"  FAILED: {e}")
            sys.exit(1)
    else:
        parser.print_help()
