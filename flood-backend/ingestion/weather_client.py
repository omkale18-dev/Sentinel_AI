"""
Open-Meteo Live Data Client (Rebuilt)

Fetches real-time river discharge and weather data for all gauge stations.
Returns structured data matching the training feature format for direct
inference by the flood predictor.

Primary live data source — complemented by CWC scraper as secondary.

Usage:
    from ingestion.flood_open_meteo_client import FloodOpenMeteoClient
    client = FloodOpenMeteoClient()
    data = client.fetch_river_data("Brahmaputra")

    # CLI test
    python flood_open_meteo_client.py --test
"""

import sys
import time
import logging
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Optional

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.river_systems import RIVER_SYSTEMS, get_all_stations, GaugeStation
from config.settings import (
    OPEN_METEO_FLOOD_URL, OPEN_METEO_WEATHER_URL,
    HTTP_TIMEOUT_SECONDS, HTTP_MAX_RETRIES, HTTP_RETRY_BACKOFF,
    MAX_DATA_AGE_HOURS,
)

logger = logging.getLogger(__name__)


class FloodOpenMeteoClient:
    """
    Fetches live river discharge and weather data from Open-Meteo APIs.

    Features:
    - Fetches for all 15 gauge stations across 6 rivers
    - Returns data in the exact feature format expected by FloodPredictor
    - Staleness detection (flags data older than MAX_DATA_AGE_HOURS)
    - Graceful degradation (returns cached data with 'stale' quality on failure)
    - Retry logic with exponential backoff
    """

    def __init__(self):
        self._cache: Dict[str, dict] = {}                                       
        self._last_update: Dict[str, datetime] = {}

    def _request_with_retry(self, url: str, params: dict) -> Optional[dict]:
        """Make HTTP request with retry logic."""
        for attempt in range(HTTP_MAX_RETRIES):
            try:
                resp = requests.get(url, params=params, timeout=HTTP_TIMEOUT_SECONDS)
                resp.raise_for_status()
                return resp.json()
            except requests.exceptions.RequestException as e:
                if attempt < HTTP_MAX_RETRIES - 1:
                    wait = HTTP_RETRY_BACKOFF ** (attempt + 1)
                    logger.warning(f"Request failed (attempt {attempt + 1}): {e}. Retrying in {wait:.0f}s")
                    time.sleep(wait)
                else:
                    logger.error(f"Request failed after {HTTP_MAX_RETRIES} attempts: {e}")
                    return None

    def fetch_discharge(self, lat: float, lon: float) -> Optional[dict]:
        """
        Fetch river discharge from Open-Meteo Flood API.

        Returns dict with daily discharge values for past 7 days + forecast.
        """
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": "river_discharge",
            "past_days": 10,
            "forecast_days": 3,
        }

        data = self._request_with_retry(OPEN_METEO_FLOOD_URL, params)
        if not data or "daily" not in data:
            return None

        daily = data["daily"]
        dates = daily.get("time", [])
        discharge = daily.get("river_discharge", [])

                           
        records = []
        for i, date_str in enumerate(dates):
            val = discharge[i] if i < len(discharge) and discharge[i] is not None else None
            if val is not None:
                records.append({"date": date_str, "discharge_m3s": float(val)})

        return {"records": records, "raw": data}

    def fetch_weather(self, lat: float, lon: float) -> Optional[dict]:
        """
        Fetch weather data from Open-Meteo Forecast API.

        Returns precipitation, soil moisture, temperature for past 7 days.
        """
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": "precipitation_sum,soil_moisture_0_to_7cm_mean,temperature_2m_mean",
            "past_days": 10,
            "forecast_days": 3,
            "timezone": "auto",
        }

        data = self._request_with_retry(OPEN_METEO_WEATHER_URL, params)
        if not data or "daily" not in data:
            return None

        daily = data["daily"]
        return {
            "dates": daily.get("time", []),
            "precipitation": daily.get("precipitation_sum", []),
            "soil_moisture": daily.get("soil_moisture_0_to_7cm_mean", []),
            "temperature": daily.get("temperature_2m_mean", []),
        }

    def _compute_features(
        self, discharge_data: dict, weather_data: dict, station: GaugeStation
    ) -> dict:
        """Convert raw API responses into the feature format expected by FloodPredictor."""
        records = discharge_data.get("records", [])
        if not records:
            return self._empty_features(station, "no_data")

                                       
        discharges = [r["discharge_m3s"] for r in records]

        if len(discharges) == 0:
            return self._empty_features(station, "no_data")

        current = discharges[-1]

                           
        change_1d = current - discharges[-2] if len(discharges) >= 2 else 0
        change_3d = current - discharges[-4] if len(discharges) >= 4 else 0
        change_7d = current - discharges[-8] if len(discharges) >= 8 else 0

                                       
        last_7 = discharges[-7:] if len(discharges) >= 7 else discharges
        rolling_mean_7d = sum(last_7) / len(last_7)
        rolling_max_7d = max(last_7)

                          
        precip = weather_data.get("precipitation", []) if weather_data else []
        soil = weather_data.get("soil_moisture", []) if weather_data else []
        temp = weather_data.get("temperature", []) if weather_data else []

                             
        rainfall_1d = precip[-1] if precip and precip[-1] is not None else 0
        rainfall_3d = sum(p for p in precip[-3:] if p is not None) if precip else 0
        rainfall_7d = sum(p for p in precip[-7:] if p is not None) if precip else 0

                                                                
        soil_val = soil[-1] if soil and soil[-1] is not None else 0.5
        soil_moisture = soil_val * 100 if soil_val <= 1 else soil_val

                     
        temperature = temp[-1] if temp and temp[-1] is not None else 25.0

        features = {
            "discharge_m3s": current,
            "discharge_change_1d": change_1d,
            "discharge_change_3d": change_3d,
            "discharge_change_7d": change_7d,
            "rolling_mean_7d": rolling_mean_7d,
            "rolling_max_7d": rolling_max_7d,
            "rainfall_1d": rainfall_1d,
            "rainfall_3d": rainfall_3d,
            "rainfall_7d": rainfall_7d,
            "soil_moisture": soil_moisture,
            "temperature": temperature,
            "downstream_discharge_current": current,                                   
            "station_name": station.name,
            "river_name": station.river,
            "is_upstream": station.is_upstream,
            "status": "ok",
            "data_quality": "good",
            "fetched_at": datetime.now().isoformat(),
        }

        return features

    def _empty_features(self, station: GaugeStation, reason: str) -> dict:
        """Return empty feature dict with error status."""
        return {
            "discharge_m3s": 0,
            "discharge_change_1d": 0,
            "discharge_change_3d": 0,
            "discharge_change_7d": 0,
            "rolling_mean_7d": 0,
            "rolling_max_7d": 0,
            "rainfall_1d": 0,
            "rainfall_3d": 0,
            "rainfall_7d": 0,
            "soil_moisture": 50,
            "temperature": 25,
            "downstream_discharge_current": 0,
            "station_name": station.name,
            "river_name": station.river,
            "is_upstream": station.is_upstream,
            "status": "error",
            "error": reason,
            "data_quality": "unavailable",
            "fetched_at": datetime.now().isoformat(),
        }

    def fetch_station_data(self, station: GaugeStation) -> dict:
        """
        Fetch complete feature data for a single station.

        Returns cached data with 'stale' quality if API fails.
        """
        discharge_data = self.fetch_discharge(station.lat, station.lon)
        weather_data = self.fetch_weather(station.lat, station.lon)

        if discharge_data:
            features = self._compute_features(discharge_data, weather_data, station)
                                    
            self._cache[station.name] = features
            self._last_update[station.name] = datetime.now()
            return features
        elif station.name in self._cache:
                                                   
            cached = self._cache[station.name].copy()
            age_hours = (datetime.now() - self._last_update[station.name]).total_seconds() / 3600
            cached["data_quality"] = "stale"
            cached["status"] = "cached"
            cached["cache_age_hours"] = round(age_hours, 1)
            logger.warning(f"Using cached data for {station.name} (age: {age_hours:.1f}h)")
            return cached
        else:
            return self._empty_features(station, "api_failed_no_cache")

    def fetch_all_stations(self) -> Dict[str, dict]:
        """Fetch data for all gauge stations across all rivers."""
        all_data = {}
        for station in get_all_stations():
            logger.debug(f"Fetching {station.name} ({station.river})...")
            data = self.fetch_station_data(station)
            all_data[station.name] = data
            time.sleep(0.5)                 
        return all_data

    def fetch_river_data(self, river_name: str) -> dict:
        """
        Fetch upstream and downstream data for a specific river.

        Returns structured data ready for FloodPredictor.predict_upstream_to_downstream()
        """
        river = RIVER_SYSTEMS.get(river_name)
        if not river:
            return {"error": f"Unknown river: {river_name}"}

        result = {"upstream": {}, "downstream": {}, "data_quality": "good"}

                                 
        upstream_data = []
        for station in river.upstream_stations:
            data = self.fetch_station_data(station)
            upstream_data.append(data)
            if data.get("data_quality") != "good":
                result["data_quality"] = data["data_quality"]

                                   
        downstream_data = []
        for station in river.downstream_stations:
            data = self.fetch_station_data(station)
            downstream_data.append(data)

                                             
        if upstream_data:
            primary_up = upstream_data[0]
                                              
            if downstream_data:
                primary_up["downstream_discharge_current"] = downstream_data[0].get("discharge_m3s", 0)
            result["upstream"] = primary_up

                                        
        if downstream_data:
            result["downstream"] = downstream_data[0]

                                                              
        result["weather"] = {
            "rainfall_1d": upstream_data[0].get("rainfall_1d", 0) if upstream_data else 0,
            "rainfall_3d": upstream_data[0].get("rainfall_3d", 0) if upstream_data else 0,
            "rainfall_7d": upstream_data[0].get("rainfall_7d", 0) if upstream_data else 0,
            "soil_moisture": upstream_data[0].get("soil_moisture", 50) if upstream_data else 50,
            "temperature": upstream_data[0].get("temperature", 25) if upstream_data else 25,
        }

        return result

    def test_connection(self) -> dict:
        """Test connectivity to all Open-Meteo endpoints."""
        results = {}

                        
        test_station = RIVER_SYSTEMS["Brahmaputra"].downstream_stations[0]            
        discharge = self.fetch_discharge(test_station.lat, test_station.lon)
        results["flood_api"] = {
            "status": "ok" if discharge else "failed",
            "station": test_station.name,
            "n_records": len(discharge.get("records", [])) if discharge else 0,
        }

                          
        weather = self.fetch_weather(test_station.lat, test_station.lon)
        results["weather_api"] = {
            "status": "ok" if weather else "failed",
            "station": test_station.name,
            "n_days": len(weather.get("dates", [])) if weather else 0,
        }

        return results

    def get_staleness_report(self) -> dict:
        """Report data freshness for all cached stations."""
        report = {}
        now = datetime.now()
        for name, last_update in self._last_update.items():
            age_hours = (now - last_update).total_seconds() / 3600
            report[name] = {
                "last_update": last_update.isoformat(),
                "age_hours": round(age_hours, 1),
                "stale": age_hours > MAX_DATA_AGE_HOURS,
            }
        return report


def main():
    parser = argparse.ArgumentParser(description="Open-Meteo flood data client")
    parser.add_argument("--test", action="store_true", help="Test connectivity")
    parser.add_argument("--river", type=str, help="Fetch data for specific river")
    parser.add_argument("--all", action="store_true", help="Fetch all stations")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    client = FloodOpenMeteoClient()

    if args.test:
        logger.info("Testing Open-Meteo API connectivity...")
        results = client.test_connection()
        for endpoint, status in results.items():
            logger.info(f"  {endpoint}: {status}")

                                       
        logger.info("\nFetching sample data for Guwahati (Brahmaputra)...")
        river_data = client.fetch_river_data("Brahmaputra")
        upstream = river_data.get("upstream", {})
        if upstream.get("status") == "ok":
            logger.info(f"  Upstream discharge:  {upstream.get('discharge_m3s', 'N/A')} m³/s")
            logger.info(f"  Change (1d):         {upstream.get('discharge_change_1d', 'N/A')} m³/s")
            logger.info(f"  Rainfall (7d):       {upstream.get('rainfall_7d', 'N/A')} mm")
            logger.info(f"  Soil moisture:       {upstream.get('soil_moisture', 'N/A')}%")
            logger.info(f"  Temperature:         {upstream.get('temperature', 'N/A')}°C")
            logger.info(f"  Data quality:        {upstream.get('data_quality', 'N/A')}")
        else:
            logger.warning(f"  Failed: {upstream.get('error', 'unknown')}")

    elif args.river:
        data = client.fetch_river_data(args.river)
        import json
        print(json.dumps(data, indent=2, default=str))

    elif args.all:
        data = client.fetch_all_stations()
        for name, station_data in data.items():
            status = station_data.get("status", "unknown")
            discharge = station_data.get("discharge_m3s", "N/A")
            logger.info(f"  {name}: {status} — {discharge} m³/s")


if __name__ == "__main__":
    main()