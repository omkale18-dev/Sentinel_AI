"""
CWC Public Bulletin Scraper — Secondary Data Source.

Scrapes India's Central Water Commission flood bulletin portal for
real-time gauge readings. Used to cross-validate Open-Meteo data.

Usage:
    python cwc_scraper.py --test    # Test connectivity
    python cwc_scraper.py --fetch   # Fetch current bulletin data
"""

import sys
import time
import logging
import argparse
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, List

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.river_systems import get_all_stations, get_station_by_name
from config.settings import (
    CWC_BULLETIN_URL,
    HTTP_TIMEOUT_SECONDS, HTTP_MAX_RETRIES, HTTP_RETRY_BACKOFF,
    LOG_DIR,
)

logger = logging.getLogger(__name__)


# CSS selector configuration — update these if CWC portal structure changes
SELECTORS = {
    "bulletin_table": "table.table",
    "station_name_col": 0,
    "river_name_col": 1,
    "current_level_col": 2,
    "danger_level_col": 3,
    "trend_col": 4,
}


class CWCScraper:
    """
    Scrapes CWC's public flood forecasting portal for real-time gauge readings.

    Designed as a secondary data source to cross-validate Open-Meteo readings.
    Handles portal downtime with retry/backoff and caches last successful scrape.
    """

    def __init__(self):
        self._cache: Dict[str, dict] = {}
        self._last_scrape: Optional[datetime] = None
        self._consecutive_failures: int = 0
        self._scrape_log: List[dict] = []

    def _log_scrape(self, success: bool, data_count: int = 0, error: str = None):
        """Log scrape attempt for monitoring."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "success": success,
            "data_count": data_count,
            "error": error,
        }
        self._scrape_log.append(entry)

                           
        log_file = LOG_DIR / "cwc_scraper.log"
        try:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            pass

    def fetch_bulletin(self) -> Optional[dict]:
        """
        Fetch the current CWC flood bulletin.

        Returns dict mapping station_name → gauge reading data, or None on failure.
        """
        for attempt in range(HTTP_MAX_RETRIES):
            try:
                resp = requests.get(
                    CWC_BULLETIN_URL,
                    timeout=HTTP_TIMEOUT_SECONDS,
                    headers={"User-Agent": "FloodWarningSystem/2.0 (Research)"},
                )
                resp.raise_for_status()

                stations = self._parse_bulletin(resp.text)

                if stations:
                    self._cache = stations
                    self._last_scrape = datetime.now()
                    self._consecutive_failures = 0
                    self._log_scrape(True, len(stations))
                    return stations
                else:
                                                                                
                    logger.warning("CWC page loaded but no station data found. Portal structure may have changed.")
                    self._log_scrape(False, error="no_data_in_response")
                    return None

            except requests.exceptions.RequestException as e:
                self._consecutive_failures += 1
                if attempt < HTTP_MAX_RETRIES - 1:
                    wait = HTTP_RETRY_BACKOFF ** (attempt + 1)
                    logger.warning(f"CWC scrape attempt {attempt + 1} failed: {e}. Retrying in {wait:.0f}s...")
                    time.sleep(wait)
                else:
                    self._log_scrape(False, error=str(e))
                    logger.error(f"CWC scrape failed after {HTTP_MAX_RETRIES} attempts: {e}")
                    return None

        return None

    def _parse_bulletin(self, html: str) -> Dict[str, dict]:
        """Parse CWC bulletin HTML to extract gauge readings."""
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            logger.error("beautifulsoup4 not installed. Run: pip install beautifulsoup4 lxml")
            return {}

        soup = BeautifulSoup(html, "lxml")
        stations = {}

                                     
        tables = soup.find_all("table")
        if not tables:
                                                              
            tables = soup.find_all("div", class_="table-responsive")

        for table in tables:
            rows = table.find_all("tr")
            for row in rows[1:]:               
                cells = row.find_all(["td", "th"])
                if len(cells) < 4:
                    continue

                try:
                    station_name = cells[SELECTORS["station_name_col"]].get_text(strip=True)
                    river_name = cells[SELECTORS["river_name_col"]].get_text(strip=True)
                    current_level_text = cells[SELECTORS["current_level_col"]].get_text(strip=True)
                    danger_level_text = cells[SELECTORS["danger_level_col"]].get_text(strip=True)

                                          
                    current_level = self._parse_float(current_level_text)
                    danger_level = self._parse_float(danger_level_text)

                                     
                    trend = "unknown"
                    if len(cells) > SELECTORS["trend_col"]:
                        trend_text = cells[SELECTORS["trend_col"]].get_text(strip=True).lower()
                        if "rising" in trend_text or "↑" in trend_text:
                            trend = "rising"
                        elif "falling" in trend_text or "↓" in trend_text:
                            trend = "falling"
                        elif "steady" in trend_text or "→" in trend_text:
                            trend = "steady"

                                                        
                    our_station = get_station_by_name(station_name)

                    stations[station_name] = {
                        "station_name": station_name,
                        "river_name": river_name,
                        "current_level_m": current_level,
                        "danger_level_m": danger_level,
                        "trend": trend,
                        "above_danger": current_level > danger_level if current_level and danger_level else False,
                        "matched_to_config": our_station.name if our_station else None,
                        "source": "cwc",
                        "scraped_at": datetime.now().isoformat(),
                    }

                except (IndexError, ValueError) as e:
                    continue

        return stations

    def _parse_float(self, text: str) -> Optional[float]:
        """Parse a float from text, handling common formatting."""
        if not text:
            return None
                                                      
        cleaned = "".join(c for c in text if c.isdigit() or c in ".-")
        try:
            return float(cleaned)
        except ValueError:
            return None

    def get_cached_data(self) -> Dict[str, dict]:
        """Return last successfully scraped data."""
        return self._cache.copy()

    def get_matched_stations(self) -> Dict[str, dict]:
        """Return only stations that match our config/river_systems."""
        return {
            name: data
            for name, data in self._cache.items()
            if data.get("matched_to_config")
        }

    def get_scrape_status(self) -> dict:
        """Return scraper health status."""
        return {
            "last_scrape": self._last_scrape.isoformat() if self._last_scrape else None,
            "cache_size": len(self._cache),
            "consecutive_failures": self._consecutive_failures,
            "total_scrapes": len(self._scrape_log),
            "status": (
                "ok" if self._consecutive_failures == 0
                else "degraded" if self._consecutive_failures < 3
                else "failed"
            ),
        }

    def check_connectivity(self) -> dict:
        """Dry-run connectivity check without parsing."""
        try:
            resp = requests.head(
                CWC_BULLETIN_URL,
                timeout=10,
                headers={"User-Agent": "FloodWarningSystem/2.0"},
            )
            return {
                "reachable": True,
                "status_code": resp.status_code,
                "url": CWC_BULLETIN_URL,
            }
        except requests.exceptions.RequestException as e:
            return {
                "reachable": False,
                "error": str(e),
                "url": CWC_BULLETIN_URL,
            }


def main():
    parser = argparse.ArgumentParser(description="CWC flood bulletin scraper")
    parser.add_argument("--test", action="store_true", help="Test connectivity only")
    parser.add_argument("--fetch", action="store_true", help="Fetch and display bulletin data")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    scraper = CWCScraper()

    if args.test:
        logger.info("Testing CWC portal connectivity...")
        result = scraper.check_connectivity()
        if result["reachable"]:
            logger.info(f"  ✓ Reachable (HTTP {result['status_code']})")
        else:
            logger.warning(f"  ✗ Not reachable: {result.get('error', 'unknown')}")

    elif args.fetch:
        logger.info("Fetching CWC flood bulletin...")
        data = scraper.fetch_bulletin()
        if data:
            logger.info(f"  Found {len(data)} stations")
            matched = scraper.get_matched_stations()
            logger.info(f"  Matched to our config: {len(matched)}")
            for name, info in list(matched.items())[:5]:
                logger.info(
                    f"    {name} ({info['river_name']}): "
                    f"{info['current_level_m']}m / danger: {info['danger_level_m']}m "
                    f"[{info['trend']}]"
                )
        else:
            logger.warning("  No data retrieved")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()