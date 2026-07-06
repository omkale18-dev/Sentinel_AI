"""
Ingestion Monitor — Data Source Health Tracking.

Monitors Open-Meteo and CWC data sources for staleness, failures,
and cross-source discrepancies. Silent failures in a flood warning
system are the most dangerous failure mode.

Usage:
    from ingestion.ingestion_monitor import IngestionMonitor
    monitor = IngestionMonitor()
    monitor.record_success("open_meteo", "Guwahati")

    # CLI
    python ingestion_monitor.py --status
"""

import sys
import logging
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.river_systems import get_all_stations
from config.settings import MAX_DATA_AGE_HOURS, DISCREPANCY_THRESHOLD_PCT, LOG_DIR

logger = logging.getLogger(__name__)


def is_monsoon_season() -> bool:
    """Check if current month is monsoon season (June-October)."""
    return datetime.now().month in (6, 7, 8, 9, 10)


class IngestionMonitor:
    """
    Tracks data source health across all stations and sources.

    Alerts on:
    - Staleness: no fresh data for > MAX_DATA_AGE_HOURS during monsoon
    - Consecutive failures: 3+ failed fetches from same source
    - Discrepancies: Open-Meteo and CWC disagree by > DISCREPANCY_THRESHOLD_PCT
    """

    def __init__(self):
                                                                                           
        self._health: Dict[str, Dict[str, dict]] = {}
        self._state_file = LOG_DIR / "ingestion_health_state.json"
        self._init_stations()
        self._load_state()

    def _save_state(self):
        """Serialize current health state to disk."""
        try:
            state = {}
            for station, sources in self._health.items():
                state[station] = {}
                for source, entry in sources.items():
                    state[station][source] = entry.copy()
                    if entry.get("last_update") and isinstance(entry["last_update"], datetime):
                        state[station][source]["last_update"] = entry["last_update"].isoformat()
            
            with open(self._state_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save ingestion health state: {e}")

    def _load_state(self):
        """Deserialize health state from disk if available."""
        if not self._state_file.exists():
            return
        try:
            with open(self._state_file, "r", encoding="utf-8") as f:
                state = json.load(f)
            
            for station, sources in state.items():
                if station not in self._health:
                    self._health[station] = {}
                for source, entry in sources.items():
                    self._health[station][source] = entry
                    if entry.get("last_update"):
                        self._health[station][source]["last_update"] = datetime.fromisoformat(entry["last_update"])
        except Exception as e:
            logger.warning(f"Failed to load ingestion health state: {e}")

    def _init_stations(self):
        """Initialize health tracking for all stations."""
        for station in get_all_stations():
            self._health[station.name] = {
                "open_meteo": {
                    "last_update": None,
                    "status": "unknown",
                    "consecutive_failures": 0,
                    "last_value": None,
                    "last_error": None,
                },
                "cwc": {
                    "last_update": None,
                    "status": "unknown",
                    "consecutive_failures": 0,
                    "last_value": None,
                    "last_error": None,
                },
            }

    def record_success(
        self, source: str, station_name: str, value: float = None
    ):
        """Record a successful data fetch."""
        if station_name not in self._health:
            self._health[station_name] = {}
        if source not in self._health[station_name]:
            self._health[station_name][source] = {}

        entry = self._health[station_name][source]
        entry["last_update"] = datetime.now()
        entry["status"] = "ok"
        entry["consecutive_failures"] = 0
        entry["last_value"] = value
        entry["last_error"] = None
        self._save_state()

    def record_failure(self, source: str, station_name: str, error: str = ""):
        """Record a failed data fetch."""
        if station_name not in self._health:
            self._health[station_name] = {}
        if source not in self._health[station_name]:
            self._health[station_name][source] = {}

        entry = self._health[station_name][source]
        entry["consecutive_failures"] = entry.get("consecutive_failures", 0) + 1
        entry["last_error"] = error

        # Alert on 3+ consecutive failures
        if entry["consecutive_failures"] >= 3:
            entry["status"] = "failed"
            logger.error(
                f"ALERT: {source} has failed {entry['consecutive_failures']} "
                f"consecutive times for {station_name}: {error}"
            )
        else:
            entry["status"] = "degraded"
        self._save_state()

    def check_staleness(self) -> list:
        """Check all stations for stale data. Returns list of alerts."""
        alerts = []
        now = datetime.now()
        threshold = MAX_DATA_AGE_HOURS

                                         
        if not is_monsoon_season():
            threshold *= 2

        for station_name, sources in self._health.items():
            for source_name, source_data in sources.items():
                last_update = source_data.get("last_update")
                if last_update is None:
                    continue

                age_hours = (now - last_update).total_seconds() / 3600
                if age_hours > threshold:
                    alert = {
                        "type": "stale_data",
                        "station": station_name,
                        "source": source_name,
                        "age_hours": round(age_hours, 1),
                        "threshold_hours": threshold,
                        "severity": "high" if is_monsoon_season() else "medium",
                    }
                    alerts.append(alert)
                    logger.warning(
                        f"STALE DATA: {station_name}/{source_name} — "
                        f"{age_hours:.1f}h old (threshold: {threshold}h)"
                    )

        return alerts

    def check_discrepancies(self) -> list:
        """
        Check for discrepancies between Open-Meteo and CWC data.

        Large disagreements may indicate one source is wrong.
        """
        alerts = []

        for station_name, sources in self._health.items():
            om = sources.get("open_meteo", {})
            cwc = sources.get("cwc", {})

            om_val = om.get("last_value")
            cwc_val = cwc.get("last_value")

            if om_val is not None and cwc_val is not None and om_val > 0:
                pct_diff = abs(om_val - cwc_val) / om_val * 100

                if pct_diff > DISCREPANCY_THRESHOLD_PCT:
                    alert = {
                        "type": "source_discrepancy",
                        "station": station_name,
                        "open_meteo_value": om_val,
                        "cwc_value": cwc_val,
                        "difference_pct": round(pct_diff, 1),
                        "threshold_pct": DISCREPANCY_THRESHOLD_PCT,
                    }
                    alerts.append(alert)
                    logger.warning(
                        f"DISCREPANCY: {station_name} — "
                        f"Open-Meteo: {om_val:.0f}, CWC: {cwc_val:.0f} "
                        f"({pct_diff:.1f}% difference)"
                    )

        return alerts

    def get_health_status(self) -> Dict[str, dict]:
        """Return full health status for all stations."""
        now = datetime.now()
        status = {}

        for station_name, sources in self._health.items():
            station_status = {}
            for source_name, source_data in sources.items():
                last_update = source_data.get("last_update")
                age_hours = (
                    round((now - last_update).total_seconds() / 3600, 1)
                    if last_update
                    else None
                )

                station_status[source_name] = {
                    "status": source_data.get("status", "unknown"),
                    "last_update": last_update.isoformat() if last_update else None,
                    "age_hours": age_hours,
                    "consecutive_failures": source_data.get("consecutive_failures", 0),
                    "last_error": source_data.get("last_error"),
                }
            status[station_name] = station_status

        return status

    def get_data_quality(self, station_name: str) -> str:
        """
        Get overall data quality assessment for a station.

        Returns: 'good', 'degraded', 'stale', or 'unavailable'
        """
        if station_name not in self._health:
            return "unavailable"

        sources = self._health[station_name]
        now = datetime.now()

                                             
        for source_data in sources.values():
            status = source_data.get("status", "unknown")
            last_update = source_data.get("last_update")

            if status == "ok" and last_update:
                age_hours = (now - last_update).total_seconds() / 3600
                if age_hours <= MAX_DATA_AGE_HOURS:
                    return "good"
                elif age_hours <= MAX_DATA_AGE_HOURS * 2:
                    return "degraded"
                else:
                    return "stale"

                                          
        has_any = any(
            s.get("last_update") is not None for s in sources.values()
        )

        return "stale" if has_any else "unavailable"

    def get_summary(self) -> dict:
        """Get a summary of overall system health."""
        total_stations = len(self._health)
        good = sum(1 for s in self._health if self.get_data_quality(s) == "good")
        degraded = sum(1 for s in self._health if self.get_data_quality(s) == "degraded")
        stale = sum(1 for s in self._health if self.get_data_quality(s) == "stale")
        unavailable = sum(1 for s in self._health if self.get_data_quality(s) == "unavailable")

        staleness_alerts = self.check_staleness()
        discrepancy_alerts = self.check_discrepancies()

        return {
            "total_stations": total_stations,
            "good": good,
            "degraded": degraded,
            "stale": stale,
            "unavailable": unavailable,
            "is_monsoon": is_monsoon_season(),
            "staleness_alerts": len(staleness_alerts),
            "discrepancy_alerts": len(discrepancy_alerts),
            "overall_status": (
                "healthy" if good > total_stations * 0.7
                else "degraded" if good + degraded > total_stations * 0.5
                else "critical"
            ),
        }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Ingestion monitor")
    parser.add_argument("--status", action="store_true", help="Print health status")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    monitor = IngestionMonitor()

    if args.status:
        summary = monitor.get_summary()
        logger.info(f"Ingestion Health Summary:")
        logger.info(f"  Total stations: {summary['total_stations']}")
        logger.info(f"  Good:           {summary['good']}")
        logger.info(f"  Degraded:       {summary['degraded']}")
        logger.info(f"  Stale:          {summary['stale']}")
        logger.info(f"  Unavailable:    {summary['unavailable']}")
        logger.info(f"  Monsoon season: {summary['is_monsoon']}")
        logger.info(f"  Overall:        {summary['overall_status']}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()