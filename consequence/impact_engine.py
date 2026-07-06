"""
Consequence Engine — Village/Road Impact Intelligence.

Translates flood predictions into actionable consequence reports:
which villages to evacuate, which roads to close, in what order.

This is the genuine differentiator — CWC monitors rivers but doesn't
provide this village/road-level operational intelligence.

Usage:
    from consequence.consequence_engine import ConsequenceEngine
    engine = ConsequenceEngine()
    report = engine.assess_impact(prediction_result, district_name)
"""

import sys
import json
import math
import logging
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.river_systems import RIVER_SYSTEMS, get_station_by_name
from config.settings import (
    VILLAGE_CACHE_DIR, ROAD_CACHE_DIR,
    INUNDATION_KM_PER_DISCHARGE_RATIO,
    MAX_INUNDATION_RADIUS_KM, MIN_INUNDATION_RADIUS_KM,
)

logger = logging.getLogger(__name__)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance between two lat/lon points in kilometers."""
    R = 6371.0                      
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


class ConsequenceEngine:
    """
    Translates flood predictions into village-level and road-level consequences.

    Given a prediction (downstream discharge, flood probability, river),
    calculates which villages and roads are within the estimated inundation
    zone and prioritizes evacuation/blocking actions.
    """

    def __init__(self):
        self._village_cache: Dict[str, list] = {}
        self._road_cache: Dict[str, list] = {}

    def _load_village_cache(self, district_name: str) -> list:
        """Load village data from cache for a district."""
        if district_name in self._village_cache:
            return self._village_cache[district_name]

        cache_file = VILLAGE_CACHE_DIR / f"{district_name.lower().replace(' ', '_')}.json"
        if not cache_file.exists():
            logger.debug(f"No village cache for {district_name}")
            return []

        try:
            with open(cache_file) as f:
                villages = json.load(f)
            self._village_cache[district_name] = villages
            return villages
        except Exception as e:
            logger.warning(f"Failed to load village cache for {district_name}: {e}")
            return []

    def _load_road_cache(self, district_name: str) -> list:
        """Load road data from cache for a district."""
        if district_name in self._road_cache:
            return self._road_cache[district_name]

        cache_file = ROAD_CACHE_DIR / f"{district_name.lower().replace(' ', '_')}.json"
        if not cache_file.exists():
            logger.debug(f"No road cache for {district_name}")
            return []

        try:
            with open(cache_file) as f:
                roads = json.load(f)
            self._road_cache[district_name] = roads
            return roads
        except Exception as e:
            logger.warning(f"Failed to load road cache for {district_name}: {e}")
            return []

    def calculate_inundation_radius(
        self, predicted_discharge: float, danger_discharge: float
    ) -> float:
        """
        Estimate flood inundation radius in km.

        Based on ratio of predicted discharge to danger level.
        This is a heuristic — real systems use DEM-based inundation models.
        """
        if danger_discharge <= 0 or predicted_discharge <= danger_discharge:
            return 0.0

        ratio = predicted_discharge / danger_discharge
        radius = (ratio - 1) * INUNDATION_KM_PER_DISCHARGE_RATIO + MIN_INUNDATION_RADIUS_KM
        return min(radius, MAX_INUNDATION_RADIUS_KM)

    def assess_impact(
        self,
        prediction: dict,
        district_name: str,
    ) -> dict:
        """
        Generate a consequence report for a district based on flood prediction.

        Args:
            prediction: Output from FloodPredictor.predict_upstream_to_downstream()
            district_name: Name of the district to assess

        Returns:
            Dict with affected villages, roads, evacuation priorities, etc.
        """
        river_name = prediction.get("river_name", "")
        downstream_station = prediction.get("downstream_station", "")
        predicted_discharge = prediction.get("predicted_downstream_discharge", 0)
        danger_discharge = prediction.get("danger_level_m3s", 0)
        flood_probability = prediction.get("flood_probability", 0)
        alert_stage = prediction.get("alert_stage", "GREEN")

        # No consequence analysis for GREEN alerts
        if alert_stage == "GREEN" and flood_probability < 0.3:
            return {
                "district": district_name,
                "river_name": river_name,
                "downstream_station": downstream_station,
                "alert_stage": alert_stage,
                "flood_probability": flood_probability,
                "inundation_radius_km": 0,
                "affected_villages": [],
                "affected_roads": [],
                "total_population_at_risk": 0,
                "evacuation_priority": [],
                "message": "No flood threat. Routine monitoring continues.",
            }

                                     
        inundation_km = self.calculate_inundation_radius(predicted_discharge, danger_discharge)
        discharge_ratio = predicted_discharge / danger_discharge if danger_discharge > 0 else 0

                                                                                
        if inundation_km == 0 and flood_probability >= 0.3:
            inundation_km = MIN_INUNDATION_RADIUS_KM + flood_probability * 5

                                                           
        station = get_station_by_name(downstream_station)
        if not station:
                                                                 
            river = RIVER_SYSTEMS.get(river_name)
            station = river.downstream_stations[0] if river else None

        if not station:
            return {
                "district": district_name,
                "error": f"Cannot find station for distance calculations",
                "alert_stage": alert_stage,
            }

        station_lat, station_lon = station.lat, station.lon

        # Find affected villages
        villages = self._load_village_cache(district_name)
        affected_villages = []
        total_population = 0

        for village in villages:
            v_lat = village.get("lat", 0)
            v_lon = village.get("lon", 0)
            dist_km = haversine_km(station_lat, station_lon, v_lat, v_lon)

            if dist_km <= inundation_km:
                population = village.get("population", 0)
                total_population += population

                                                                                        
                flood_speed_kmh = 7             
                time_to_impact = dist_km / flood_speed_kmh

                affected_villages.append({
                    "name": village.get("name", "Unknown"),
                    "distance_km": round(dist_km, 2),
                    "time_to_impact_hours": round(time_to_impact, 1),
                    "population": population,
                    "elevation": village.get("elevation", 0),
                    "priority": 0,                     
                })

                                                                           
        affected_villages.sort(key=lambda v: v["distance_km"])
        for i, v in enumerate(affected_villages):
            v["priority"] = i + 1

                             
        roads = self._load_road_cache(district_name)
        affected_roads = []

        for road in roads:
                                                                           
            coords = road.get("coordinates", [])
            min_dist = float("inf")

            for coord in coords:
                if isinstance(coord, list) and len(coord) >= 2:
                    dist = haversine_km(station_lat, station_lon, coord[0], coord[1])
                    min_dist = min(min_dist, dist)

            if min_dist <= inundation_km:
                road_type = road.get("type", "unknown")
                action = (
                    "block" if min_dist < inundation_km * 0.5
                    else "divert" if min_dist < inundation_km * 0.8
                    else "monitor"
                )

                affected_roads.append({
                    "name": road.get("name", "Unnamed road"),
                    "type": road_type,
                    "ref": road.get("ref", ""),
                    "action": action,
                    "distance_km": round(min_dist, 2),
                })

                                                            
        action_order = {"block": 0, "divert": 1, "monitor": 2}
        affected_roads.sort(key=lambda r: (action_order.get(r["action"], 3), r["distance_km"]))

                                        
        evacuation_priority = [v["name"] for v in affected_villages[:20]]          

        # Warnings about missing data
        warnings = []
        if not villages:
            warnings.append(
                "Village cache not built. Run 'python consequence/village_loader.py --build-cache'"
            )
        if not roads:
            warnings.append(
                "Road cache not built. Run 'python consequence/road_fetcher.py --build-cache'"
            )
        warnings.append(
            "Heuristic warning: Consequence engine uses point-radius circular proximity centered on the downstream gauge station. "
            "Places far upstream or downstream of the gauge along the river bank may have different actual risk levels."
        )

        return {
            "district": district_name,
            "river_name": river_name,
            "downstream_station": downstream_station,
            "alert_stage": alert_stage,
            "flood_probability": round(flood_probability, 4),
            "predicted_discharge_m3s": round(predicted_discharge, 1),
            "danger_discharge_m3s": danger_discharge,
            "discharge_ratio": round(discharge_ratio, 3),
            "inundation_radius_km": round(inundation_km, 2),
            "affected_villages": affected_villages[:50],             
            "affected_roads": affected_roads[:20],             
            "total_population_at_risk": total_population,
            "n_villages_affected": len(affected_villages),
            "n_roads_affected": len(affected_roads),
            "evacuation_priority": evacuation_priority,
            "warnings": warnings,
            "assessed_at": __import__("datetime").datetime.now().isoformat(),
        }