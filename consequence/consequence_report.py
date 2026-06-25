"""
consequence_report.py
-------------------------
Combines threat_zone_calculator (villages + roads) into one complete
operational intelligence report for a high-risk grid cell or active fire.

REMOVED: resource_recommender / depot locations. This data does not exist
in any public dataset and fabricating fire truck depot locations would be
dishonest. The consequence report now covers what we can actually verify:
which villages are threatened, when they'll be hit, and which roads close.

DATA QUALITY NOTE:
- Villages: real GeoNames data if IN.txt has been downloaded and cached
  (run: python consequence/village_loader.py --build-cache)
  Falls back to empty list gracefully if not yet available.
- Roads: real OpenStreetMap data if cache has been built
  (run: python consequence/road_fetcher.py --all-districts)
  Falls back to empty list gracefully if not yet available.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from threat_zone_calculator import (
    find_threatened_villages, find_threatened_roads,
    effective_rate_of_spread_kmh, generate_threat_cone_polygon
)


def generate_consequence_report(source_lat: float, source_lon: float, district_name: str,
                                 risk_score_pct: float, risk_level: str,
                                 wind_speed_kmh: float, wind_direction_deg: float, slope_deg: float):
    """Returns the full operational consequence report for a high-risk location:
    threatened villages with ETA, threatened roads with closure timing,
    and the threat cone polygon for map rendering."""
    ros_kmh = effective_rate_of_spread_kmh(risk_score_pct, wind_speed_kmh, slope_deg)

    villages = find_threatened_villages(
        source_lat, source_lon, district_name, wind_direction_deg, ros_kmh
    )
    roads = find_threatened_roads(
        source_lat, source_lon, district_name, wind_direction_deg, ros_kmh
    )
    cone_polygon = generate_threat_cone_polygon(
        source_lat, source_lon, wind_direction_deg, max_radius_km=ros_kmh * 48
    )

    total_population_at_risk = sum(v["population"] for v in villages)
    most_urgent_village = villages[0] if villages else None
    most_urgent_road = roads[0] if roads else None

    return {
        "source_location": {"lat": source_lat, "lon": source_lon},
        "district": district_name,
        "risk_level": risk_level,
        "risk_score_pct": risk_score_pct,
        "effective_rate_of_spread_kmh": ros_kmh,
        "threatened_villages": villages,
        "threatened_roads": roads,
        "threat_cone_polygon": cone_polygon,
        "data_sources": {
            "villages": "GeoNames (real data if cached, empty if IN.txt not downloaded)",
            "roads": "OpenStreetMap (real data if cached, empty if road_fetcher not run)",
            "resource_recommendations": "REMOVED - no reliable public data source exists for fire truck depot locations"
        },
        "summary": {
            "villages_threatened": len(villages),
            "total_population_at_risk": total_population_at_risk,
            "roads_threatened": len(roads),
            "most_urgent_village": most_urgent_village["village"] if most_urgent_village else None,
            "most_urgent_village_eta_hours": most_urgent_village["estimated_hours_to_impact"] if most_urgent_village else None,
            "most_urgent_road": most_urgent_road["road_name"] if most_urgent_road else None
        }
    }
