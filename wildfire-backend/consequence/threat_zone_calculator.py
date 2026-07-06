"""
threat_zone_calculator.py
-----------------------------
Projects a wind-driven threat cone from a high-risk grid cell (or active
fire hotspot) and identifies which villages and roads fall inside it.

Now uses real village data from village_loader.py (GeoNames) and real
road data from road_fetcher.py (OpenStreetMap) instead of the original
hand-built placeholder data that only covered 6 districts.

Depot/resource recommender has been removed - that data does not exist
publicly and fabricating it was dishonest.
"""
import sys
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

EARTH_RADIUS_KM = 6371.0
CONE_HALF_ANGLE_DEG = 40


def haversine_km(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlambda = math.radians(lon2 - lon1)
    x = math.sin(dlambda) * math.cos(phi2)
    y = math.cos(phi1)*math.sin(phi2) - math.sin(phi1)*math.cos(phi2)*math.cos(dlambda)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def angle_diff_deg(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def effective_rate_of_spread_kmh(risk_score_pct: float, wind_speed_kmh: float, slope_deg: float):
    base_ros_kmh = 0.15 + (risk_score_pct / 100) * 0.6
    wind_factor = 1 + (wind_speed_kmh / 60)
    slope_factor = 1 + (slope_deg / 35)
    return round(min(max(base_ros_kmh * wind_factor * slope_factor, 0.05), 6.0), 2)


def find_threatened_villages(source_lat: float, source_lon: float, district_name: str,
                              wind_direction_deg: float, ros_kmh: float, max_hours: float = 48):
    """Uses real GeoNames village data (via village_loader.py).
    Returns empty list gracefully if GeoNames IN.txt has not been downloaded yet."""
    from village_loader import get_villages_for_district
    villages = get_villages_for_district(district_name)

    max_radius_km = ros_kmh * max_hours
    threatened = []

    for v in villages:
        dist_km = haversine_km(source_lat, source_lon, v["lat"], v["lon"])
        if dist_km > max_radius_km or dist_km < 0.01:
            continue
        brg = bearing_deg(source_lat, source_lon, v["lat"], v["lon"])
        diff = angle_diff_deg(brg, wind_direction_deg)
        if diff > CONE_HALF_ANGLE_DEG:
            continue

        angle_penalty = 1 + (diff / CONE_HALF_ANGLE_DEG) * 0.3
        hours_to_impact = (dist_km / ros_kmh) * angle_penalty

        threatened.append({
            "village": v["name"],
            "population": v["population"],
            "distance_km": round(dist_km, 1),
            "bearing_from_fire_deg": round(brg, 0),
            "estimated_hours_to_impact": round(hours_to_impact, 1),
            "urgency": ("CRITICAL" if hours_to_impact < 6 else
                        "HIGH" if hours_to_impact < 18 else
                        "MODERATE" if hours_to_impact < 36 else "LOW")
        })

    threatened.sort(key=lambda x: x["estimated_hours_to_impact"])
    return threatened


def find_threatened_roads(source_lat: float, source_lon: float, district_name: str,
                           wind_direction_deg: float, ros_kmh: float, max_hours: float = 48):
    """Uses real OpenStreetMap road data (via road_fetcher.py).
    Returns empty list gracefully if OSM cache has not been built yet."""
    from road_fetcher import get_roads_for_district
    segments = get_roads_for_district(district_name)

    max_radius_km = ros_kmh * max_hours
    threatened = []

    for seg in segments:
        mid_lat = seg["mid_lat"]
        mid_lon = seg["mid_lon"]
        dist_km = haversine_km(source_lat, source_lon, mid_lat, mid_lon)
        if dist_km > max_radius_km:
            continue
        brg = bearing_deg(source_lat, source_lon, mid_lat, mid_lon)
        diff = angle_diff_deg(brg, wind_direction_deg)
        if diff > CONE_HALF_ANGLE_DEG:
            continue

        angle_penalty = 1 + (diff / CONE_HALF_ANGLE_DEG) * 0.3
        hours_to_impact = (dist_km / ros_kmh) * angle_penalty

        threatened.append({
            "road_name": seg["name"],
            "road_class": seg["road_class"],
            "distance_km": round(dist_km, 1),
            "estimated_hours_until_impassable": round(hours_to_impact, 1),
            "priority": ("BLOCK IMMEDIATELY" if hours_to_impact < 6 else
                         "PREPARE DIVERSION" if hours_to_impact < 18 else
                         "MONITOR")
        })

    threatened.sort(key=lambda x: x["estimated_hours_until_impassable"])
    return threatened


def generate_threat_cone_polygon(source_lat: float, source_lon: float,
                                  wind_direction_deg: float, max_radius_km: float, n_points: int = 12):
    points = [[source_lat, source_lon]]
    start_angle = wind_direction_deg - CONE_HALF_ANGLE_DEG
    end_angle = wind_direction_deg + CONE_HALF_ANGLE_DEG

    for i in range(n_points + 1):
        angle = start_angle + (end_angle - start_angle) * (i / n_points)
        angle_rad = math.radians(angle)
        dlat = (max_radius_km / EARTH_RADIUS_KM) * math.cos(angle_rad)
        dlon = (max_radius_km / EARTH_RADIUS_KM) * math.sin(angle_rad) / math.cos(math.radians(source_lat))
        points.append([source_lat + math.degrees(dlat), source_lon + math.degrees(dlon)])

    points.append([source_lat, source_lon])
    return points
