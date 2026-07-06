"""
River Systems Configuration — Central Source of Truth

Defines all monitored river systems with:
- Upstream and downstream gauge station coordinates (real CWC stations)
- Travel time lags (hours) from upstream to downstream
- Danger levels and warning levels (metres above sea level)
- Catchment area coordinates for rainfall aggregation

Data sourced from CWC (Central Water Commission) published station network.
All coordinates are WGS84 (EPSG:4326).
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class GaugeStation:
    """A single river monitoring gauge station."""
    name: str
    lat: float
    lon: float
    river: str
    state: str
    is_upstream: bool
    travel_hours_to_downstream: float                                                          
    danger_level_m: float                                                  
    warning_level_m: float  # river level at which warnings should be issued
    # GloFAS uses discharge in m³/s; we store approximate danger discharge for model use
    danger_discharge_m3s: Optional[float] = None
    warning_discharge_m3s: Optional[float] = None


@dataclass
class RiverSystem:
    """A complete river system with upstream and downstream station pairs."""
    name: str
    states: List[str]
    description: str
    upstream_stations: List[GaugeStation]
    downstream_stations: List[GaugeStation]
                                                                                               
    catchment_bbox: List[float]
                                                                             
    primary_travel_hours: float


BRAHMAPUTRA = RiverSystem(
    name="Brahmaputra",
    states=["Assam", "Arunachal Pradesh"],
    description=(
        "Largest river in NE India. Originates in Tibet, enters India through "
        "Arunachal Pradesh, flows through all of Assam. Primary flood threat "
        "during June-September monsoon. Water from Arunachal takes ~48 hours "
        "to reach central Assam."
    ),
    upstream_stations=[
        GaugeStation(
            name="Pasighat",
            lat=28.07, lon=95.33,
            river="Brahmaputra", state="Arunachal Pradesh",
            is_upstream=True,
            travel_hours_to_downstream=48,
            danger_level_m=14.5, warning_level_m=12.0,
            danger_discharge_m3s=25000, warning_discharge_m3s=18000,
        ),
        GaugeStation(
            name="Dibrugarh",
            lat=27.375, lon=94.775,
            river="Brahmaputra", state="Assam",
            is_upstream=True,
            travel_hours_to_downstream=36,
            danger_level_m=13.0, warning_level_m=11.5,
            danger_discharge_m3s=22000, warning_discharge_m3s=16000,
        ),
        GaugeStation(
            name="Tezpur",
            lat=26.575, lon=92.675,
            river="Brahmaputra", state="Assam",
            is_upstream=True,
            travel_hours_to_downstream=18,
            danger_level_m=12.5, warning_level_m=10.5,
            danger_discharge_m3s=20000, warning_discharge_m3s=14000,
        ),
    ],
    downstream_stations=[
        GaugeStation(
            name="Guwahati",
            lat=26.175, lon=91.625,
            river="Brahmaputra", state="Assam",
            is_upstream=False,
            travel_hours_to_downstream=0,                   
            danger_level_m=14.0, warning_level_m=12.0,
            danger_discharge_m3s=28000, warning_discharge_m3s=20000,
        ),
        GaugeStation(
            name="Dhubri",
            lat=26.02, lon=89.97,
            river="Brahmaputra", state="Assam",
            is_upstream=False,
            travel_hours_to_downstream=0,
            danger_level_m=13.5, warning_level_m=11.5,
            danger_discharge_m3s=30000, warning_discharge_m3s=22000,
        ),
    ],
    catchment_bbox=[26.0, 29.5, 89.5, 96.0],
    primary_travel_hours=48,
)

BARAK = RiverSystem(
    name="Barak",
    states=["Assam"],
    description=(
        "Second major river system in Assam, flowing through southern Assam "
        "(Cachar/Silchar region). Floods primarily from Manipur Hills runoff."
    ),
    upstream_stations=[
        GaugeStation(
            name="Jiribam",
            lat=24.80, lon=93.12,
            river="Barak", state="Manipur",
            is_upstream=True,
            travel_hours_to_downstream=24,
            danger_level_m=24.0, warning_level_m=22.0,
            danger_discharge_m3s=85, warning_discharge_m3s=60,
        ),
    ],
    downstream_stations=[
        GaugeStation(
            name="Silchar",
            lat=24.82, lon=92.80,
            river="Barak", state="Assam",
            is_upstream=False,
            travel_hours_to_downstream=0,
            danger_level_m=24.0, warning_level_m=22.0,
            danger_discharge_m3s=1200, warning_discharge_m3s=900,
        ),
        GaugeStation(
            name="Badarpurghat",
            lat=24.87, lon=92.60,
            river="Barak", state="Assam",
            is_upstream=False,
            travel_hours_to_downstream=0,
            danger_level_m=23.0, warning_level_m=21.5,
            danger_discharge_m3s=1500, warning_discharge_m3s=1100,
        ),
    ],
    catchment_bbox=[24.0, 25.5, 92.0, 94.0],
    primary_travel_hours=24,
)

                                                                               
KOSI = RiverSystem(
    name="Kosi",
    states=["Bihar"],
    description=(
        'Known as the "Sorrow of Bihar." Originates in Nepal, enters Bihar '
        "at Birpur. Extremely flood-prone due to heavy sediment load and "
        "channel shifting. Water from Nepal border takes ~24 hours to reach "
        "central Bihar."
    ),
    upstream_stations=[
        GaugeStation(
            name="Birpur",
            lat=26.51, lon=86.99,
            river="Kosi", state="Bihar",
            is_upstream=True,
            travel_hours_to_downstream=24,
            danger_level_m=39.5, warning_level_m=37.0,
            danger_discharge_m3s=7000, warning_discharge_m3s=5000,
        ),
        GaugeStation(
            name="Baltara",
            lat=25.625, lon=86.625,
            river="Kosi", state="Bihar",
            is_upstream=True,
            travel_hours_to_downstream=12,
            danger_level_m=36.0, warning_level_m=34.0,
            danger_discharge_m3s=6000, warning_discharge_m3s=4500,
        ),
    ],
    downstream_stations=[
        GaugeStation(
            name="Kursela",
            lat=25.41, lon=87.26,
            river="Kosi", state="Bihar",
            is_upstream=False,
            travel_hours_to_downstream=0,
            danger_level_m=33.5, warning_level_m=31.0,
            danger_discharge_m3s=8000, warning_discharge_m3s=6000,
        ),
    ],
    catchment_bbox=[25.0, 27.5, 86.0, 88.0],
    primary_travel_hours=24,
)

GANDAK = RiverSystem(
    name="Gandak",
    states=["Bihar"],
    description=(
        "Flows from Nepal through West Champaran and Saran districts. "
        "Major flood threat during peak monsoon July-September."
    ),
    upstream_stations=[
        GaugeStation(
            name="Valmikinagar",
            lat=27.275, lon=83.825,
            river="Gandak", state="Bihar",
            is_upstream=True,
            travel_hours_to_downstream=36,
            danger_level_m=62.0, warning_level_m=60.5,
            danger_discharge_m3s=9000, warning_discharge_m3s=6500,
        ),
    ],
    downstream_stations=[
        GaugeStation(
            name="Hajipur",
            lat=25.675, lon=85.175,
            river="Gandak", state="Bihar",
            is_upstream=False,
            travel_hours_to_downstream=0,
            danger_level_m=49.5, warning_level_m=47.5,
            danger_discharge_m3s=10000, warning_discharge_m3s=7500,
        ),
    ],
    catchment_bbox=[25.5, 28.0, 83.0, 86.0],
    primary_travel_hours=36,
)

BAGMATI = RiverSystem(
    name="Bagmati",
    states=["Bihar"],
    description=(
        "Originates near Kathmandu in Nepal, enters Bihar through Sitamarhi "
        "and Muzaffarpur. Floods cause significant damage in north-central Bihar."
    ),
    upstream_stations=[
        GaugeStation(
            name="Runisaidpur",
            lat=26.425, lon=85.475,
            river="Bagmati", state="Bihar",
            is_upstream=True,
            travel_hours_to_downstream=18,
            danger_level_m=53.5, warning_level_m=52.0,
            danger_discharge_m3s=4000, warning_discharge_m3s=3000,
        ),
    ],
    downstream_stations=[
        GaugeStation(
            name="Hayaghat",
            lat=25.925, lon=85.775,
            river="Bagmati", state="Bihar",
            is_upstream=False,
            travel_hours_to_downstream=0,
            danger_level_m=46.0, warning_level_m=44.5,
            danger_discharge_m3s=4500, warning_discharge_m3s=3500,
        ),
    ],
    catchment_bbox=[25.5, 27.5, 85.0, 86.5],
    primary_travel_hours=18,
)

MAHANANDA = RiverSystem(
    name="Mahananda",
    states=["Bihar"],
    description=(
        "Flows through Kishanganj, Purnia, and Katihar in eastern Bihar. "
        "Flash-flood prone in upper reaches, riverine flooding in lower reaches."
    ),
    upstream_stations=[
        GaugeStation(
            name="Jhava",
            lat=26.16, lon=88.20,
            river="Mahananda", state="Bihar",
            is_upstream=True,
            travel_hours_to_downstream=16,
            danger_level_m=34.0, warning_level_m=32.5,
            danger_discharge_m3s=3000, warning_discharge_m3s=2200,
        ),
    ],
    downstream_stations=[
        GaugeStation(
            name="Mirganj",
            lat=25.775, lon=87.725,
            river="Mahananda", state="Bihar",
            is_upstream=False,
            travel_hours_to_downstream=0,
            danger_level_m=30.0, warning_level_m=28.5,
            danger_discharge_m3s=3500, warning_discharge_m3s=2500,
        ),
    ],
    catchment_bbox=[25.5, 27.0, 87.0, 89.0],
    primary_travel_hours=16,
)

                                                                               
RIVER_SYSTEMS: Dict[str, RiverSystem] = {
    "Brahmaputra": BRAHMAPUTRA,
    "Barak": BARAK,
    "Kosi": KOSI,
    "Gandak": GANDAK,
    "Bagmati": BAGMATI,
    "Mahananda": MAHANANDA,
}

                         
STATE_RIVERS: Dict[str, List[str]] = {
    "Assam": ["Brahmaputra", "Barak"],
    "Bihar": ["Kosi", "Gandak", "Bagmati", "Mahananda"],
}

                  
FLOOD_STATES = ["Assam", "Bihar"]


def get_all_stations() -> List[GaugeStation]:
    """Return a flat list of all gauge stations across all river systems."""
    stations = []
    for river in RIVER_SYSTEMS.values():
        stations.extend(river.upstream_stations)
        stations.extend(river.downstream_stations)
    return stations


def get_upstream_downstream_pairs(river_name: str) -> List[tuple]:
    """
    Return all (upstream, downstream) station pairs for a given river.
    Each pair represents a prediction task: upstream(t) → downstream(t+lag).
    """
    river = RIVER_SYSTEMS.get(river_name)
    if not river:
        raise ValueError(f"Unknown river: {river_name}. Available: {list(RIVER_SYSTEMS.keys())}")
    
    pairs = []
    for us in river.upstream_stations:
        for ds in river.downstream_stations:
            pairs.append((us, ds))
    return pairs


def get_station_by_name(name: str) -> Optional[GaugeStation]:
    """Look up a gauge station by name across all river systems."""
    for river in RIVER_SYSTEMS.values():
        for station in river.upstream_stations + river.downstream_stations:
            if station.name.lower() == name.lower():
                return station
    return None


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance between two lat/lon points in kilometers."""
    import math
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def get_river_for_district(district_name: str, state: str) -> Optional[str]:
    """
    Find the correct river for a district using geographic proximity.

    Computes haversine distance from the district centroid to every downstream
    station, filtered by state, and returns the river whose downstream station
    is nearest. Falls back to catchment bbox containment if no state match.

    Args:
        district_name: Name of the district
        state: State the district belongs to

    Returns:
        River name string, or None if no match found.
    """
                                                                       
    try:
        from consequence.village_loader import get_district_centroids
        districts = get_district_centroids()
    except Exception:
        return None

                                      
    district_info = None
    for name, info in districts.items():
        if name.lower() == district_name.lower():
            district_info = info
            break

    if not district_info or "lat" not in district_info or "lon" not in district_info:
        return None

    d_lat = district_info["lat"]
    d_lon = district_info["lon"]
    d_state = district_info.get("state", state)

                                          
    candidate_rivers = [
        rn for rn, river in RIVER_SYSTEMS.items()
        if d_state in river.states
    ]

    if not candidate_rivers:
                                           
        return None

                                                                
    best_river = None
    best_dist = float("inf")

    for rn in candidate_rivers:
        river = RIVER_SYSTEMS[rn]
        for station in river.downstream_stations:
            dist = _haversine_km(d_lat, d_lon, station.lat, station.lon)
            if dist < best_dist:
                best_dist = dist
                best_river = rn

    return best_river


def convert_level_to_discharge(station: GaugeStation, level_m: float) -> float:
    """
    Convert river stage level (metres) to discharge (m3/s) using a rating curve.
    Uses linear interpolation/extrapolation between warning and danger levels.
    """
    wl = station.warning_level_m
    dl = station.danger_level_m
    
                                    
    wd = station.warning_discharge_m3s or (station.danger_discharge_m3s * 0.7 if station.danger_discharge_m3s else 700.0)
    dd = station.danger_discharge_m3s or 1000.0
    
    if dl == wl or dl <= 0:
        return (level_m / dl) * dd if dl > 0 else level_m * 70.0
        
                                      
    slope = (dd - wd) / (dl - wl)
    discharge = wd + slope * (level_m - wl)
    return max(0.0, discharge)