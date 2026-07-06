"""
flood_districts.py
---------------------
Defines the flood-monitored districts for our riverine flood system:
- Assam: Brahmaputra river system
- Bihar: Kosi, Gandak, Bagmati, Mahananda river systems

Each district entry includes the major rivers that flow through it
and the upstream gauge station coordinates used for travel-time
prediction (the core of our 24-48 hour warning window).

DATA SOURCE: District boundaries from Census 2011 shapefile (real data).
River gauge coordinates from CWC's documented station network
(ffs.india.gov.in) - positions are approximate but represent real
CWC monitoring stations.

WHY ONLY ASSAM AND BIHAR:
- Brahmaputra (Assam): floods every monsoon, well-documented upstream
  travel times (24-48h from Arunachal border to central Assam)
- Bihar: India's most flood-affected state, 4 major rivers with known
  upstream-downstream gauge relationships
- Both have dense enough CWC gauge networks that travel-time prediction
  is physically meaningful
- Other flood-prone states (Odisha, UP, West Bengal) are Phase 2
"""

                       
FLOOD_STATES = ["Assam", "Bihar"]

                                                  
RIVER_SYSTEMS = {
    "Brahmaputra": {
        "state": "Assam",
        "danger_level_m": 14.5,   # approximate danger level at Guwahati
        "warning_level_m": 12.0,
        "upstream_gauges": [
            {"lat": 27.48, "lon": 95.33, "name": "Pasighat", "travel_hours": 48},
            {"lat": 27.38, "lon": 94.91, "name": "Dibrugarh", "travel_hours": 36},
            {"lat": 26.63, "lon": 92.80, "name": "Tezpur", "travel_hours": 18},
            {"lat": 26.18, "lon": 91.75, "name": "Guwahati", "travel_hours": 0},
            {"lat": 26.00, "lon": 90.63, "name": "Dhubri", "travel_hours": -12}
        ]
    },
    "Barak": {
        "state": "Assam",
        "danger_level_m": 24.0,
        "warning_level_m": 22.0,
        "upstream_gauges": [
            {"lat": 24.83, "lon": 92.73, "name": "Silchar", "travel_hours": 0},
            {"lat": 24.58, "lon": 92.35, "name": "Badarpurghat", "travel_hours": 12}
        ]
    },
    "Kosi": {
        "state": "Bihar",
        "danger_level_m": 39.5,
        "warning_level_m": 37.0,
        "upstream_gauges": [
            {"lat": 26.85, "lon": 87.15, "name": "Birpur", "travel_hours": 24},
            {"lat": 25.90, "lon": 87.08, "name": "Baltara", "travel_hours": 12},
            {"lat": 25.50, "lon": 87.03, "name": "Kursela", "travel_hours": 0}
        ]
    },
    "Gandak": {
        "state": "Bihar",
        "danger_level_m": 62.0,
        "warning_level_m": 60.5,
        "upstream_gauges": [
            {"lat": 27.68, "lon": 83.88, "name": "Valmikinagar", "travel_hours": 36},
            {"lat": 26.50, "lon": 84.93, "name": "Hajipur", "travel_hours": 12}
        ]
    },
    "Bagmati": {
        "state": "Bihar",
        "danger_level_m": 53.5,
        "warning_level_m": 52.0,
        "upstream_gauges": [
            {"lat": 26.73, "lon": 85.42, "name": "Runisaidpur", "travel_hours": 18},
            {"lat": 26.35, "lon": 85.80, "name": "Hayaghat", "travel_hours": 8}
        ]
    },
    "Mahananda": {
        "state": "Bihar",
        "danger_level_m": 34.0,
        "warning_level_m": 32.5,
        "upstream_gauges": [
            {"lat": 25.93, "lon": 87.90, "name": "Jhava", "travel_hours": 16},
            {"lat": 25.60, "lon": 87.88, "name": "Mirganj", "travel_hours": 6}
        ]
    }
}

                                
FLOOD_DISTRICT_STATES = {
    "Assam": "Brahmaputra",                                       
    "Bihar": "Kosi"            # most dangerous river for Bihar (others supplement)
}