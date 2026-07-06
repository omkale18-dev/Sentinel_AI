"""
grid_generator.py
--------------------
Tessellates each monitored district's boundary polygon into H3 hexagonal
grid cells at resolution 7 (~5km edge length, matching our architecture spec).

Uses H3 v4 API (polygon_to_cells / cell_to_boundary / cell_to_latlng).
"""
import h3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from district_boundaries import DISTRICT_BOUNDARIES

H3_RESOLUTION = 7  # ~5km edge length per our architecture spec


def generate_district_grid(district_name: str, resolution: int = H3_RESOLUTION):
    """Returns list of H3 cell indices covering the named district."""
    district = DISTRICT_BOUNDARIES[district_name]
    # H3 v4 expects a LatLngPoly built from (lat, lon) tuples
    coords_latlng = [(lat, lon) for lon, lat in district["polygon"]]
    poly = h3.LatLngPoly(coords_latlng)
    cells = h3.h3shape_to_cells(poly, resolution)
    return list(cells)


def generate_all_district_grids(resolution: int = H3_RESOLUTION):
    """Returns {district_name: [h3_index, ...]} for all monitored districts."""
    all_grids = {}
    for district_name in DISTRICT_BOUNDARIES:
        cells = generate_district_grid(district_name, resolution)
        all_grids[district_name] = cells
    return all_grids


def cell_to_polygon_coords(h3_index: str):
    """Returns the hexagon boundary as a list of [lat, lon] pairs, for
    rendering on a Leaflet map as a polygon overlay."""
    boundary = h3.cell_to_boundary(h3_index)  # returns (lat, lon) tuples
    return [[lat, lon] for lat, lon in boundary]


def cell_centroid(h3_index: str):
    lat, lon = h3.cell_to_latlng(h3_index)
    return lat, lon


if __name__ == "__main__":
    grids = generate_all_district_grids()
    total = 0
    for district, cells in grids.items():
        print(f"{district}: {len(cells)} hexagons (~{len(cells) * 25:.0f} km^2 covered at res 7)")
        total += len(cells)
    print(f"\nTotal grid cells across all 6 districts: {total}")
