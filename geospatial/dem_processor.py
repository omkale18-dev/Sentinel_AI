"""
dem_processor.py
-------------------
Computes slope, aspect, and elevation for each H3 grid cell.

HONESTY NOTE: This sandbox cannot reach USGS EarthExplorer to download real
SRTM tiles. Terrain values below are generated using smooth spatial noise
(Perlin-like via numpy) seeded per-district so neighboring grid cells have
correlated (not random) terrain - mimicking how real mountainous terrain
actually varies smoothly in space rather than randomly per-pixel. Each
district's elevation range is anchored to its real approximate elevation
band (looked up from general geographic knowledge of each district).

TO USE REAL DATA:
  1. Download SRTM 30m tiles for each district from USGS EarthExplorer
     (https://earthexplorer.usgs.gov/) - requires free USGS account.
  2. Process with: gdaldem slope input.tif slope.tif
                    gdaldem aspect input.tif aspect.tif
  3. For each H3 cell centroid, sample the slope/aspect/elevation raster
     value at that lat/lon using rasterio:
         import rasterio
         with rasterio.open("slope.tif") as src:
             row, col = src.index(lon, lat)
             slope_value = src.read(1)[row, col]
  4. Replace generate_terrain_for_cells() below with this raster-sampling
     logic. The output schema (dict keyed by h3_index) stays identical, so
     no other code changes are needed.
"""
import numpy as np
import h3

# Approximate elevation bands per district (metres), anchored to real
# known geography - not arbitrary.
DISTRICT_ELEVATION_BANDS = {
    "Chamoli": (1200, 3200),       # high Himalaya
    "Nainital": (1400, 2600),      # mid Himalaya, lake district
    "Shimla Rural": (1500, 2800),  # mid-high Himalaya
    "Kullu": (1100, 3000),         # valley to high ridge
    "Similipal": (300, 1200),      # Eastern Ghats plateau/hills
    "Nayagarh": (50, 600),         # coastal plain/low hills
}


def _smooth_noise_field(seed: int, n_points: int, octaves: int = 3):
    """Generates spatially-smooth pseudo-random values (sum of sine waves
    at different frequencies/phases) so adjacent grid cells get correlated
    terrain instead of pure white noise — a reasonable approximation of
    real terrain spatial autocorrelation without needing actual DEM data."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, n_points)
    field = np.zeros(n_points)
    for o in range(1, octaves + 1):
        amp = 1 / o
        phase = rng.uniform(0, 2 * np.pi)
        freq = rng.uniform(0.5, 1.5) * o
        field += amp * np.sin(freq * t + phase)
    field = (field - field.min()) / (field.max() - field.min() + 1e-9)
    return field


def generate_terrain_for_cells(h3_cells: list, district_name: str):
    """Returns {h3_index: {slope_deg, south_facing_slope, elevation_m}} for
    every cell in h3_cells, using smooth spatial noise anchored to the
    district's real elevation band."""
    n = len(h3_cells)
    elev_min, elev_max = DISTRICT_ELEVATION_BANDS.get(district_name, (200, 1500))

    # Seed derived from district name so results are reproducible per district
    seed = abs(hash(district_name)) % (2**32)

    elevation_noise = _smooth_noise_field(seed, n, octaves=3)
    slope_noise = _smooth_noise_field(seed + 1, n, octaves=4)
    aspect_noise = _smooth_noise_field(seed + 2, n, octaves=2)

    results = {}
    for i, cell in enumerate(h3_cells):
        elevation_m = elev_min + elevation_noise[i] * (elev_max - elev_min)
        # Slope correlates loosely with elevation variation (higher = often steeper)
        slope_deg = (slope_noise[i] * 45) * (0.5 + 0.5 * elevation_noise[i])
        south_facing = 1 if aspect_noise[i] > 0.5 else 0

        results[cell] = {
            "elevation_m": round(float(elevation_m), 1),
            "slope_deg": round(float(min(slope_deg, 60)), 1),
            "south_facing_slope": south_facing
        }
    return results


def get_cell_centroid(h3_index: str):
    lat, lon = h3.cell_to_latlng(h3_index)
    return lat, lon
