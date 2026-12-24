# grid_generation.py
import numpy as np

def generate_grid(lat_min, lat_max, lon_min, lon_max, resolution):
    """Generate a high-resolution grid for interpolation."""
    print("Generating interpolation grid...")
    lats = np.arange(lat_min, lat_max + resolution, resolution)
    lons = np.arange(lon_min, lon_max + resolution, resolution)
    grid = np.array(np.meshgrid(lats, lons)).T.reshape(-1, 2)
    print("Interpolation grid generated.")
    return grid, lats, lons