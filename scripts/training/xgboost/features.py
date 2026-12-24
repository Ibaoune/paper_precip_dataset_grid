from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
import rasterio

EARTH_RADIUS_KM = 6371

# Load DEM once globally
PROJECT_DIR = Path(__file__).resolve().parents[3]
dem_src = rasterio.open(PROJECT_DIR / "data" / "raw" / "elevation" / "elevation.tif")

def sample_elevation(coords):
    points = [(lon, lat) for lat, lon in coords]
    elevations = list(dem_src.sample(points))
    return np.array(elevations).flatten()

def create_features(df_day, n_neighbors, threshold=0.0):
    coords = df_day[['Latitude', 'Longitude']].values
    precip = df_day['Precipitation'].values
    df_day['elevation'] = sample_elevation(coords)

    nbrs = NearestNeighbors(n_neighbors=n_neighbors+1, metric='haversine')
    nbrs.fit(np.radians(coords))
    distances, indices = nbrs.kneighbors(np.radians(coords))

    for i in range(1, n_neighbors+1):
        df_day[f'z{i}'] = precip[indices[:, i]]
        df_day[f'd{i}'] = distances[:, i] * EARTH_RADIUS_KM

    df_day['is_wet'] = (df_day['Precipitation'] > threshold).astype(int)
    return df_day

def generate_morocco_grid(lat_min, lat_max, lon_min, lon_max, res, mask):
    import geopandas as gpd
    lats = np.arange(lat_min, lat_max+res, res)
    lons = np.arange(lon_min, lon_max+res, res)
    mesh = np.array(np.meshgrid(lats, lons)).T.reshape(-1, 2)
    grid_df = pd.DataFrame(mesh, columns=['Latitude', 'Longitude'])
    grid_gdf = gpd.GeoDataFrame(
        grid_df,
        geometry=gpd.points_from_xy(grid_df['Longitude'], grid_df['Latitude']),
        crs="EPSG:4326"
    )
    return grid_gdf[grid_gdf.geometry.within(mask.geometry.iloc[0])]

