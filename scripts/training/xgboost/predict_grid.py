import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from features import sample_elevation, EARTH_RADIUS_KM


def predict_on_grid(df_day, clf, reg, grid_coords, n_neighbors_r, n_neighbors_c):
    station_coords = df_day[['Latitude', 'Longitude']].values
    station_precip = df_day['Precipitation'].values

    # -------------------------------------------------
    # CLASSIFICATION FEATURES
    # -------------------------------------------------
    nbrs_c = NearestNeighbors(
        n_neighbors=n_neighbors_c,
        metric='haversine'
    )
    nbrs_c.fit(np.radians(station_coords))

    dist_c, idx_c = nbrs_c.kneighbors(np.radians(grid_coords))
    dist_c_km = dist_c * EARTH_RADIUS_KM

    X_grid_c = pd.DataFrame()
    for i in range(n_neighbors_c):
        X_grid_c[f'z{i+1}'] = station_precip[idx_c[:, i]]
        X_grid_c[f'd{i+1}'] = dist_c_km[:, i]

    X_grid_c['elevation'] = sample_elevation(grid_coords)

    features_c = (
        [f'z{i}' for i in range(1, n_neighbors_c + 1)] +
        [f'd{i}' for i in range(1, n_neighbors_c + 1)] +
        ['elevation']
    )

    # Predict wet/dry probability
    proba = clf.predict_proba(X_grid_c[features_c])[:, 1]
    wet_mask = proba > 0.5

    # -------------------------------------------------
    # REGRESSION FEATURES
    # -------------------------------------------------
    nbrs_r = NearestNeighbors(
        n_neighbors=n_neighbors_r,
        metric='haversine'
    )
    nbrs_r.fit(np.radians(station_coords))

    dist_r, idx_r = nbrs_r.kneighbors(np.radians(grid_coords))
    dist_r_km = dist_r * EARTH_RADIUS_KM

    X_grid_r = pd.DataFrame()
    for i in range(n_neighbors_r):
        X_grid_r[f'z{i+1}'] = station_precip[idx_r[:, i]]
        X_grid_r[f'd{i+1}'] = dist_r_km[:, i]

    X_grid_r['elevation'] = sample_elevation(grid_coords)

    features_r = (
        [f'z{i}' for i in range(1, n_neighbors_r + 1)] +
        [f'd{i}' for i in range(1, n_neighbors_r + 1)] +
        ['elevation']
    )

    amount = reg.predict(X_grid_r[features_r])

    # -------------------------------------------------
    # Final precipitation
    # -------------------------------------------------
    pred = wet_mask.astype(int) * amount

    result = pd.DataFrame(
        grid_coords,
        columns=['Latitude', 'Longitude']
    )
    result['Predicted_Precip'] = pred

    return result

