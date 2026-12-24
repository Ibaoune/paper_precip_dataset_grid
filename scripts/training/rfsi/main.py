"""
XGBoost-based daily precipitation interpolation workflow.

This script performs daily spatial interpolation of precipitation over Morocco
using a two-stage XGBoost approach:

1. A classifier predicts wet/dry occurrence.
2. A regressor predicts precipitation amounts.
3. The final precipitation field is obtained by applying the wet/dry mask
   to the regression predictions.

For each day, the workflow:
- loads station observations,
- creates nearest-neighbor precipitation and distance features,
- includes elevation as an additional predictor,
- tunes XGBoost hyperparameters using predefined spatial folds,
- trains separate classification and regression models,
- predicts precipitation on a 0.1° grid over Morocco,
- stores the daily predictions,
- and saves the complete yearly product as a NetCDF file.

Input:
    data/generated/stations/ABH_cleaned.csv
    data/raw/Foldes/station_folds3.csv
    Morocco administrative boundary shapefile
    elevation DEM

Output:
    XG_<YEAR>.nc

How to run:
To process the complete 1979-2014 period, submit the SLURM job array
from the parent folder:

    sbatch scripts/training/rfsi/run_rfsi.sh

Each SLURM array task processes one year and generates the corresponding
yearly NetCDF file.
"""
import pandas as pd
import numpy as np
import xarray as xr
import geopandas as gpd
import os
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from features import create_features, generate_morocco_grid
from hyperparam_tuning import tune_hyperparameters
from predict_grid import predict_on_grid
from pathlib import Path
import sys




PROJECT_DIR = Path(__file__).resolve().parents[3]
OUTPUT_DIR = Path(os.environ.get("RF_OUTPUT_DIR", PROJECT_DIR / "data" / "generated" / "interpolation_output" / "rf_yearly"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


if len(sys.argv) > 1:
    YEAR = int(sys.argv[1])
else:
    raise ValueError("Please provide a year as a command-line argument, e.g., python main.py 1979")


print(f"Processing year: {YEAR}")

# Load data
df = pd.read_csv(PROJECT_DIR / "data" / "intermediate" / "stations" / "ABH_cleaned.csv")
df['Date'] = pd.to_datetime(df['Date'])

stations_to_remove = ["LARRACHE DPE","AFGHAL","OUJDA HAMRI","BOUARFA",
                      "SIDI MOKHEFI","TAGHZOUTE","NOUASSER","MARRAKECH1",
                      "AGADIR-MASSIRA","GUELMIM"]


df = df[~df["Station"].isin(stations_to_remove)]
df = df[df['Date'].dt.year == YEAR]

# Use predefined folds
df_folds = pd.read_csv(PROJECT_DIR / "data" / "raw" / "Foldes" / "station_folds3.csv")
df = df.merge(df_folds[["Station", "Fold"]],on="Station",how="left")


date_range = sorted(df['Date'].unique())

if len(df) == 0:
    raise ValueError(f"No station data found for year {YEAR}")

# Morocco boundary
regions_data = gpd.read_file(PROJECT_DIR / "data" / "raw" / "boundaries" / "DA_12Region_Shapefiles" / "DA_REGIONS_12R.shp")
morocco_boundary = regions_data.dissolve().to_crs(epsg=4326)

grid_gdf = generate_morocco_grid(21.0, 37.0, -17.0, 0.0, 0.1, morocco_boundary)
grid_coords = grid_gdf[['Latitude','Longitude']].values

all_results = []
N_NEIGHBORS_OPTIONS = [1,2,3,4,5,6,7]
THRESHOLD = 0.0



for date in tqdm(date_range, desc=f"Year {YEAR}"):
    df_day = df[df['Date'] == date].copy()
    df_day['is_wet'] = (df_day['Precipitation'] > THRESHOLD).astype(int)
    # -------------------------------
    # Tuning des hyperparamètres
    # -------------------------------
    # Classification
    clf_base = RandomForestClassifier(random_state=42)
    best_params_c, N_NEIGHBORS_c = tune_hyperparameters(
        df_day, 
        create_features, 
        target="is_wet", 
        date=date, 
        model=clf_base, 
        output_dir=OUTPUT_DIR, 
        n_neighbors_options=N_NEIGHBORS_OPTIONS
    )
    rf_params_c = {k: v for k, v in best_params_c.items() if k in ["n_estimators","max_features","min_samples_split","max_depth"]}

    # Regression
    reg_base = RandomForestRegressor(random_state=42)
    best_params_r, N_NEIGHBORS_r = tune_hyperparameters(
        df_day, 
        create_features, 
        target="Precipitation", 
        date=date, 
        model=reg_base, 
        output_dir=OUTPUT_DIR, 
        n_neighbors_options=N_NEIGHBORS_OPTIONS
    )
    rf_params_r = {k: v for k, v in best_params_r.items() if k in ["n_estimators","max_features","min_samples_split","max_depth"]}

    # -------------------------------
    # Créer les features avec le meilleur N_NEIGHBORS
    # -------------------------------
    rfsi_train_c = create_features(df_day.copy(), N_NEIGHBORS_c)
    features_c = [f'z{i}' for i in range(1, N_NEIGHBORS_c + 1)] + \
                 [f'd{i}' for i in range(1, N_NEIGHBORS_c + 1)] + ['elevation']

    rfsi_train_r = create_features(df_day.copy(), N_NEIGHBORS_r)
    features_r = [f'z{i}' for i in range(1, N_NEIGHBORS_r + 1)] + \
                 [f'd{i}' for i in range(1, N_NEIGHBORS_r + 1)] + ['elevation']

    # -------------------------------
    # Préparer les données pour classification et regression
    # -------------------------------
    Xc = rfsi_train_c[features_c]
    y_class = rfsi_train_c['is_wet']
    wet_mask = y_class == 1

    # Cas où il n'y a pas de pluie
    if wet_mask.sum() == 0:
        dummy = grid_gdf.copy()
        dummy['Predicted_Precip'] = 0.0
        dummy['Date'] = date
        all_results.append(dummy)
        continue

    Xr = rfsi_train_r[features_r]
    y_reg = rfsi_train_r['Precipitation']

    # -------------------------------
    # Entraîner les modèles
    # -------------------------------
    clf = RandomForestClassifier(random_state=42, **rf_params_c)
    clf.fit(Xc, y_class)

    reg = RandomForestRegressor(random_state=42, **rf_params_r)
    reg.fit(Xr, y_reg)

    # -------------------------------
    # Prédiction sur la grille
    # -------------------------------
    grid_result = predict_on_grid(df_day, clf, reg, grid_coords, N_NEIGHBORS_r, N_NEIGHBORS_c)
    grid_result['Date'] = date
    all_results.append(grid_result)




# -----------------------------
# Save yearly output
# -----------------------------
results = pd.concat(all_results, ignore_index=True)
results['Date'] = pd.to_datetime(results['Date'])

latitudes = np.sort(results['Latitude'].unique())
longitudes = np.sort(results['Longitude'].unique())
dates = np.sort(results['Date'].unique())

lat_idx = pd.Series(np.arange(len(latitudes)), index=latitudes)
lon_idx = pd.Series(np.arange(len(longitudes)), index=longitudes)
date_idx = pd.Series(np.arange(len(dates)), index=dates)

i = results['Latitude'].map(lat_idx).values
j = results['Longitude'].map(lon_idx).values
t = results['Date'].map(date_idx).values
v = results['Predicted_Precip'].values

arr = np.full((len(dates), len(latitudes), len(longitudes)), np.nan)
arr[t,i,j] = v

ds = xr.Dataset(
    {"precip": (["time","lat","lon"], arr)},
    coords={"time": dates, "lat": latitudes, "lon": longitudes}
)

output_path = OUTPUT_DIR / f"RFSI_{YEAR}.nc"
ds.to_netcdf(output_path)
print(f"Saved file: {output_path}")

