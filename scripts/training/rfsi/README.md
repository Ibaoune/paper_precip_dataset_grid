# Random Forest interpolation workflow

Random Forest (RF) was implemented as a machine-learning interpolation approach based on ensemble learning. RF combines multiple decision trees trained on bootstrap samples and introduces random feature selection at each split to reduce correlation among trees and improve generalization. In this study, RF was used within a two-stage framework in which precipitation occurrence and precipitation amount were modeled separately.

For each prediction location, spatial information was derived from the nearest observation stations. The predictors consisted of precipitation values from the neighboring stations, the corresponding distances to the prediction point, and local elevation extracted from a Digital Elevation Model (DEM). Latitude and longitude were used to identify neighboring stations and compute haversine distances, but were not included directly as model predictors.

A classification model was first trained to estimate the probability of precipitation occurrence, while a regression model was trained to estimate precipitation amount using all available station observations, including zero precipitation values. During prediction, the occurrence probability was converted into a binary wet/dry mask using a threshold of 0.5. The final precipitation estimate was obtained by multiplying this binary mask by the precipitation amount predicted by the regression model.

The number of nearest neighboring stations and the RF hyperparameters were optimized through cross-validation. Classification and regression were tuned independently and could therefore select different optimal numbers of neighboring stations.

This directory contains the implementation of the RF interpolation workflow.

## Files

```text
scripts/training/rf/
├── main.py
├── features.py
├── hyperparam_tuning.py
├── predict_grid.py
├── run_rfsi.sh
└── README.md
```

## `main.py`

### Purpose

`main.py` controls the complete daily Random Forest interpolation workflow for a specified year.

For each day, the script:

1. prepares the daily station observations;
2. defines precipitation occurrence;
3. tunes the classification model;
4. tunes the regression model;
5. constructs the optimal spatial predictors;
6. trains the final classifier and regressor;
7. predicts precipitation over the 0.1° Morocco grid;
8. stores the resulting daily fields;
9. writes the yearly output to NetCDF.

The year to process is supplied as a command-line argument.

For example:

```bash
python main.py 1979
```

---

## Inputs

The main station dataset is:

```text
data/intermediate/stations/ABH_cleaned.csv
```

The dataset contains:

```text
Station
Date
Latitude
Longitude
Precipitation
```

The date column is converted to a datetime representation before processing.

Ten stations reserved for validation are excluded from model training:

```text
LARRACHE DPE
AFGHAL
OUJDA HAMRI
BOUARFA
SIDI MOKHEFI
TAGHZOUTE
NOUASSER
MARRAKECH1
AGADIR-MASSIRA
GUELMIM
```

The script then retains only observations corresponding to the year supplied to `main.py`.

### Cross-validation folds

Predefined station folds are read from:

```text
data/raw/Foldes/station_folds3.csv
```

The fold assignment is merged with the station observations through the station identifier.

These predefined folds are subsequently used during hyperparameter tuning.

---

## Spatial grid

Predictions are generated over a regular grid covering:

```text
Latitude:   21°N to 37°N
Longitude:  17°W to 0°
Resolution: 0.1°
```

The grid is restricted to locations falling inside the Morocco boundary.

The Morocco boundary is read from:

```text
data/raw/boundaries/DA_12Region_Shapefiles/DA_REGIONS_12R.shp
```

and transformed to EPSG:4326 before the grid is generated.

---

## Feature construction

Feature construction is implemented in:

```text
features.py
```

The RF models do not use latitude and longitude directly as predictors.

Instead, latitude and longitude are used to:

1. identify neighboring stations;
2. calculate distances between observations;
3. extract local elevation.

The actual predictors supplied to the RF models are:

```text
z1, z2, ..., zk
d1, d2, ..., dk
elevation
```

where:

```text
zi = precipitation observed at neighboring station i
di = distance to neighboring station i
```

The number of neighboring stations is represented by `k`.

### Nearest neighbors

Nearest neighbors are identified using the haversine distance.

Station coordinates are first converted from degrees to radians and then supplied to `NearestNeighbors` with:

```text
metric = haversine
```

The returned angular distances are converted to kilometres using an Earth radius of:

```text
6371 km
```

During training, the observation itself is initially returned as the closest neighbor and is therefore excluded. The predictors are constructed from the following nearest stations instead.

### Elevation

Elevation is obtained from:

```text
data/raw/elevation/elevation.tif
```

The DEM is sampled at each station or grid-point location and the resulting elevation value is added as an explanatory variable.

---

## Daily interpolation procedure

Interpolation is performed independently for each day in the selected year.

For each date, the station observations corresponding to that day are extracted.

A binary precipitation-occurrence variable is then created:

```text
Precipitation > 0  → 1 → wet
Precipitation = 0  → 0 → dry
```

This variable is stored as:

```text
is_wet
```

The classification and regression models are subsequently tuned and trained separately.

---

## 1. Precipitation-occurrence classification

A `RandomForestClassifier` is used to predict precipitation occurrence.

The target variable is:

```text
is_wet
```

The predictors are:

```text
neighboring precipitation values
neighboring-station distances
elevation
```

The number of nearest neighbors is treated as a hyperparameter and is evaluated over:

```text
1, 2, 3, 4, 5, 6, 7
```

The optimal number of neighbors for the classifier is stored separately as:

```text
N_NEIGHBORS_c
```

The classifier is then trained using the optimal feature configuration and the best RF hyperparameters found during cross-validation.

---

## 2. Precipitation-amount regression

A `RandomForestRegressor` is used to estimate precipitation amount.

The regression target is:

```text
Precipitation
```

The regression model uses the same type of predictors as the classifier:

```text
neighboring precipitation values
neighboring-station distances
elevation
```

However, the number of nearest neighbors is optimized independently from the classification model.

The optimal regression neighborhood is stored as:

```text
N_NEIGHBORS_r
```

Therefore, the classifier and regressor can use different numbers of neighboring stations.

Importantly, the regression model is trained using all available daily station observations, including observations with zero precipitation. It is not restricted to wet stations only. 

---

## Completely dry days

Before grid prediction, the script checks whether any station recorded precipitation on the corresponding day.

If no wet station is available, the complete grid is directly assigned:

```text
Predicted_Precip = 0
```

and no further model prediction is performed for that day.

---

## Hyperparameter tuning

Hyperparameter optimization is implemented in:

```text
hyperparam_tuning.py
```

A predefined cross-validation scheme is used through:

```text
PredefinedSplit
```

The station fold assignments are taken from the `Fold` variable previously merged into the daily dataset.

Model configurations are evaluated using:

```text
root mean square error (RMSE)
```

through the `neg_root_mean_squared_error` scoring criterion in `GridSearchCV`.

### Number of neighboring stations

For each daily model, the number of nearest neighbors is tested independently.

The RF workflow evaluates:

```text
k = 1, 2, 3, 4, 5, 6, 7
```

The best configuration is selected according to the lowest cross-validation RMSE.

Classification and regression are tuned separately, meaning that the selected `k` can differ between the two stages.

### Random Forest hyperparameters

For each candidate number of neighbors, the following RF parameters are evaluated:

```text
n_estimators:
50, 100, 200, 500

max_depth:
10, 20, 30

min_samples_split:
2, 5, 10
```

The number of predictors considered at each tree split (`max_features`) is determined dynamically from the total number of input predictors.

Three values are tested, corresponding approximately to:

```text
one third of the predictors
one half of the predictors
two thirds of the predictors
```

This allows the `max_features` search space to adapt automatically when the selected number of nearest neighbors changes.

For every tested value of `k`, the configuration with the lowest cross-validation RMSE is identified.

The best result across all candidate values of `k` is then selected as the final daily configuration.

The complete cross-validation results are appended to:

```text
CV_all_results.csv
```

for later inspection.

---

## Grid prediction

Grid prediction is implemented in:

```text
predict_grid.py
```

The classification and regression feature sets are generated independently because the two models can use different optimal values of `k`.

### Classification features

For each grid point, the `N_NEIGHBORS_c` nearest stations are identified using haversine distance.

The classifier receives:

```text
z1 ... zk
d1 ... dk
elevation
```

and produces the probability that precipitation occurs at the corresponding grid point.

The wet probability is converted to a binary mask using:

```text
probability > 0.5 → wet
probability ≤ 0.5 → dry
```

The probability itself is therefore not used directly in the final precipitation calculation.

### Regression features

The regression features are constructed independently using the `N_NEIGHBORS_r` nearest stations.

The regressor predicts precipitation amount at each grid point using:

```text
neighboring precipitation values
neighboring-station distances
elevation
```



---

## Final precipitation field

The final precipitation estimate is obtained by combining:

```text
binary wet/dry mask
×
RF regression estimate
```

The code therefore applies:

```text
wet grid cell  → retain predicted precipitation amount
dry grid cell  → precipitation = 0
```

The continuous probability produced by the classifier is not multiplied directly by the regression prediction.

Instead, it is first transformed into the binary wet/dry mask using the 0.5 threshold. 

---

## Outputs

Daily predictions are accumulated for the complete year and converted into an `xarray.Dataset`.

The yearly NetCDF dimensions are:

```text
time
lat
lon
```

The precipitation variable is:

```text
precip
```

The yearly output filename follows the convention:

```text
RFSI_<YEAR>.nc
```

For example:

```text
RFSI_1979.nc
RFSI_1980.nc
RFSI_1981.nc
```

The output directory is controlled through:

```text
RF_OUTPUT_DIR
```

If this environment variable is not defined, the default location is:

```text
data/generated/interpolation_output/rf_yearly/
```

 

---

## Workflow summary

```text
Daily station observations
        │
        ▼
Validation-station exclusion
        │
        ▼
Binary wet/dry variable
        │
        ├──────────────────────────────┐
        │                              │
        ▼                              ▼
Classifier tuning                Regressor tuning
        │                              │
        ▼                              ▼
Optimal k for                   Optimal k for
classification                  regression
        │                              │
        ▼                              ▼
RF classifier                    RF regressor
        │                              │
        ▼                              ▼
Wet probability             Precipitation amount
        │                              │
        ▼                              │
Threshold at 0.5                    │
        │                              │
        ▼                              │
Binary wet/dry mask ──────────────────┘
        │
        ▼
Mask × regression prediction
        │
        ▼
Daily gridded precipitation
        │
        ▼
Yearly NetCDF output
```

For completely dry days, the grid is directly assigned zero precipitation.

The classification and regression components are tuned independently, allowing each stage to select its own number of nearest neighboring stations.
