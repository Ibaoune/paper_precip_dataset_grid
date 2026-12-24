# XGBoost interpolation workflow

Extreme Gradient Boosting (XGBoost) was implemented as a machine-learning interpolation approach based on boosting. In contrast to bagging methods such as Random Forest, boosting constructs an ensemble sequentially, with successive trees improving the predictions produced by the preceding ensemble. In this study, XGBoost was implemented within the same two-stage interpolation framework used for Random Forest so that precipitation occurrence and precipitation amount were modeled separately.

For each prediction location, spatial information was derived from the nearest observation stations. The predictors consisted of precipitation values from neighboring stations, their corresponding distances to the prediction point, and local elevation extracted from a Digital Elevation Model (DEM). Latitude and longitude were used to identify neighboring stations, calculate haversine distances, and sample elevation, but were not included directly as predictors in the fitted XGBoost models.

A classification model was first trained to estimate the probability of precipitation occurrence, while a regression model was trained to estimate precipitation amount using all available station observations, including zero precipitation values. During prediction, the occurrence probability was converted into a binary wet/dry mask using a threshold of 0.5. The final precipitation estimate was obtained by multiplying this binary mask by the precipitation amount predicted by the regression model. 

The number of nearest neighboring stations and the XGBoost hyperparameters were optimized through cross-validation. Classification and regression were tuned independently and could therefore select different optimal numbers of neighboring stations.

This directory contains the implementation of the XGBoost interpolation workflow.

## Files

```text
scripts/training/xgboost/
├── main.py
├── features.py
├── hyperparam_tuning.py
├── predict_grid.py
├── run_xg.sh
└── README.md
```

## `main.py`

### Purpose

`main.py` controls the complete daily XGBoost interpolation workflow for a specified year.

For each day, the script:

1. extracts the daily station observations;
2. defines precipitation occurrence;
3. checks whether the day is completely dry;
4. tunes the classification model;
5. tunes the regression model;
6. constructs the optimal spatial predictors;
7. trains the final XGBoost classifier and regressor;
8. predicts precipitation over the Morocco grid;
9. accumulates the daily results;
10. writes the yearly gridded precipitation field to NetCDF.

The year to process is supplied as a command-line argument.

For example:

```bash
python main.py 1979
```

---

## Inputs

The XGBoost implementation currently reads the cleaned station dataset from:

```text
data/generated/stations/ABH_cleaned.csv
```

The station dataset contains:

```text
Station
Date
Latitude
Longitude
Precipitation
```

The date column is converted to a datetime representation before processing.

Ten stations reserved for validation are removed before training:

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

Only observations corresponding to the year supplied to `main.py` are subsequently retained.

### Cross-validation folds

Predefined station folds are read from:

```text
data/raw/Foldes/station_folds3.csv
```

The fold assignment is merged with the station observations using the station identifier.

These predefined folds are then used during hyperparameter tuning.

---

## Spatial grid

Predictions are generated on a regular grid covering:

```text
Latitude:   21°N to 37°N
Longitude:  17°W to 0°
Resolution: 0.1°
```

The grid is restricted to locations falling inside the Morocco boundary.

The boundary shapefile is read from:

```text
data/raw/boundaries/DA_12Region_Shapefiles/DA_REGIONS_12R.shp
```

and transformed to EPSG:4326 before grid generation.

---

## Feature construction

Feature construction is implemented in:

```text
features.py
```

The XGBoost models do not use latitude and longitude directly as model predictors.

Instead, the geographic coordinates are used to identify neighboring stations and calculate their distance to the target location.

The actual model predictors are:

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

and `k` represents the number of neighboring stations.

### Nearest neighbors

Nearest stations are identified using the haversine metric.

Station coordinates are converted to radians before fitting the nearest-neighbor search:

```text
metric = haversine
```

The resulting angular distances are converted to kilometres using an Earth radius of:

```text
6371 km
```

During feature construction at station locations, `n_neighbors + 1` stations are retrieved because the station itself is the nearest point. The self-observation is excluded, and features are created from the following neighboring stations.

### Elevation

Elevation is extracted from:

```text
data/raw/elevation/elevation.tif
```

The DEM is sampled at each station or grid-point location and the resulting elevation value is included as an explanatory variable.

---

## Daily interpolation procedure

Interpolation is performed independently for each day of the selected year.

For each date, the corresponding station observations are extracted and a binary precipitation-occurrence variable is created:

```text
Precipitation > 0  → 1 → wet
Precipitation = 0  → 0 → dry
```

This variable is stored as:

```text
is_wet
```

The precipitation threshold used to define occurrence is:

```text
0.0 mm
```



---

## Completely dry days

Before hyperparameter tuning and model fitting, the script checks whether any station recorded positive precipitation on the corresponding day.

If:

```text
number of wet stations = 0
```

the complete prediction grid is directly assigned:

```text
Predicted_Precip = 0
```

and no classifier or regressor is fitted for that day.

---

## 1. Precipitation-occurrence classification

An `XGBClassifier` is used to model precipitation occurrence.

The classifier is configured with:

```text
objective   = binary:logistic
eval_metric = logloss
random_state = 42
```

The target variable is:

```text
is_wet
```



The explanatory variables are:

```text
neighboring precipitation values
neighboring-station distances
elevation
```

The number of nearest neighbors is treated as a tuning parameter.

The workflow evaluates:

```text
k = 1, 2, 3, 4, 5, 6, 7
```

The optimal number of neighboring stations for the classification component is stored as:

```text
N_NEIGHBORS_c
```

 

After tuning, the classifier is refitted using the selected number of neighbors and the corresponding optimal XGBoost hyperparameters.

---

## 2. Precipitation-amount regression

An `XGBRegressor` is used to estimate precipitation amount.

The regression model is configured with:

```text
objective   = reg:squarederror
eval_metric = rmse
random_state = 42
```



The regression target is:

```text
Precipitation
```

The predictors are the same type used by the classifier:

```text
neighboring precipitation values
neighboring-station distances
elevation
```

However, the number of neighboring stations is optimized independently from the classification component.

The optimal regression neighborhood is stored as:

```text
N_NEIGHBORS_r
```

The classification and regression components can therefore use different numbers of nearest stations.

### Regression training data

The regression model is trained using:

```text
all available daily station observations
```

including zero precipitation values.

The model is not restricted to wet stations only.

The regression target is taken directly from the full daily precipitation column:

```python
Xr = xgb_train_r[features_r]
y_reg = xgb_train_r["Precipitation"]
```

and the regressor is subsequently fitted on this complete dataset.

---

## Hyperparameter tuning

Hyperparameter optimization is implemented in:

```text
hyperparam_tuning.py
```

The same general tuning framework is used independently for classification and regression.

### Cross-validation

The predefined fold assignment contained in the `Fold` column is supplied to:

```text
PredefinedSplit
```

Model configurations are evaluated using:

```text
root mean square error (RMSE)
```

through the `neg_root_mean_squared_error` scoring option in `GridSearchCV`.

Classification and regression are tuned separately.

### Number of nearest neighbors

The number of nearest observation stations is included in the tuning procedure.

Although the tuning function has a default candidate list of:

```text
3, 5, 7
```

the production workflow explicitly supplies:

```text
1, 2, 3, 4, 5, 6, 7
```

when calling the tuning function. Therefore, the production interpolation evaluates `k` from 1 to 7. 

The optimal value is selected independently for:

```text
classification
regression
```

based on the lowest cross-validation RMSE.

---

## XGBoost hyperparameters

For each candidate number of nearest neighbors, the following XGBoost hyperparameters are evaluated.

### Number of boosting trees

```text
n_estimators:
100
200
300
```

### Maximum tree depth

```text
max_depth:
4
6
8
```

### Learning rate

```text
learning_rate:
0.03
0.05
0.10
```

### Row subsampling

```text
subsample:
0.7
0.8
0.9
```

### Feature subsampling

```text
colsample_bytree:
0.7
0.8
0.9
```



For every candidate value of `k`, all parameter combinations are evaluated through grid search.

The model configuration yielding the lowest cross-validation RMSE is retained for each `k`.

The best result across the candidate neighborhood sizes is then selected as the final configuration.

---

## Cross-validation output

The complete grid-search results are appended to:

```text
CV_all_results.csv
```

The stored information includes:

```text
n_estimators
max_depth
learning_rate
subsample
colsample_bytree
rmse
date
n_neighbors
target
```

The `target` field indicates whether the tuning result corresponds to:

```text
is_wet
```

or:

```text
Precipitation
```

allowing classification and regression tuning results to be distinguished within the same output file. 

---

## Grid prediction

Grid prediction is implemented in:

```text
predict_grid.py
```

Because classification and regression can select different optimal neighborhood sizes, their grid features are constructed independently.

### Classification features

For each grid point, the `N_NEIGHBORS_c` nearest observation stations are identified using haversine distance.

The classifier receives:

```text
z1 ... zk
d1 ... dk
elevation
```

and predicts the probability that precipitation occurs at that location.

The probability is converted into a binary mask using:

```text
probability > 0.5 → wet
probability ≤ 0.5 → dry
```



The probability itself is not multiplied directly by the predicted precipitation amount.

---

## Regression prediction

For each grid point, the `N_NEIGHBORS_r` nearest stations are independently identified.

The regression features are again:

```text
z1 ... zk
d1 ... dk
elevation
```

The trained XGBoost regressor then predicts precipitation amount at each grid point.

---

## Final precipitation field

The final daily precipitation estimate is obtained by combining:

```text
binary wet/dry mask
×
XGBoost regression estimate
```

The implementation therefore applies:

```text
wet grid cell  → retain regression estimate
dry grid cell  → precipitation = 0
```

The classifier probability is first thresholded and is not directly multiplied by the regression prediction. 

---

## Outputs

Daily predictions are accumulated throughout the year and converted to an `xarray.Dataset`.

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



The yearly output filename follows:

```text
XG_<YEAR>.nc
```

For example:

```text
XG_1979.nc
XG_1980.nc
XG_1981.nc
```



The output directory can be controlled using:

```text
XGB_OUTPUT_DIR
```

If the environment variable is not set, the current code uses:

```text
data/intermediate/interpolation_output/xgb_yearly/
```

as the default output directory.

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
        ├──── no wet stations ─────► zero precipitation grid
        │
        ▼
   ┌───────────────────────────────────────┐
   │                                       │
   ▼                                       ▼
XGBoost classifier                  XGBoost regressor
hyperparameter tuning               hyperparameter tuning
   │                                       │
   ▼                                       ▼
Optimal classification k             Optimal regression k
   │                                       │
   ▼                                       ▼
Optimal classifier                   Optimal regressor
hyperparameters                      hyperparameters
   │                                       │
   ▼                                       ▼
Train XGBClassifier                  Train XGBRegressor
   │                                       │
   ▼                                       ▼
Wet probability                 Predicted precipitation amount
   │                                       │
   ▼                                       │
Threshold at 0.5                       │
   │                                       │
   ▼                                       │
Binary wet/dry mask ──────────────────────┘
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

The classification and regression components are optimized independently and can therefore use different numbers of neighboring stations and different XGBoost hyperparameter configurations.
