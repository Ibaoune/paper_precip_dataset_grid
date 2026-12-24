# Training stage: precipitation-field generation from station observations

The training stage is the core spatial reconstruction step of the project. It translates the cleaned station data into gridded daily precipitation estimates using four independent methods:

1. Random Forest interpolation (`rfsi/`)
2. XGBoost interpolation (`xgboost/`)
3. Kriging interpolation (`kriging/`)
4. E-OBS-style interpolation (`eobs/`)

Each method is trained on the same cleaned station dataset but uses a different model class or spatial estimation framework. The result is a set of alternative daily precipitation products that can later be compared against one another and against independent reference datasets.

## Why this stage is independent

The project treats the four methods as parallel estimation workflows because they all solve the same problem but from different mathematical perspectives:

- Random Forest and XGBoost are machine-learning algorithms that learn nonlinear relationships between local neighborhood information and precipitation.
- Kriging is a geostatistical interpolation method that uses covariance structure and a spatial trend model.
- The E-OBS-style method combines a background field with a wet/dry occurrence model and a GAM-based smoothing approach.

Each model receives the same cleaned station inputs, but the representation of spatial dependence differs. That is precisely why this stage is scientifically valuable: the project compares methods rather than merely producing one interpolation product.

## Directory structure

```text
scripts/training/
├── eobs/
├── kriging/
├── make_station_folds.py
├── rfsi/
├── xgboost/
├── README.md
```

## Data used in the training stage

### Inputs
The main inputs are:

- `data/intermediate/stations/ABH_cleaned.csv` — cleaned station observations ready for spatial learning.
- `data/raw/Foldes/station_folds3.csv` — station fold assignments used in validation and tuning.
- `data/raw/boundaries/DA_12Region_Shapefiles/DA_REGIONS_12R.shp` — Morocco boundary polygon for grid generation and masking.
- `data/raw/elevation/elevation.tif` — terrain elevation used as spatial predictor.

### Outputs
The training stage produces gridded precipitation products in:

- `data/generated/interpolation_output/`

Typical outputs include:

- `rf_final.nc`
- `xg_final.nc`
- `kriging.nc`
- `eobs.nc`

These products are not yet harmonized to the final reference grid; they are model-specific fields generated before regridding and formal evaluation.

## `make_station_folds.py`

### Purpose
This script creates spatial folds used during model validation and tuning.

### What it does
The script:

1. loads the cleaned station dataset,
2. drops stations flagged as invalid or reserved for validation,
3. converts stations to a geospatial point dataset,
4. assigns each station to a region-based fold,
5. saves the fold definitions as CSV and Excel outputs.

### Outputs
- `data/raw/Foldes/station_folds3.csv`
- `data/raw/Foldes/station_folds3.xlsx`

### Why this matters
The training scripts require fold assignments so model tuning and cross-validation are based on reproducible station partitions rather than random selection alone. This is important for controlling leakage and making the comparison between methods scientifically defensible.

## Common algorithmic pattern across training models

Although the four methods are mathematically different, they follow the same basic computational pattern:

1. Load the relevant station subset for a target year or month.
2. Remove invalid stations from the analysis.
3. Build the study-area grid over Morocco.
4. Generate local spatial predictor features.
5. Train a wet/dry classification model and a precipitation amount model.
6. Use the trained model to predict precipitation across the grid.
7. Convert predictions into a georeferenced netCDF product.

This pattern provides a consistent experimental framework across all methods.

## Random Forest workflow (`scripts/training/rfsi/`)

The RF workflow uses feature vectors based on nearby station precipitation and distance to the prediction location. The main logic is implemented in `main.py` and supported by `features.py`, `hyperparam_tuning.py`, and `predict_grid.py`.

At each day, the method:

- builds local neighborhood features using nearest neighbors,
- computes distance and precipitation values from neighboring stations,
- uses elevation as a covariate,
- tunes model hyperparameters through cross-validation,
- trains a classification model for wet vs dry conditions,
- trains a regression model for precipitation amount,
- predicts gridded daily precipitation values,
- saves the result as a yearly NetCDF field.

The RF approach is particularly effective when nonlinear relationships and local spatial structure matter more than a strict geostatistical covariance definition.

## XGBoost workflow (`scripts/training/xgboost/`)

The XGBoost workflow follows the same feature design, but swaps the base learner from Random Forest to boosted trees. Its strength lies in capturing nonlinear patterns and interactions through gradient boosting with model regularization.

The pipeline is structurally identical to RF: it creates neighborhood-based features, tunes hyperparameters, fits a binary classification model for wet/dry occurrence, fits a regression model for precipitation magnitude, predicts values over the whole Morocco grid, and saves the final product as NetCDF.

## Kriging workflow (`scripts/training/kriging/`)

The kriging workflow is different in spirit. Instead of a tree-based learner, it estimates precipitation using spatial autocorrelation and a variogram model. In `kriging.py`, the script:

- loads station observations,
- defines a study-area grid,
- computes an empirical variogram,
- fits an exponential variogram model,
- uses a linear drift (constant + x + y) to represent broad spatial structure,
- performs universal kriging for daily precipitation amount,
- performs a second kriging step for wet/dry occurrence,
- combines both outputs to produce a final precipitation field.

This method is rooted in geostatistics and assumes that spatial dependence can be modeled through covariance structure rather than tree partitions.

## E-OBS-style workflow (`scripts/training/eobs/`)

The E-OBS-style workflow is a hybrid approach combining interpolation and GAM-based smoothing. In `main.py`, the method:

- loads daily station data,
- removes invalid stations,
- builds a regular spatial grid,
- interpolates a background field,
- interpolates occurrence (wet vs dry),
- fits a generalized additive model to relate background field and coordinates to rain intensity,
- generates a final daily precipitation map,
- saves each day as a NetCDF file.

This approach is designed to mimic the logic of gridded observational products, where a broad background field is later modulated by local station information and occurrence patterns.

## Training outputs and downstream use

The training stage builds the model outputs that are later consumed by the postprocessing stage. The outputs are not final paper-ready products until they are combined, regridded, and evaluated. Nevertheless, they are the essential data products generated by the estimation stage and represent the direct outputs of the precipitation reconstruction methods.

## Why the training stage is a benchmarking stage

The project does not assume that one method is correct without comparison. The four models are all trained under a common framework but differ in their assumptions about spatial variability, nonlinearity, and interpolation structure. The fact that they are trained independently and saved separately makes it possible to compare them fairly in the analysis stage.

This design is central to the scientific structure of the project: all methods are alternatives for the same underlying problem, and the comparison is done under a common preprocessing pipeline and a common regridding/evaluation framework.
