# Raw input data

This folder contains the original or source-level datasets required by the precipitation gridding workflow. These files provide the station observations, reference climatologies, topographic and spatial context, and validation masks needed by the training and evaluation stages.

## Contents

```text
data/raw/
├── stations/
├── Foldes/
├── elevation/
├── boundaries/
├── reference/
└── README.md
```

## Data categories

### `stations/`
Contains the meteorological station records used as the input for interpolation. The main file is `ABH_stations_plusziz_and_abhbc.csv`, which combines prepared station observations with coordinates required for spatial gridding.

### `Foldes/`
Stores the station fold definitions used for cross-validation and out-of-sample evaluation. These files identify how stations are grouped during model calibration and testing.

### `elevation/`
Contains the digital elevation model used as a predictor in interpolation methods. The main file is `elevation.tif`.

### `boundaries/`
Contains shapefiles and boundary polygons for Morocco and climatic regions. These are used for masking, regional analysis, and mapping.

### `reference/`
Contains reference precipitation datasets used for validation and grid alignment, including MSWEP, E-OBS, and optional ERA5 reference products.

## Important notes

- This folder contains the source inputs for the workflow.
- These files are expected to exist before running the preprocessing checks.
- They should be treated as immutable reference inputs unless a formal reprocessing step is planned.
