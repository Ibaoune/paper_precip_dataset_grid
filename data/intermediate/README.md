# Intermediate data

This folder stores files generated during the preprocessing, cleaning, and remapping stages of the project. These outputs are intermediate products used as inputs to the training and regridding workflows, rather than final analysis results.

## Contents

```text
data/intermediate/
├── stations/
├── regridding_weights/
└── README.md
```

## Data categories

### `stations/`
Contains cleaned or filtered station datasets produced after quality control. These files are used downstream by the interpolation and evaluation scripts.

Typical files include:

- `ABH_cleaned.csv`
- `ABH_cleaned_no_bad_months.csv`

### `regridding_weights/`
Stores NetCDF remapping weights used to transfer gridded products onto a common target grid, especially the MSWEP grid. These files support conservative regridding between source and destination grids.

Typical files include:

- `eobs_to_mswep_conservative.nc`
- `kriging_to_mswep_conservative.nc`
- `rf_to_mswep_conservative.nc`
- `xgboost_to_mswep_conservative.nc`
- `em_to_mswep_conservative.nc`

## Purpose

Intermediate files bridge raw source data and the final generated products. They are often produced automatically and may be overwritten when rerunning the pipeline.
