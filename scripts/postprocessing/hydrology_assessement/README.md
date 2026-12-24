# Hydrological assessment scripts

This folder contains scripts for hydrological validation and basin-level assessment.

## Files

```text
scripts/postprocessing/hydrology_assessement/
├── annual_relative_bias.py
├── heat_maps.py
├── target_diagram.py
└── README.md
```

## Purpose
These scripts evaluate how well the precipitation products support hydrological modeling and basin-level hydrological diagnostics.

### Inputs
- precipitation datasets and/or hydrological simulation outputs
- basin or catchment aggregation products

### Outputs
- hydrological validation figures and summary metrics under `outputs/`

## Script details

### `annual_relative_bias.py`
Measures the annual relative bias of hydrological or precipitation summaries against a reference.

### `heat_maps.py`
Produces heat-map visualizations for spatial or seasonal comparisons.

### `target_diagram.py`
Builds target diagrams to compare model performance across hydrological metrics.

These scripts are used for validating whether the precipitation products are useful beyond simple spatial agreement, particularly in streamflow-relevant or basin-scale contexts.
