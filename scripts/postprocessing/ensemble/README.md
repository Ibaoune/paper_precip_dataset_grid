# Ensemble analysis scripts

This folder contains scripts for combining and summarizing ensemble or multi-model precipitation outputs.

## Files

```text
scripts/postprocessing/ensemble/
├── ensemble_mean_spread_relative_uncertainty.py
└── README.md
```

## Purpose
These scripts summarize uncertainty and ensemble behavior across the different model outputs.

### Inputs
- gridded precipitation products from the different methods
- typically combined after regridding to the shared grid

### Outputs
- ensemble mean fields
- spread and relative uncertainty diagnostics
- figures under `outputs/figures/`

## Script details

### `ensemble_mean_spread_relative_uncertainty.py`
Computes ensemble statistics such as the mean field, spread, and uncertainty-related measurements across the set of model outputs. This helps quantify whether the multi-model ensemble is more stable and informative than any single product.
Figure S13