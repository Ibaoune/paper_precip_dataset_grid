# Extreme indices scripts

This folder computes extreme precipitation indicators for the regridded products.

## Files

```text
scripts/postprocessing/extreme_indices/
├── cdd_climatology.py
├── r95p_days_climatology.py
└── README.md
```

## Purpose
These scripts evaluate how each precipitation product represents extremes such as long dry spells and unusually intense rainfall events.

### Inputs
- regridded precipitation products in `data/generated/regridded/`

### Outputs
- maps and summary statistics of extreme index climatology in `outputs/figures/` and `outputs/netcdf/`

## Script details

### `cdd_climatology.py`
Computes the climatology of consecutive dry days (CDD), a common drought-related index.

### `r95p_days_climatology.py`
Calculates the climatology of very wet days (R95p), representing days with precipitation above the 95th percentile threshold.

These diagnostics are critical for comparing the methods not only on mean climate but also on extremes and hydrological risk.
