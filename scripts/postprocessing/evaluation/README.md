# Evaluation scripts

This folder contains scripts that compare generated precipitation estimates against reference datasets and evaluate model performance.

## Files

```text
scripts/postprocessing/evaluation/
├── annual_cycle.py
├── qqplot.py
├── seasonal_rmse_bias.py
├── taylor_diagram.py
└── README.md
```

## Purpose
These scripts quantify how closely each gridded product matches reference precipitation observations or reference fields.

### Inputs
- regridded products in `data/generated/regridded/`
- reference product(s) in `data/raw/reference/`

### Outputs
- evaluation figures and statistical summaries under `outputs/figures/` and `outputs/tables/`

## Script details

### `annual_cycle.py`
Plots the annual precipitation cycle and compares the monthly seasonal behavior of each product.
Figure 7: Mean annual cycle of daily precipitation at the ten independent validation stations over the period 1979–2014.

### `qqplot.py`
Produces quantile-quantile plots to compare the distribution of precipitation values against reference products.
figure 9: Quantile–quantile comparison of daily precipitation at the ten independent validation stations over the period 1979–2014.

### `seasonal_rmse_bias.py`
Computes seasonal RMSE and bias metrics to summarize systematic deviation from the reference field.

### `taylor_diagram.py`
Generates a Taylor diagram summarizing correlation, variability, and RMSE for model comparison.
Figure 8: Taylor diagrams summarizing interpolation performance at the ten independent validation stations over the period 1979–2014.

The evaluation scripts provide the main quantitative evidence for assessing the relative skill of RF, XGBoost, Kriging, and E-OBS interpolation.
