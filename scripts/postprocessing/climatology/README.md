# Climatology analysis scripts

This folder contains long-term precipitation climatology summaries.

## Files

```text
scripts/postprocessing/climatology/
├── average_daily_precip.py
├── daily_precipitation_std.py
├── interannual_coefficient_of_variation.py
├── seasonal_mean_daily_precipitation.py
└── README.md
```

## Purpose
These scripts compute climatological statistics from the regridded precipitation fields.

### Inputs
- `data/generated/regridded/*.nc`
- target precipitation fields after regridding to the MSWEP grid

### Outputs
- figures and summary datasets in `outputs/figures/` and `outputs/netcdf/`

## Script details

### `average_daily_precip.py`
Computes the mean daily precipitation climatology over the study period.
Figure 3: Spatial distribution of average daily precipitation (mm/day) over 1979-2014 for the four interpolation methods compared to in-situ stations, E-OBS, and MSWEP datasets.

### `daily_precipitation_std.py`
Calculates the standard deviation of daily precipitation across time.
Figure 4: Spatial distribution of the standard deviation of daily precipitation (mm/day) over 1979-2014 for the four interpolation methods compared to in-situ stations, E-OBS, and MSWEP datasets.

### `interannual_coefficient_of_variation.py`
Measures interannual variability by computing the coefficient of variation across years.

### `seasonal_mean_daily_precipitation.py`
Summarizes precipitation by season and creates seasonal climatology maps.
Figure S2: Spatial distribution of average daily precipitation (mm/day) for winter (DJF) over 1979-2014 for the four interpolation methods compared to in-situ stations, E-OBS, and MSWEP datasets.
Figure S3: Spatial distribution of average daily precipitation (mm/day) for autumn (SON) over 1979-2014 for the four interpolation methods compared to in-situ stations, E-OBS, and MSWEP datasets.
Figure S4: Spatial distribution of average daily precipitation (mm/day) for spring (MAM) over 1979-2014 for the four interpolation methods compared to in-situ stations, E-OBS, and MSWEP datasets.
Figure S5: Spatial distribution of average daily precipitation (mm/day) for summer (JJA) over 1979-2014 for the four interpolation methods compared to in-situ stations, E-OBS, and MSWEP datasets.

These scripts help compare spatial patterns of mean precipitation and variability across the different precipitation products.
