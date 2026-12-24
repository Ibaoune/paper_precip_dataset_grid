# E-OBS-style interpolation workflow

The first interpolation approach, hereafter referred to as the **E-OBS method for Morocco (EM)**, is a deterministic gridding framework inspired by the interpolation methodology developed for the E-OBS dataset. The workflow separates precipitation occurrence from precipitation amount and combines a monthly climatological background field with a daily Generalized Additive Model (GAM). Monthly precipitation totals are spatially interpolated using a thin-plate spline (TPS) to provide a slowly varying background field, while daily precipitation occurrence is represented independently through a binary wet/dry TPS interpolation. Daily precipitation amounts are then modeled using a GAM driven by geographic coordinates and the monthly precipitation background. The final daily precipitation estimate is obtained by applying the binary occurrence mask to the GAM-predicted precipitation field.

In the present implementation, the method is adapted to the Moroccan domain and applied on a regular 0.1° grid. The workflow is executed independently for each day within a selected month, while monthly station totals are calculated once and used as the background component for all days belonging to that month. The implementation therefore preserves the main conceptual separation between precipitation occurrence and precipitation amount while adapting the E-OBS-style interpolation framework to the available Moroccan station network and the project processing environment.

## Workflow overview

For each month, the method consists of four main components:

```text
Station daily precipitation
        │
        ├── Monthly aggregation
        │       ↓
        │   Station monthly totals
        │       ↓
        │   Thin-plate spline
        │       ↓
        │   Monthly background field
        │
        ├── Daily precipitation > 0
        │       ↓
        │   Binary wet/dry indicator
        │       ↓
        │   Thin-plate spline
        │       ↓
        │   Threshold = 0.5
        │       ↓
        │   Daily occurrence mask
        │
        └── Latitude + Longitude + Background field
                            ↓
                           GAM
                            ↓
                  Daily precipitation trend
                            │
                            ×
                    Wet/dry occurrence mask
                            ↓
                Final daily precipitation field
```

## Files

```text
scripts/training/eobs/
├── backgroundfield_interpolation.py
├── grid_generation.py
├── main.py
├── occurence_interpolation.py
├── run_main.sh
└── README.md
```

## `main.py`

### Purpose

`main.py` controls the complete E-OBS-style interpolation workflow for a selected year and month. It performs station-data loading and filtering, grid generation, monthly precipitation aggregation, daily occurrence modeling, GAM fitting, daily prediction, and NetCDF output.

The current script defines the Morocco domain as:

```text
Latitude:   21°N to 37°N
Longitude:  17°W to 0°
Resolution: 0.1°
```

and generates the interpolation grid once for each monthly task. main

### Station-data preprocessing

The cleaned station dataset is read from:

```text
data/intermediate/stations/ABH_cleaned.csv
```

The script requires the following variables:

```text
Station
Date
Latitude
Longitude
Precipitation
```

Dates are converted to `datetime`, and `Year` and `Month` are derived from the date when they are not already present.

Observations containing missing values in the station identifier, date, geographic coordinates, or precipitation field are removed. Duplicate observations are also removed using the combination:

```text
Latitude + Longitude + Date
```

with the first record retained. main

A predefined set of stations is excluded from the interpolation procedure because they are reserved for independent validation:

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

main

### Monthly task selection

The complete station dataset is filtered for the year and month supplied to the script:

```python
df_daily = df[
    (df["Year"] == year)
    & (df["Month"] == month)
]
```

Each SLURM array task therefore processes one month independently. If no data are available for the selected month, the task terminates without generating output. main

### Monthly precipitation background

The first component of the method is the monthly precipitation background field.

Monthly totals are calculated separately for every station, year, and month:

```text
MonthlyTotal =
sum of daily precipitation for each
Station × Year × Month
```

main

For each day, the corresponding station monthly totals are merged with the daily station observations. These totals are then spatially interpolated using a thin-plate spline.

The background interpolation uses:

```text
Latitude
Longitude
MonthlyTotal
```

as input. The TPS is fitted to station monthly totals and evaluated over the complete interpolation grid. Any negative interpolated values are clipped to zero because precipitation totals cannot be negative. backgroundfield_interpolation

The resulting grid represents the slowly varying monthly precipitation background.

The background value at each station location is subsequently obtained using nearest-neighbor interpolation from the monthly grid:

```text
BackgroundField
```

This value is then used as one of the predictors in the daily GAM. main

## Daily precipitation occurrence

Precipitation occurrence is modeled independently from precipitation amount.

For every day, station observations are converted into a binary rain indicator:

```text
RainIndicator = 1  if Precipitation > 0 mm
RainIndicator = 0  otherwise
```

main

The binary occurrence observations are then spatially interpolated using a thin-plate spline based on station latitude and longitude.

The continuous occurrence surface produced by the TPS is converted to a binary wet/dry field using a threshold of `0.5`:

```text
TPS occurrence ≥ 0.5 → wet
TPS occurrence < 0.5 → dry
```

occurence_interpolation

The resulting binary field acts as the daily precipitation mask and determines the grid cells at which precipitation is allowed.

## Daily GAM precipitation amount

The second major daily component is the precipitation-amount model.

A Generalized Additive Model is fitted using the following predictors:

```text
Latitude
Longitude
BackgroundField
```

and daily station precipitation is used as the response variable. main

The model has the form:

\[
P = s(\mathrm{latitude})
  + s(\mathrm{longitude})
  + s(\mathrm{background})
\]

where \(P\) denotes daily precipitation and \(s(\cdot)\) denotes a smooth spline function.

The current implementation uses:

```text
Latitude:
    n_splines = 13
    λ = 0.2

Longitude:
    n_splines = 13
    λ = 0.2

Monthly background:
    n_splines = 10
    λ = 0.2
```

with:

```text
maximum iterations = 200
tolerance = 0.0001
fit_intercept = True
```

main

Once fitted to the station observations for a given day, the GAM is evaluated at every grid cell using:

```text
grid latitude
grid longitude
monthly background field
```

to obtain the spatial daily precipitation trend. main

## Combination of occurrence and precipitation amount

The final daily precipitation estimate is produced by combining the GAM-predicted amount with the binary occurrence mask:

\[
P_{\mathrm{final}}(x,y)
=
P_{\mathrm{GAM}}(x,y)
\times
I_{\mathrm{wet}}(x,y)
\]

where:

- \(P_{\mathrm{GAM}}\) is the precipitation amount predicted by the GAM;
- \(I_{\mathrm{wet}}\) is the binary TPS occurrence field.

Therefore:

```text
wet grid cell → GAM precipitation retained
dry grid cell → precipitation forced to 0
```

The implementation performs this directly as:

```python
daily_precipitation = (
    trend * rain_mask
).reshape(
    len(lats),
    len(lons)
)
```

main

## Completely dry days

If all available stations report zero precipitation for a given day, the interpolation models are not fitted.

Instead, a zero-valued precipitation grid is generated directly:

```text
all stations dry
        ↓
entire grid = 0 mm
```

This avoids unnecessary interpolation for completely dry conditions. main

## Daily NetCDF output

Each daily precipitation field is written as a separate NetCDF file.

The output variable is:

```text
interpolated_values
```

with dimensions:

```text
lat × lon
```

and coordinates:

```text
lat
lon
time
```

The NetCDF metadata identify the method as:

```text
TPS monthly background
+ TPS daily occurrence
+ GAM trend × wet/dry mask
```

main

Daily files are stored in:

```text
data/generated/interpolation_output/gam_tps_daily/
```

and may subsequently be concatenated to produce:

```text
data/generated/interpolation_output/eobs.nc
```

## `grid_generation.py`

### Purpose

Generates the regular latitude–longitude grid used for all spatial interpolation and prediction.

The function receives:

```text
minimum latitude
maximum latitude
minimum longitude
maximum longitude
resolution
```

and uses `numpy.arange()` to construct the coordinate vectors.

A complete two-dimensional grid is then generated using `numpy.meshgrid()` and reshaped into a list of grid coordinates. grid_generation

### Outputs

```text
grid_coords
lats
lons
```

where:

- `grid_coords` contains all latitude/longitude prediction locations;
- `lats` contains the latitude axis;
- `lons` contains the longitude axis.

## `backgroundfield_interpolation.py`

### Purpose

Produces the spatial monthly precipitation background used by the daily GAM.

### Input

```text
Latitude
Longitude
MonthlyTotal
```

### Method

A thin-plate spline is fitted between station coordinates and station monthly precipitation totals.

The fitted TPS is evaluated at every interpolation-grid location.

Negative values generated by the spline are removed using:

```python
np.maximum(0, background_field)
```

backgroundfield_interpolation

### Output

A continuous monthly precipitation field over the complete grid.

## `occurence_interpolation.py`

### Purpose

Represents the spatial distribution of wet and dry conditions for each day.

### Input

```text
Latitude
Longitude
RainIndicator
```

### Method

A thin-plate spline is fitted to the binary station occurrence data.

The predicted occurrence surface is converted to a binary mask with:

```python
occurrence_field >= 0.5
```

occurence_interpolation

### Output

```text
0 = dry grid cell
1 = wet grid cell
```

For reproducibility, `main.py` should therefore be considered the authoritative implementation of the model actually used to generate the current EM results.

## `run_main.sh`

### Purpose

Runs the E-OBS-style interpolation on the HPC system using SLURM.

The workflow is distributed by month so that each array task corresponds to one year/month combination.

Each task passes:

```text
--year
--month
```

to `main.py`, which then processes all available dates within that month.

The monthly parallelization allows the complete multi-decadal precipitation dataset to be generated efficiently while keeping daily NetCDF files independent.

