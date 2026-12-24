# Kriging interpolation workflow

As a second statistical benchmark, Universal Kriging (Hengl et al., 2007) was implemented to provide a geostatistical reference that explicitly represents spatial dependence. Given the mixed discrete–continuous nature of daily precipitation, precipitation amount and occurrence were modeled separately. For each day, an experimental variogram was calculated from the available station observations and an exponential variogram model was fitted independently for precipitation amount and for the binary wet/dry occurrence indicator. Precipitation amount was interpolated using Universal Kriging with a first-order deterministic spatial trend represented by a constant term, latitude, and longitude. Precipitation occurrence was represented as a binary wet/dry indicator, with positive precipitation classified as wet and zero precipitation classified as dry, and was interpolated using the same Universal Kriging framework. The resulting occurrence field was thresholded at 0.5 to produce a binary wet/dry mask. The final daily precipitation field was then obtained by multiplying the interpolated precipitation amount by this mask, so that precipitation was retained only at grid cells classified as wet.

To improve numerical robustness, several validity checks were applied during the daily Kriging procedure, including requirements on the minimum number of available stations, the number of rainy stations required for occurrence interpolation, variogram fitting, and the numerical conditioning of the Kriging system. When the Kriging procedure could not be completed reliably, inverse-distance weighting with a distance power of 2 was used as a fallback interpolation method. Days for which all available stations reported zero precipitation were directly assigned a zero-valued precipitation field. As a widely used geostatistical approach (Cantet, 2017; Driouech et al., 2021; Seo et al., 2015; Workneh et al., 2024), this framework provides a statistical benchmark against which the performance of the machine-learning approaches can be assessed.

This directory contains the implementation of the Kriging workflow used to generate the daily gridded precipitation dataset.

## Files

```text
scripts/training/kriging/
├── kriging.py
├── run_kg.sh
└── README.md
```

## `kriging.py`

### Purpose

`kriging.py` implements the complete daily geostatistical interpolation procedure described above.

The workflow contains two separate interpolation components:

1. Universal Kriging of precipitation amount;
2. Universal Kriging of the binary wet/dry occurrence indicator.

The resulting precipitation amount and occurrence mask are combined to generate the final daily precipitation field.

If any required Kriging step cannot be completed reliably, the script switches to inverse-distance weighting as a fallback.

### Inputs

The main input is the cleaned daily station dataset:

```text
data/intermediate/stations/ABH_cleaned.csv
```

The dataset contains station identifiers, dates, geographic coordinates, and daily precipitation observations.

Before interpolation, precipitation values below 0 mm day⁻¹ or above 500 mm day⁻¹ are removed.

Ten stations reserved for validation are excluded by default. They can be retained by using:

```text
--keep_validation_stations
```

The interpolation period is provided through:

```text
--start_date
--end_date
```

The output NetCDF path is provided through:

```text
--output_file
```

The wet/dry occurrence threshold can optionally be changed through:

```text
--wet_threshold
```

The default value is:

```text
0.5
```

### Spatial grid

Daily precipitation is interpolated onto a regular latitude–longitude grid covering:

```text
Latitude:   21°N to 37°N
Longitude:  17°W to 0°
Resolution: 0.1°
```

Distances between stations and grid points are calculated directly from latitude and longitude coordinates using Euclidean distance in geographic-coordinate space.

### Daily processing

Interpolation is performed independently for each day.

For every date, the script extracts the available station observations and removes records with missing latitude, longitude, or precipitation information.

The number of valid stations, rainy stations, and dry stations is then determined.

A station is classified as:

```text
precipitation > 0  → wet
precipitation = 0  → dry
```

If all available stations report zero precipitation, the entire grid is directly assigned zero precipitation and no variogram or Kriging calculation is performed.

For all other days, the procedure continues with precipitation-amount interpolation and occurrence interpolation.

### Precipitation amount interpolation

An experimental variogram is calculated from the daily precipitation observations.

Distances are computed for all unique station pairs and grouped into 10 equally spaced distance classes between zero and the maximum inter-station distance for that day.

Only distance classes containing at least two station pairs are retained.

At least three valid distance classes are required before fitting the theoretical variogram.

An exponential variogram model is then fitted using nonlinear least-squares optimization. The fitted parameters are:

```text
nugget
range
sill
```

The fitted range must remain positive and cannot exceed the maximum station-pair distance for that day. The sill must also remain positive.

After the variogram is fitted, precipitation amount is interpolated using Universal Kriging.

The deterministic spatial trend is represented by a first-order linear drift containing:

```text
constant
latitude
longitude
```

At least five valid stations are required for the Kriging calculation.

The numerical stability of the Kriging system is also checked. The trend matrix must have full rank, all values must be finite, and the condition number must remain below:

```text
1e12
```

If these requirements are satisfied, precipitation amount is predicted at every grid point.

### Wet/dry occurrence interpolation

Precipitation occurrence is handled separately from precipitation amount.

The station observations are converted to a binary wet/dry indicator, where positive precipitation corresponds to wet conditions and zero precipitation corresponds to dry conditions.

A separate experimental variogram is then calculated from this binary indicator, followed by an independent exponential variogram fit.

The binary occurrence field is interpolated using the same Universal Kriging framework and the same first-order deterministic spatial trend used for precipitation amount.

At least two rainy stations are required before the occurrence interpolation is attempted.

The daily observations must also contain both wet and dry classes. If only one class is present, the occurrence Kriging step is not performed and the fallback method is used.

The resulting continuous occurrence field is thresholded at:

```text
0.5
```

Grid cells with predicted occurrence values greater than or equal to 0.5 are classified as wet, while values below 0.5 are classified as dry.

### Final precipitation field

The final daily precipitation field is obtained by combining:

```text
Universal-Kriging precipitation amount
×
binary wet/dry mask
```

Precipitation values are therefore retained only at grid cells classified as wet.

Grid cells classified as dry are assigned zero precipitation.

Negative precipitation estimates are also constrained to zero before storage.

### IDW fallback

Inverse-distance weighting is used whenever the Universal Kriging workflow cannot be completed reliably.

The fallback can be triggered when:

- fewer than five valid stations are available;
- fewer than two rainy stations are available;
- only one wet/dry class is present;
- too few valid variogram bins are available;
- the experimental variogram contains invalid values;
- the exponential variogram fit fails;
- fitted variogram parameters are invalid;
- the deterministic trend matrix is rank deficient;
- the Kriging matrix contains non-finite values;
- the Kriging system is excessively ill-conditioned;
- the Kriging weights contain invalid values;
- precipitation or occurrence predictions contain NaN or infinite values.

The IDW fallback uses all valid station observations available for that day and applies a distance power of:

```text
2
```

Stations closer to a grid point therefore receive greater influence than more distant stations.

If a grid point exactly coincides with a station location, the observed precipitation value is directly assigned to that grid point.

Negative IDW predictions are constrained to zero.

### Outputs

The resulting daily precipitation fields are saved as a NetCDF file specified through:

```text
--output_file
```

A typical output is:

```text
data/generated/interpolation_output/kriging.nc
```

The NetCDF file contains:

```text
Dimensions:
    time
    lat
    lon

Variable:
    interpolated_values

Units:
    mm day-1
```

The latitude and longitude dimensions correspond to the regular 0.1° interpolation grid.

The time dimension contains all successfully generated daily fields.

The output metadata also records the principal interpolation settings, including:

- wet/dry threshold;
- number of variogram bins;
- minimum number of station pairs per bin;
- minimum number of stations required for Kriging;
- minimum number of rainy stations required for occurrence interpolation;
- maximum accepted condition number;
- IDW fallback power.

## `run_kg.sh`

### Purpose

`run_kg.sh` is the SLURM launcher used to execute the complete Kriging workflow on the HPC system.

### Resources

The submitted job requests:

```text
1 task
8 CPUs per task
64 GB memory
24-hour wall time
```

The interpolation is executed inside the:

```text
gridded_dataset
```

Conda environment.

### Execution

For the complete study period, the launcher runs:

```text
1979-01-01 to 2014-12-31
```

using:

```bash
python kriging.py \
    --start_date 1979-01-01 \
    --end_date 2014-12-31 \
    --output_file kriging.nc
```

The output path can also be controlled through:

```text
KRIGING_OUTPUT_FILE
```

If this environment variable is not defined, the default output filename is:

```text
kriging.nc
```

## Workflow summary

```text
Station observations
        │
        ▼
Quality control and validation-station exclusion
        │
        ▼
Daily station subset
        │
        ├──── all stations dry ─────► zero precipitation grid
        │
        ▼
Experimental variogram
for precipitation amount
        │
        ▼
Exponential variogram fitting
        │
        ▼
Universal Kriging
of precipitation amount
        │
        ▼
Binary wet/dry indicator
        │
        ▼
Experimental variogram
for occurrence
        │
        ▼
Exponential variogram fitting
        │
        ▼
Universal Kriging
of the binary wet/dry indicator
        │
        ▼
0.5 threshold
        │
        ▼
Binary wet/dry mask
        │
        ▼
Precipitation amount × wet/dry mask
        │
        ▼
Final daily precipitation field
        │
        ▼
NetCDF output
```

When any required Kriging stage cannot be completed reliably, IDW with a distance power of 2 is used to generate the corresponding daily precipitation field.
