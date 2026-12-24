# Preprocessing stage: input validation and station cleaning

The preprocessing stage is the first scientific gate in the project. Before any interpolation or machine-learning model is trained, the code verifies that the required source files exist, standardizes the data structure, and removes invalid or non-usable station observations. This stage is responsible for transforming raw meteorological records into a consistent, reproducible daily station dataset that can be consumed by all downstream models.

## Role in the pipeline

The preprocessing stage acts as a data-quality control and preparation block. It does not generate precipitation estimates itself. Instead, it ensures the project starts from a valid dataset and a valid spatial context. This is essential because the later algorithmic models assume station records are complete enough, georeferenced correctly, and within the expected temporal and physical limits.

## Directory contents

```text
scripts/preprocessing/
├── check_project_inputs.py
├── clean_explore_data.py
├── study_area.py
└── README.md
```

## 1. `check_project_inputs.py`

### Purpose
This script performs a mandatory defensive check before all other processing steps. It validates the existence of expected project input files and warns immediately when the project is incomplete.

### The scientific rationale
The code makes the workflow reproducible by refusing to proceed when a required dataset is absent. This is important because the interpolation and postprocessing stages all depend on specific files: station observations, reference grids, shapefiles, elevation rasters, and fold definitions. If any of these are missing, the pipeline would fail later and produce ambiguous errors. This script reduces that risk and makes the project state explicit.

### Inputs
The script checks the following paths:

- `data/raw/stations/ABH_stations_plusziz_and_abhbc.csv`
- `data/raw/Foldes/station_folds3.csv`
- `data/raw/elevation/elevation.tif`
- `data/raw/boundaries/DA_12Region_Shapefiles/DA_REGIONS_12R.shp`
- `data/raw/reference/mswep_1979_2020.nc`
- `data/raw/reference/rr_ens_mean_0.1deg_reg_v31.0e_1979_2014_Morocco.nc`
- `data/raw/bv/`

Optional dataset checked:
- `data/raw/reference/era5_1979_2014.nc`

### Outputs
- Standard output showing each required path as OK or MISSING.
- Exit status failure if any mandatory file is absent.

### Operational details
The script:

1. Determines the project root using the script path.
2. Builds a list of required paths and a list of optional paths.
3. Iterates over every required file and prints whether it exists.
4. Also reports optional files as OK(opt) or MISS(opt).
5. Raises a `SystemExit` if any required file is missing.

This script is a structural validation step, not a statistical analysis stage. It ensures that the computational pipeline is attached to the right data and that no analysis is run on an incomplete dataset.

---

## 2. `clean_explore_data.py`

### Purpose
This is the main data-cleaning script. It reads the raw station precipitation table, identifies invalid or problematic rows, removes unusable entries, and saves a cleaned daily station dataset that is suitable for interpolation.

### Inputs
- Raw station file: `data/raw/stations/ABH_stations_plusziz_and_abhbc.csv`
- Project boundary files: `data/raw/boundaries/`

### Outputs
The script writes:

- `data/intermediate/stations/ABH_cleaned.csv` — cleaned station dataset used by the training workflows.
- `outputs/tables/data_quality_summary.csv` — a summary table documenting the cleaning operations.
- `outputs/figures/Morocco_Stations_MissingDates.png` — a map to visualize the spatial distribution of missing dates and station quality.

### Why this script matters
Station datasets used in precipitation gridding rarely arrive perfectly clean. Observation records may contain spelling inconsistencies, missing coordinates, undefined dates, impossible precipitation values, or duplicated observations. If these issues are not filtered, the spatial interpolation methods will learn from corrupted data and produce unrealistic fields. This script therefore acts as the project’s data-quality control layer.

### Detailed processing pipeline
The script follows a sequence of explicit checks:

1. Data loading and schema validation
   - It loads the CSV with pandas.
   - It verifies the presence of required columns:
     - `Station`
     - `Date`
     - `Precipitation`
     - `Latitude`
     - `Longitude`
   - If required columns are missing, it raises a clear error.

2. Initial data-quality summary
   - It constructs a summary table beginning with the original number of rows.
   - It counts missing values by column.
   - This produces a transparent description of how much raw data quality problems existed before filtering.

3. Removal of excluded stations
   - The script defines a list of forbidden station identifiers: `A` through `J`.
   - These rows are removed from the working dataset.
   - This is a project-specific quality-control rule intended to exclude non-standard or non-valid stations from the analysis.

4. Date parsing and invalid-date detection
   - `Date` is converted to pandas datetime format using `pd.to_datetime(..., errors="coerce")`.
   - Rows with invalid or unrecognized dates are counted and removed.
   - This ensures that every observation is associated with a valid daily timestamp.

5. Numeric conversion of precipitation values
   - The precipitation column is converted to numeric values using `pd.to_numeric(..., errors="coerce")`.
   - Non-numeric values are counted, which is essential because precipitation should be a continuous measurement.
   - These values are then stored in a clean numeric field.

6. Removal of rows with incomplete essential metadata
   - The script checks whether `Station`, `Date`, `Precipitation`, `Latitude`, and `Longitude` are missing.
   - Any row with one or more essential fields missing is removed.
   - This prevents coordinates or station identity from being lost during interpolation.

7. Physically plausible precipitation filtering
   - Precipitation is restricted to the range 0–500 mm/day.
   - The script removes values outside this range using `between` with inclusive bounds.
   - This rejects impossible values that could arise from transcription or sensor problems.

8. Restriction to the study period
   - The script sets the project period from 1979-01-01 to 2014-12-31.
   - Observations outside this interval are removed.
   - This keeps all downstream models aligned with the project’s analysis period.

9. Duplicate detection and elimination
   - The script checks whether duplicate station-day pairs exist.
   - Duplicate station observations on the same day are removed to avoid over-weighting a single measurement.

10. Output writing and reporting
   - The cleaned dataset is saved as `ABH_cleaned.csv`.
   - Summary statistics are saved to `data_quality_summary.csv`.
   - A figure showing station locations and missing-date distribution is generated.
   Figure S1: Spatial distribution of the 217 precipitation stations used to construct the gridded dataset. Colors indicate the percentage of missing daily observations during the 1979–2014 study period.

### Interpretation of the cleaned dataset
The output is a daily station dataset in which the main columns are standardized and physically plausible. It is suitable for spatial interpolation, fold assignment, and downstream gridded product estimation. In other words, the cleaned data are the “analysis-ready” station observations from which all models derive their training signal.

---

## 3. `study_area.py`

### Purpose
This script is a spatial context and visualization tool. It helps define and visualize the study region, including the station network, administrative boundaries, and selected hydrological units.

### Inputs
- Cleaned station dataset: `data/intermediate/stations/ABH_cleaned.csv`
- DEM: `data/raw/elevation/elevation.tif`
- Catchment shapefiles: `data/raw/boundaries/bv/*.shp`
- Morocco regional boundaries: `data/raw/boundaries/DA_12Region_Shapefiles/*.shp`

### Outputs
- Figures in `outputs/figures/` describing the spatial configuration of the study domain.
- Main paper figure: `outputs/figures/Morocco_Stations_MissingDates.png`

### What it does
- Reads the cleaned station table and converts station coordinates into a `GeoDataFrame`.
- Separates station groups with names like `A`–`J` to identify ERA5-related or special-case stations.
- Loads the catchment shapefiles and Moroccan boundary definitions.
- Produces visual maps showing the distribution of stations and the extent of the study region.

Figure 1: Resolution (km) over the zoom area (a) and the topography and location of the meteorological stations along with the four climatic regions (b). The dark blue shading in (a) indicates grid size <=35 km. Adapted from Balhane et al. (2024), HAL Id: hal-04746561.

## Summary of the preprocessing stage

The preprocessing stage is the foundation of the project:

```text
validate inputs
        ↓
clean station observations
        ↓
standardize geospatial and temporal fields
        ↓
produce analysis-ready station data
```

Without this stage, model training would be conducted on structurally inconsistent or invalid data. The preprocessing scripts therefore enforce data integrity, physical plausibility, and reproducibility before the scientific modeling phase begins.
