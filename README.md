# Daily Gridded Precipitation Dataset over Morocco (1979–2014)

Reproducible workflow for generating, harmonizing, and evaluating multi-method daily gridded precipitation datasets over Morocco (1979–2014) from 217 meteorological station observations (ABH), combining four spatial interpolation approaches:

- **E-OBS-style (GAM-TPS)** — Background field, wet/dry occurrence, and Generalized Additive Model with Thin Plate Spline smoothing
- **Universal Kriging** — Geostatistical variogram modeling with linear spatial drift (and IDW fallback)
- **Random Forest Spatial Interpolation (RFSI)** — Nearest-neighbor precipitation/distance features with elevation covariates and CV tuning
- **XGBoost** — Gradient boosted trees for wet/dry occurrence classification and precipitation intensity regression

All products are conservatively regridded onto the MSWEP reference grid (`xESMF`) and evaluated across climatology, extreme indices (CDD, R95p), station/grid statistical diagnostics, multi-model ensemble uncertainty, and hydrological assessment.

---

## Workflow Overview

```text
Raw Inputs (stations, DEM, shapefiles, MSWEP/E-OBS reference)
        │
        ▼
1. Preprocessing         scripts/preprocessing/      (input checks, QC, study area maps)
        │
        ▼
2. Model Training        scripts/training/           (E-OBS, Kriging, RFSI, XGBoost + CV folds)
        │
        ▼
3. Postprocessing        scripts/postprocessing/     (assembly, xESMF regridding, station-month filter)
        │
        ▼
4. Analysis & Figures    scripts/postprocessing/     (climatology, extremes, evaluation, ensemble, hydrology)
```

---

## Repository Structure

```text
paper_dataset_precip/
├── data/                        # Data layout docs only (raw/intermediate/generated data excluded via .gitignore)
│   ├── README.md
│   ├── raw/README.md
│   └── intermediate/README.md
├── environments/                # Conda environment YAML files and setup guide
│   ├── analysis_environment.yml # Conda env: gridded_dataset
│   ├── xesmf_environment.yml    # Conda env: xesmf_env
│   └── README.md
├── jobs/                        # SLURM orchestration scripts (preprocessing, training, postprocessing)
├── scripts/
│   ├── preprocessing/           # Input validation, station QC, and study-area plotting
│   ├── training/                # Spatial interpolation workflows (eobs, kriging, rfsi, xgboost) & CV folds
│   └── postprocessing/          # Assembly, MSWEP regridding, and 11-script analysis suite
├── reproduction_doc/            # Step-by-step HPC reproduction logs and runtime notes
└── outputs/
    ├── figures/                 # Publication-ready figures (PNG)
    └── tables/                  # Statistical summary tables (CSV)
```

> **Excluded from Git:** Large raw/intermediate/generated datasets (`data/`, ~24 GB), NetCDF outputs (`outputs/netcdf/`, `*.nc`), and SLURM execution logs (`outputs/logs/`) are intentionally ignored in `.gitignore`. See [data/README.md](data/README.md) and [data/raw/README.md](data/raw/README.md) for the expected directory structure before running the pipeline.

---

## Environment Setup

Two Conda environments are used (see [environments/README.md](environments/README.md)):

```bash
# 1. Conservative regridding environment (xESMF / ESMF)
conda env create -f environments/xesmf_environment.yml

# 2. Preprocessing, training, analysis, and visualization environment
conda env create -f environments/analysis_environment.yml
```

| Environment name | YAML file | Purpose |
| :--- | :--- | :--- |
| `xesmf_env` | `environments/xesmf_environment.yml` | Conservative regridding onto the MSWEP grid |
| `gridded_dataset` | `environments/analysis_environment.yml` | Preprocessing, model training, analysis, and figures |

---

## Quick Reproduction Guide (SLURM / HPC)

1. **Prepare data directories** following [data/raw/README.md](data/raw/README.md) and create log directories required by SLURM:
   ```bash
   mkdir -p outputs/logs/{eobs,kriging,rfsi,xgboost,analysis}
   ```
2. **Preprocessing** (input validation, station cleaning, study area figures):
   ```bash
   sbatch jobs/preprocessing.sh
   conda run -n gridded_dataset python scripts/preprocessing/study_area.py
   ```
3. **Training** (submits E-OBS, Kriging, RFSI, and XGBoost SLURM jobs):
   ```bash
   sbatch jobs/training.sh
   ```
4. **Postprocessing & Analysis Suite** (assembly, conservative regridding to MSWEP, station-month filtering, and all 11 analysis scripts):
   ```bash
   sbatch jobs/postprocessing.sh
   ```

Detailed per-stage notes, execution times, and cluster parameters are documented in [reproduction_doc/](reproduction_doc/) and in each stage's `README.md` ([preprocessing](scripts/preprocessing/README.md), [training](scripts/training/README.md), [postprocessing](scripts/postprocessing/README.md)).

---

## Key Results & Figures

### Study Area & Station Network

| Study Area, Catchments & Stations | Station Missing-Data Distribution |
| :---: | :---: |
| ![Study Area](outputs/figures/Morocco_Catchments_Stations_with_Zoom.png) | ![Missing Dates](outputs/figures/Morocco_Stations_MissingDates.png) |

### Climatology & Variability (1979–2014)

| Daily Precipitation Standard Deviation | Interannual Coefficient of Variation |
| :---: | :---: |
| ![Daily Std](outputs/figures/climatology/daily_precipitation_std_1979_2014_all_datasets.png) | ![Interannual CV](outputs/figures/climatology/interannual_cv_annual_mean_precipitation_1979_2014.png) |

<details>
<summary><b>Seasonal Mean Daily Precipitation (DJF, MAM, JJA, SON)</b></summary>

| Winter (DJF) | Spring (MAM) |
| :---: | :---: |
| ![DJF](outputs/figures/climatology/seasonal_means/seasonal_mean_DJF_1979_2014.png) | ![MAM](outputs/figures/climatology/seasonal_means/seasonal_mean_MAM_1979_2014.png) |

| Summer (JJA) | Autumn (SON) |
| :---: | :---: |
| ![JJA](outputs/figures/climatology/seasonal_means/seasonal_mean_JJA_1979_2014.png) | ![SON](outputs/figures/climatology/seasonal_means/seasonal_mean_SON_1979_2014.png) |

</details>

### Extreme Precipitation Indices (CDD & R95p)

| Consecutive Dry Days (CDD) | Very Wet Days (R95p Days) |
| :---: | :---: |
| ![CDD](outputs/figures/extreme_indices/climdex_CDD_climatology_1979_2014_all_datasets.png) | ![R95p](outputs/figures/extreme_indices/R95p_days_climatology_1979_2014_all_datasets.png) |

### Model Evaluation & Multi-Model Ensemble

| Taylor Diagram | Annual Cycle (Stations) |
| :---: | :---: |
| ![Taylor Diagram](outputs/figures/evaluation/taylor_diagram_precipitation.png) | ![Annual Cycle](outputs/figures/evaluation/annual_cycle_stations_1979_2014.png) |

| Daily Q–Q Plot (Stations) | Ensemble Mean, Spread & Relative Uncertainty |
| :---: | :---: |
| ![QQ Plot](outputs/figures/evaluation/qqplot_stations_daily_aligned.png) | ![Ensemble](outputs/figures/ensemble/ensemble_mean_spread_relative_uncertainty_1979_2014.png) |

<details>
<summary><b>Seasonal Bias & RMSE Maps vs MSWEP (DJF, MAM, JJA, SON)</b></summary>

| Season | Bias vs MSWEP | RMSE vs MSWEP |
| :---: | :---: | :---: |
| **DJF** | ![DJF Bias](outputs/figures/evaluation/seasonal_rmse_bias/bias_maps_vs_mswep_djf_1979_2014.png) | ![DJF RMSE](outputs/figures/evaluation/seasonal_rmse_bias/rmse_maps_vs_mswep_djf_1979_2014.png) |
| **MAM** | ![MAM Bias](outputs/figures/evaluation/seasonal_rmse_bias/bias_maps_vs_mswep_mam_1979_2014.png) | ![MAM RMSE](outputs/figures/evaluation/seasonal_rmse_bias/rmse_maps_vs_mswep_mam_1979_2014.png) |
| **JJA** | ![JJA Bias](outputs/figures/evaluation/seasonal_rmse_bias/bias_maps_vs_mswep_jja_1979_2014.png) | ![JJA RMSE](outputs/figures/evaluation/seasonal_rmse_bias/rmse_maps_vs_mswep_jja_1979_2014.png) |
| **SON** | ![SON Bias](outputs/figures/evaluation/seasonal_rmse_bias/bias_maps_vs_mswep_son_1979_2014.png) | ![SON RMSE](outputs/figures/evaluation/seasonal_rmse_bias/rmse_maps_vs_mswep_son_1979_2014.png) |

</details>

---

## Summary Tables (`outputs/tables/`)

- [data_quality_summary.csv](outputs/tables/data_quality_summary.csv) — Station cleaning and QC metrics
- [removed_months_summary.csv](outputs/tables/removed_months_summary.csv) — Station-months filtered (<80% completeness)
- [seasonal_bias_rmse_summary_vs_mswep.csv](outputs/tables/seasonal_bias_rmse_summary_vs_mswep.csv) — Seasonal bias and RMSE statistics vs MSWEP
- [station_daily_precipitation_std_1979_2014.csv](outputs/tables/station_daily_precipitation_std_1979_2014.csv) — Station daily precipitation standard deviation
- [station_interannual_cv_annual_mean_precipitation_1979_2014.csv](outputs/tables/station_interannual_cv_annual_mean_precipitation_1979_2014.csv) — Station interannual coefficient of variation
- [stations_climdex_CDD_1979_2014.csv](outputs/tables/stations_climdex_CDD_1979_2014.csv) — Station Consecutive Dry Days (CDD) climatology
- [stations_R95p_days_1979_2014.csv](outputs/tables/stations_R95p_days_1979_2014.csv) — Station R95p very wet days climatology
