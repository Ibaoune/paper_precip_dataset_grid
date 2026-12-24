# Conda Environments

This directory provides the two Conda environments required to reproduce the precipitation gridding, regridding, and evaluation workflow.

## 1. Regridding Environment (`xesmf_env`)

Contains `xESMF` and `ESMF` for conservative regridding onto the MSWEP reference grid:

```bash
conda env create -f environments/xesmf_environment.yml
conda activate xesmf_env
python scripts/postprocessing/regrid_to_mswep.py
```

## 2. Analysis and Visualization Environment (`gridded_dataset`)

Contains the packages required for preprocessing, spatial model training, statistical analysis, and figure generation:

```bash
conda env create -f environments/analysis_environment.yml
conda activate gridded_dataset
python scripts/postprocessing/climatology/average_daily_precip.py
```
