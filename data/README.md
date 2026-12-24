# Data directory

This directory contains the project datasets used across the precipitation gridding workflow. It is organized into three main categories:

- `raw/`: source inputs required before the automated workflow starts.
- `intermediate/`: cleaned station data and regridding products produced during preprocessing and remapping.
- `generated/`: final gridded outputs, regridded datasets, and hydrological simulation results.

The files here are essential for the pipeline described in the project README and reproduction guide. They include station observations, reference precipitation grids, spatial boundaries, elevation data, and generated outputs used for evaluation and hydrological validation.

## Folder layout

```text
data/
├── raw/
├── intermediate/
├── generated/
└── README.md
```

## Typical usage

- Raw inputs are the source data required at the beginning of the analysis.
- Intermediate files are created from preprocessing and regridding steps.
- Generated files are the products used for downstream comparison and evaluation.

All datasets are organized relative to the project root and are consumed by scripts under `scripts/`.
