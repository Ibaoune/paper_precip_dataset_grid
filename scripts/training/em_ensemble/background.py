#!/usr/bin/env python3
"""Monthly full 2D Thin-Plate Spline (TPS) background field for EM-ENS-V1.

Reuses `monthly_totals.py` and `grid.py` to fit a single monthly full 2D TPS
background without elevation following Cornes et al. (2018), powered by R
`fields::Tps` (`R-bundle-CRAN/2024.11-foss-2024a`):

- fits directly on complete monthly precipitation totals (mm/month, no square-root
  transform, including ERA5 auxiliary points and excluding validation stations);
- uses automatic GCV smoothing selection (`m = 2`, `method = "GCV"`, `GCV = TRUE`,
  `cost = 1.1`, `scale.type = "unscaled"`, `lon.lat = FALSE`, lon/lat in degrees);
- predicts with the exact same fitted model on the native 0.1-degree grid
  (161 x 171 = 27 531 pixels) and at all available station sites for that month
  (including stations whose monthly record is incomplete);
- verifies Python <-> R longitude/latitude ordering and C-order 1D/2D grid
  reconstruction;
- preserves raw and zero-clamped non-negative predictions separately;
- keeps all daily observations strictly untouched;
- saves outputs in a dedicated non-Git EM-ENS-V1 directory.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd

try:
    from scripts.training.em_ensemble.grid import NativeGrid, build_native_grid
    from scripts.training.em_ensemble.monthly_totals import (
        MonthlyTotalsResult,
        compute_monthly_totals,
    )
    from scripts.training.em_ensemble.prepare_data import (
        DEFAULT_CONFIG_PATH,
        PROJECT_ROOT,
        DataIntegrityError,
        load_config,
    )
except ModuleNotFoundError:
    from grid import NativeGrid, build_native_grid  # type: ignore[no-redef]
    from monthly_totals import (  # type: ignore[no-redef]
        MonthlyTotalsResult,
        compute_monthly_totals,
    )
    from prepare_data import (  # type: ignore[no-redef]
        DEFAULT_CONFIG_PATH,
        PROJECT_ROOT,
        DataIntegrityError,
        load_config,
    )


DEFAULT_R_SCRIPT_PATH = Path(__file__).resolve().with_name("background.R")


@dataclass
class MonthlyBackgroundResult:
    """Container for fitted monthly TPS background fields, station diagnostics, and metadata."""

    year: int
    month: int
    monthly_totals: MonthlyTotalsResult
    grid: NativeGrid
    grid_raw_2d: np.ndarray
    grid_nonneg_2d: np.ndarray
    station_diagnostics: pd.DataFrame
    model_parameters: dict[str, Any]
    summary_statistics: dict[str, Any]
    output_paths: dict[str, Path]


def validate_tps_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate and extract EM-ENS-V1 monthly TPS parameters from config."""
    if config.get("features", {}).get("use_elevation", False):
        raise ValueError("EM-ENS-V1 monthly TPS requires features.use_elevation = false.")

    mb_cfg = config.get("monthly_background", {})
    transform = str(mb_cfg.get("transform", "none"))
    if transform != "none":
        raise ValueError(
            f"EM-ENS-V1 monthly TPS requires monthly_background.transform='none', got '{transform}'."
        )

    tps_cfg = mb_cfg.get("tps")
    if not isinstance(tps_cfg, dict):
        raise ValueError("Missing 'monthly_background.tps' section in configuration.")

    if tps_cfg.get("use_elevation", False):
        raise ValueError("monthly_background.tps.use_elevation must be false.")

    engine = str(tps_cfg.get("engine", ""))
    if engine != "fields::Tps":
        raise ValueError(f"Expected monthly_background.tps.engine='fields::Tps', got '{engine}'.")

    coord_order = list(tps_cfg.get("coordinate_order", []))
    if coord_order != ["Longitude", "Latitude"]:
        raise ValueError(
            f"Expected coordinate_order=['Longitude', 'Latitude'], got {coord_order}."
        )

    coord_units = str(tps_cfg.get("coordinate_units", ""))
    if coord_units != "degrees":
        raise ValueError(f"Expected coordinate_units='degrees', got '{coord_units}'.")

    if tps_cfg.get("lambda") is not None:
        raise ValueError(
            "monthly_background.tps.lambda must be null so GCV selects lambda automatically."
        )

    method = str(tps_cfg.get("method", ""))
    if method != "GCV":
        raise ValueError(f"Expected monthly_background.tps.method='GCV', got '{method}'.")

    if not bool(tps_cfg.get("GCV", False)):
        raise ValueError("monthly_background.tps.GCV must be true.")

    scale_type = str(tps_cfg.get("scale_type", ""))
    if scale_type != "unscaled":
        raise ValueError(
            f"Expected monthly_background.tps.scale_type='unscaled', got '{scale_type}'."
        )

    if bool(tps_cfg.get("lon_lat", True)):
        raise ValueError("Expected monthly_background.tps.lon_lat=false.")

    m_val = int(tps_cfg.get("m", 0))
    if m_val != 2:
        raise ValueError(f"Expected monthly_background.tps.m=2, got {m_val}.")

    cost_val = float(tps_cfg.get("cost", 0.0))
    if cost_val <= 0.0:
        raise ValueError(f"monthly_background.tps.cost must be positive, got {cost_val}.")

    return {
        "engine": engine,
        "language": str(tps_cfg.get("language", "R")),
        "r_package": str(tps_cfg.get("r_package", "fields")),
        "r_module": str(tps_cfg.get("r_module", "R-bundle-CRAN/2024.11-foss-2024a")),
        "m": m_val,
        "method": method,
        "GCV": True,
        "cost": cost_val,
        "scale_type": scale_type,
        "lon_lat": False,
        "coordinate_order": coord_order,
        "coordinate_units": coord_units,
        "lambda": None,
        "use_elevation": False,
        "transform": transform,
        "clamp_negative_to_zero": bool(tps_cfg.get("clamp_negative_to_zero", True)),
    }


def resolve_monthly_output_dir(
    config: dict[str, Any],
    year: int,
    month: int,
    output_dir: str | Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Resolve dedicated non-Git output directory for a monthly TPS background run."""
    if output_dir is not None:
        target = Path(output_dir).expanduser()
        if not target.is_absolute():
            target = (project_root / target).resolve()
        return target

    out_cfg = config.get("outputs", {})
    root_rel = out_cfg.get("root_dir", "data/generated/em_ensemble_v1")
    subdir = out_cfg.get("monthly_background_subdir", "monthly_background")
    base = Path(root_rel)
    if not base.is_absolute():
        base = project_root / base
    return (base / subdir / f"{year:04d}_{month:02d}").resolve()


def _run_r_background_engine(
    work_dir: Path,
    r_script: Path,
    r_module: str | None,
) -> dict[str, Any]:
    """Execute `background.R` under the configured EasyBuild R module."""
    if not r_script.exists():
        raise FileNotFoundError(f"R TPS script not found: {r_script}")

    q_script = shlex.quote(str(r_script.resolve()))
    q_work = shlex.quote(str(work_dir.resolve()))

    if r_module:
        q_mod = shlex.quote(r_module)
        bash_cmd = (
            "if [ -f /etc/profile ]; then source /etc/profile >/dev/null 2>&1; fi; "
            f"if type module >/dev/null 2>&1; then module load {q_mod} >/dev/null 2>&1; fi; "
            f"Rscript --vanilla {q_script} {q_work}"
        )
    else:
        bash_cmd = f"Rscript --vanilla {q_script} {q_work}"

    t0 = time.perf_counter()
    proc = subprocess.run(
        ["bash", "-lc", bash_cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    wall_sec = time.perf_counter() - t0

    if proc.returncode != 0:
        raise RuntimeError(
            "R fields::Tps execution failed "
            f"(exit code {proc.returncode}).\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    diag_path = work_dir / "model_diagnostics.json"
    if not diag_path.exists():
        raise RuntimeError(
            f"R script succeeded but did not produce {diag_path}.\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    with diag_path.open("r", encoding="utf-8") as fh:
        diagnostics = json.load(fh)

    diagnostics["python_subprocess_wall_sec"] = float(wall_sec)
    if proc.stderr.strip():
        diagnostics["r_stderr"] = proc.stderr.strip()
    return diagnostics


def _grid_distribution_stats(field_2d: np.ndarray, include_negative_stats: bool) -> dict[str, Any]:
    """Compute aggregated spatial statistics and percentiles on a 2D grid field."""
    arr = np.asarray(field_2d, dtype=np.float64).ravel()
    n_cells = int(arr.size)
    finite_mask = np.isfinite(arr)
    n_nonfinite = int(n_cells - np.sum(finite_mask))
    finite_vals = arr[finite_mask]

    probs = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    q01, q05, q10, q25, q50, q75, q90, q95, q99 = np.quantile(finite_vals, probs)

    stats: dict[str, Any] = {
        "n_cells": n_cells,
        "n_nonfinite": n_nonfinite,
        "min": float(np.min(finite_vals)),
        "p01": float(q01),
        "p05": float(q05),
        "p10": float(q10),
        "p25": float(q25),
        "median": float(q50),
        "mean": float(np.mean(finite_vals)),
        "std": float(np.std(finite_vals, ddof=1)) if finite_vals.size > 1 else 0.0,
        "p75": float(q75),
        "p90": float(q90),
        "p95": float(q95),
        "p99": float(q99),
        "max": float(np.max(finite_vals)),
    }

    if include_negative_stats:
        neg_mask = finite_vals < 0.0
        n_neg = int(np.sum(neg_mask))
        stats["n_negative_pixels"] = n_neg
        stats["pct_negative_pixels"] = float(100.0 * n_neg / n_cells) if n_cells > 0 else 0.0
        stats["min_negative_value_mm"] = float(np.min(finite_vals[neg_mask])) if n_neg > 0 else None
    else:
        zero_mask = np.isclose(finite_vals, 0.0, atol=1e-12)
        n_zero = int(np.sum(zero_mask))
        stats["n_zero_pixels"] = n_zero
        stats["pct_zero_pixels"] = float(100.0 * n_zero / n_cells) if n_cells > 0 else 0.0

    return stats


def _compute_fitting_metrics(
    obs: np.ndarray,
    pred: np.ndarray,
) -> dict[str, float | int | None]:
    """Compute in-sample fitting metrics (strictly distinct from independent validation).

    Sign conventions:
    - residual = observed - predicted
    - bias = mean(predicted - observed) = -mean(residual)
    """
    obs_arr = np.asarray(obs, dtype=np.float64)
    pred_arr = np.asarray(pred, dtype=np.float64)
    n = int(obs_arr.size)
    if n == 0:
        return {
            "n": 0,
            "rmse_mm": None,
            "mae_mm": None,
            "bias_pred_minus_obs_mm": None,
            "mean_residual_obs_minus_pred_mm": None,
            "residual_std_mm": None,
            "min_residual_mm": None,
            "max_residual_mm": None,
            "pearson_r": None,
            "r2": None,
            "n_negative_fitted": 0,
        }

    diff_pred_minus_obs = pred_arr - obs_arr
    residuals = obs_arr - pred_arr
    rmse = float(np.sqrt(np.mean(diff_pred_minus_obs**2)))
    mae = float(np.mean(np.abs(diff_pred_minus_obs)))
    bias = float(np.mean(diff_pred_minus_obs))
    mean_res = float(np.mean(residuals))
    res_std = float(np.std(residuals, ddof=1)) if n > 1 else 0.0

    if n > 1 and np.std(obs_arr) > 0.0 and np.std(pred_arr) > 0.0:
        pearson_r = float(np.corrcoef(obs_arr, pred_arr)[0, 1])
    else:
        pearson_r = None

    ss_tot = float(np.sum((obs_arr - np.mean(obs_arr)) ** 2))
    ss_res = float(np.sum(residuals**2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else None

    return {
        "n": n,
        "rmse_mm": rmse,
        "mae_mm": mae,
        "bias_pred_minus_obs_mm": bias,
        "mean_residual_obs_minus_pred_mm": mean_res,
        "residual_std_mm": res_std,
        "min_residual_mm": float(np.min(residuals)),
        "max_residual_mm": float(np.max(residuals)),
        "pearson_r": pearson_r,
        "r2": r2,
        "n_negative_fitted": int(np.sum(pred_arr < 0.0)),
    }


def _summarize_incomplete_predictions(sub_df: pd.DataFrame) -> dict[str, Any]:
    """Return aggregated summary of TPS predictions at incomplete-month sites."""
    n = int(len(sub_df))
    if n == 0:
        return {
            "count": 0,
            "n_nonfinite": 0,
            "n_negative_raw": 0,
            "raw_mm": None,
            "nonneg_mm": None,
        }

    raw = sub_df["fitted_raw_mm"].to_numpy(dtype=np.float64)
    nonneg = sub_df["fitted_nonneg_mm"].to_numpy(dtype=np.float64)
    return {
        "count": n,
        "n_nonfinite": int(np.sum(~np.isfinite(raw)) + np.sum(~np.isfinite(nonneg))),
        "n_negative_raw": int(np.sum(raw < 0.0)),
        "raw_mm": {
            "min": float(np.min(raw)),
            "median": float(np.median(raw)),
            "mean": float(np.mean(raw)),
            "max": float(np.max(raw)),
        },
        "nonneg_mm": {
            "min": float(np.min(nonneg)),
            "median": float(np.median(nonneg)),
            "mean": float(np.mean(nonneg)),
            "max": float(np.max(nonneg)),
        },
    }


def save_background_outputs(
    year: int,
    month: int,
    grid: NativeGrid,
    grid_raw_2d: np.ndarray,
    grid_nonneg_2d: np.ndarray,
    station_diagnostics: pd.DataFrame,
    model_parameters: dict[str, Any],
    summary_statistics: dict[str, Any],
    output_dir: Path,
) -> dict[str, Path]:
    """Write NetCDF background, station diagnostics CSV, model params JSON, and summary JSON."""
    import xarray as xr

    output_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{year:04d}_{month:02d}"

    nc_path = output_dir / f"em_ens_v1_monthly_tps_background_{tag}.nc"
    stations_path = output_dir / f"station_diagnostics_{tag}.csv"
    params_path = output_dir / f"model_parameters_{tag}.json"
    summary_path = output_dir / f"summary_statistics_{tag}.json"

    neg_mask_2d = (grid_raw_2d < 0.0).astype(np.int8)

    ds = xr.Dataset(
        data_vars={
            "precip_background_raw": (
                ("lat", "lon"),
                np.asarray(grid_raw_2d, dtype=np.float64),
                {
                    "long_name": "Raw full 2D TPS monthly precipitation background before zero clamping",
                    "units": "mm/month",
                    "description": "Direct R fields::Tps prediction without lower-bound clamping.",
                },
            ),
            "precip_background_nonneg": (
                ("lat", "lon"),
                np.asarray(grid_nonneg_2d, dtype=np.float64),
                {
                    "long_name": "Non-negative full 2D TPS monthly precipitation background clamped at zero",
                    "units": "mm/month",
                    "description": "max(0, precip_background_raw).",
                },
            ),
            "is_negative_raw": (
                ("lat", "lon"),
                neg_mask_2d,
                {
                    "long_name": "Indicator of negative raw TPS predictions (1=negative, 0=non-negative)",
                    "units": "1",
                },
            ),
        },
        coords={
            "lat": (
                "lat",
                np.asarray(grid.lats, dtype=np.float64),
                {
                    "standard_name": "latitude",
                    "long_name": "latitude",
                    "units": "degrees_north",
                },
            ),
            "lon": (
                "lon",
                np.asarray(grid.lons, dtype=np.float64),
                {
                    "standard_name": "longitude",
                    "long_name": "longitude",
                    "units": "degrees_east",
                },
            ),
        },
        attrs={
            "title": f"EM-ENS-V1 monthly TPS precipitation background ({year:04d}-{month:02d})",
            "version": "EM-ENS-V1",
            "methodology": "Cornes et al. (2018) full 2D thin-plate spline monthly background without elevation",
            "year": int(year),
            "month": int(month),
            "use_elevation": "false",
            "transform": "none",
            "engine": str(model_parameters["engine"]),
            "r_version": str(model_parameters["r_version"]),
            "fields_version": str(model_parameters["fields_version"]),
            "tps_m": int(model_parameters["m"]),
            "tps_method": str(model_parameters["method"]),
            "tps_GCV": "TRUE" if model_parameters["GCV"] else "FALSE",
            "tps_cost": float(model_parameters["cost"]),
            "tps_scale_type": str(model_parameters["scale_type"]),
            "tps_lon_lat": "TRUE" if model_parameters["lon_lat"] else "FALSE",
            "tps_coordinate_order": "Longitude, Latitude",
            "tps_coordinate_units": "degrees",
            "tps_lambda": float(model_parameters["lambda"]),
            "tps_eff_df": float(model_parameters["eff_df"]),
            "tps_gcv_score": float(model_parameters["gcv_score"]),
            "tps_boundary_optimum": "TRUE"
            if model_parameters["warning_table_gcv"]["boundary_optimum"]
            else "FALSE",
            "n_fit_stations": int(model_parameters["n_fit_stations"]),
            "n_eval_stations": int(model_parameters["n_eval_stations"]),
            "n_negative_pixels_raw": int(
                summary_statistics["grid_raw_stats_mm"]["n_negative_pixels"]
            ),
            "pct_negative_pixels_raw": float(
                summary_statistics["grid_raw_stats_mm"]["pct_negative_pixels"]
            ),
            "diagnostic_note": (
                "Station RMSE, MAE, bias, and correlation are in-sample fitting diagnostics "
                "on complete fitting stations, not independent validation metrics."
            ),
        },
    )

    encoding = {
        "lat": {"dtype": "float64"},
        "lon": {"dtype": "float64"},
        "precip_background_raw": {"dtype": "float64", "zlib": True, "complevel": 4},
        "precip_background_nonneg": {"dtype": "float64", "zlib": True, "complevel": 4},
        "is_negative_raw": {"dtype": "int8", "zlib": True, "complevel": 4},
    }
    ds.to_netcdf(nc_path, engine="netcdf4", encoding=encoding)
    ds.close()

    station_diagnostics.to_csv(stations_path, index=False)

    with params_path.open("w", encoding="utf-8") as fh:
        json.dump(model_parameters, fh, indent=2, sort_keys=False)

    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary_statistics, fh, indent=2, sort_keys=False)

    return {
        "netcdf": nc_path,
        "station_diagnostics": stations_path,
        "model_parameters": params_path,
        "summary_statistics": summary_path,
    }


def fit_monthly_tps_background_from_monthly(
    monthly_result: MonthlyTotalsResult,
    grid: NativeGrid,
    config: dict[str, Any],
    output_dir: str | Path | None = None,
    save_outputs: bool = True,
    r_script_path: Path = DEFAULT_R_SCRIPT_PATH,
    project_root: Path = PROJECT_ROOT,
) -> MonthlyBackgroundResult:
    """Fit a single monthly full 2D TPS from `MonthlyTotalsResult` and `NativeGrid`."""
    if not monthly_result.prepared.integrity.is_valid_for_modeling:
        raise DataIntegrityError(
            "Cannot fit monthly TPS background from invalid prepared station data.",
            report=monthly_result.prepared.integrity,
        )

    tps_params = validate_tps_config(config)
    all_monthly = monthly_result.all_monthly
    bg_monthly = monthly_result.background_monthly

    if all_monthly.empty or bg_monthly.empty:
        raise DataIntegrityError(
            "No complete station-months available to fit the monthly TPS background.",
            report=monthly_result.prepared.integrity,
        )

    ym_pairs = all_monthly[["Year", "Month"]].drop_duplicates()
    if len(ym_pairs) != 1:
        pairs_list = [tuple(int(v) for v in row) for row in ym_pairs.to_numpy()]
        raise ValueError(
            "Monthly TPS background expects exactly one (Year, Month) slice, "
            f"found {len(ym_pairs)}: {pairs_list}."
        )
    year = int(ym_pairs.iloc[0]["Year"])
    month = int(ym_pairs.iloc[0]["Month"])

    if all_monthly["Station"].duplicated().any():
        raise DataIntegrityError(
            "Duplicate station identifiers found in single-month evaluation table.",
            report=monthly_result.prepared.integrity,
        )

    # Deterministic ordering for exact reproducibility
    fit_df = bg_monthly.sort_values("Station").reset_index(drop=True).copy()
    eval_df = all_monthly.sort_values("Station").reset_index(drop=True).copy()

    # Grid coordinates ordered explicitly as [Longitude, Latitude] in C-order
    grid_lon_lat = grid.coords_lon_lat
    grid_df = pd.DataFrame(
        {
            "grid_index": np.arange(grid.n_cells, dtype=np.int64),
            "Longitude": grid_lon_lat[:, 0],
            "Latitude": grid_lon_lat[:, 1],
        }
    )

    with tempfile.TemporaryDirectory(prefix="em_ens_v1_tps_") as tmp:
        work_dir = Path(tmp)
        with (work_dir / "params.json").open("w", encoding="utf-8") as fh:
            json.dump(tps_params, fh, indent=2)

        fit_df[
            ["Station", "Longitude", "Latitude", "monthly_total_mm", "is_era5", "station_type"]
        ].to_csv(work_dir / "fit_stations.csv", index=False, float_format="%.17g")

        eval_df[
            ["Station", "Longitude", "Latitude", "selected_for_tps", "is_era5", "station_type"]
        ].to_csv(work_dir / "eval_stations.csv", index=False, float_format="%.17g")

        grid_df.to_csv(work_dir / "grid_coords.csv", index=False, float_format="%.17g")

        model_parameters = _run_r_background_engine(
            work_dir=work_dir,
            r_script=r_script_path,
            r_module=tps_params["r_module"],
        )

        station_pred_df = pd.read_csv(
            work_dir / "station_predictions.csv",
            dtype={"Station": str},
        )
        grid_pred_df = pd.read_csv(work_dir / "grid_predictions.csv")

    # ------------------------------------------------------------------
    # Strict Python <-> R ordering and spatial consistency verification
    # ------------------------------------------------------------------
    if len(station_pred_df) != len(eval_df):
        raise RuntimeError(
            f"Station prediction count mismatch: expected {len(eval_df)}, got {len(station_pred_df)}."
        )
    if station_pred_df["Station"].tolist() != eval_df["Station"].tolist():
        raise RuntimeError("Station ordering mismatch between Python input and R predictions.")
    if not (
        np.allclose(
            station_pred_df["Longitude"].to_numpy(dtype=np.float64),
            eval_df["Longitude"].to_numpy(dtype=np.float64),
            rtol=0.0,
            atol=1e-12,
        )
        and np.allclose(
            station_pred_df["Latitude"].to_numpy(dtype=np.float64),
            eval_df["Latitude"].to_numpy(dtype=np.float64),
            rtol=0.0,
            atol=1e-12,
        )
    ):
        raise RuntimeError("Station lon/lat coordinate mismatch between Python and R.")

    if len(grid_pred_df) != grid.n_cells:
        raise RuntimeError(
            f"Grid prediction count mismatch: expected {grid.n_cells}, got {len(grid_pred_df)}."
        )
    returned_idx = grid_pred_df["grid_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(returned_idx, np.arange(grid.n_cells, dtype=np.int64)):
        raise RuntimeError("Grid index ordering mismatch between Python and R.")
    if not (
        np.allclose(
            grid_pred_df["Longitude"].to_numpy(dtype=np.float64),
            grid_lon_lat[:, 0],
            rtol=0.0,
            atol=1e-12,
        )
        and np.allclose(
            grid_pred_df["Latitude"].to_numpy(dtype=np.float64),
            grid_lon_lat[:, 1],
            rtol=0.0,
            atol=1e-12,
        )
    ):
        raise RuntimeError("Grid lon/lat coordinate mismatch between Python and R.")

    pred_grid_raw_flat = grid_pred_df["pred_raw_mm"].to_numpy(dtype=np.float64)
    pred_grid_nonneg_flat = grid_pred_df["pred_nonneg_mm"].to_numpy(dtype=np.float64)
    pred_sta_raw = station_pred_df["pred_raw_mm"].to_numpy(dtype=np.float64)
    pred_sta_nonneg = station_pred_df["pred_nonneg_mm"].to_numpy(dtype=np.float64)

    if not (
        np.all(np.isfinite(pred_grid_raw_flat))
        and np.all(np.isfinite(pred_grid_nonneg_flat))
        and np.all(np.isfinite(pred_sta_raw))
        and np.all(np.isfinite(pred_sta_nonneg))
    ):
        raise RuntimeError("Non-finite TPS predictions detected after R <-> Python transfer.")

    if not np.allclose(pred_grid_nonneg_flat, np.maximum(pred_grid_raw_flat, 0.0), rtol=0.0, atol=1e-12):
        raise RuntimeError("Inconsistent non-negative clamping on grid predictions.")
    if not np.allclose(pred_sta_nonneg, np.maximum(pred_sta_raw, 0.0), rtol=0.0, atol=1e-12):
        raise RuntimeError("Inconsistent non-negative clamping on station predictions.")

    grid_raw_2d = grid.reshape_to_2d(pred_grid_raw_flat)
    grid_nonneg_2d = grid.reshape_to_2d(pred_grid_nonneg_flat)

    # Verify exact C-order 2D reconstruction against flat corners
    assert grid_raw_2d[0, 0] == pred_grid_raw_flat[0]
    assert grid_raw_2d[0, -1] == pred_grid_raw_flat[grid.n_lon - 1]
    assert grid_raw_2d[-1, 0] == pred_grid_raw_flat[(grid.n_lat - 1) * grid.n_lon]
    assert grid_raw_2d[-1, -1] == pred_grid_raw_flat[-1]

    # Build station diagnostics table for all available sites (complete + incomplete)
    station_diag = eval_df.rename(
        columns={"monthly_total_mm": "observed_monthly_total_mm"}
    ).copy()
    station_diag["fitted_raw_mm"] = pred_sta_raw
    station_diag["fitted_nonneg_mm"] = pred_sta_nonneg
    station_diag["is_negative_fitted_raw"] = pred_sta_raw < 0.0

    # Residuals are defined strictly for complete fitting station-months
    # (incomplete stations have only partial-month observed totals -> NaN residual)
    is_fit = station_diag["selected_for_tps"].to_numpy(dtype=bool)
    res_raw = np.full(len(station_diag), np.nan, dtype=np.float64)
    res_nonneg = np.full(len(station_diag), np.nan, dtype=np.float64)
    obs_all = station_diag["observed_monthly_total_mm"].to_numpy(dtype=np.float64)
    res_raw[is_fit] = obs_all[is_fit] - pred_sta_raw[is_fit]
    res_nonneg[is_fit] = obs_all[is_fit] - pred_sta_nonneg[is_fit]
    station_diag["residual_raw_mm"] = res_raw
    station_diag["residual_nonneg_mm"] = res_nonneg

    # Aggregated diagnostics (confidentiality-safe)
    fit_rows = station_diag.loc[station_diag["selected_for_tps"]]
    fit_phys = fit_rows.loc[~fit_rows["is_era5"]]
    fit_era5 = fit_rows.loc[fit_rows["is_era5"]]
    inc_rows = station_diag.loc[~station_diag["selected_for_tps"]]

    model_parameters["year"] = year
    model_parameters["month"] = month
    model_parameters["r_module"] = tps_params["r_module"]
    model_parameters["coord_order_verified"] = True
    model_parameters["grid_shape"] = [grid.n_lat, grid.n_lon]

    rep = monthly_result.prepared.integrity
    summary_statistics: dict[str, Any] = {
        "version": "EM-ENS-V1",
        "year": year,
        "month": month,
        "use_elevation": False,
        "transform": "none",
        "station_counts": {
            "available_total": int(len(station_diag)),
            "fit_complete_total": int(len(fit_rows)),
            "fit_physical": int(len(fit_phys)),
            "fit_era5": int(len(fit_era5)),
            "incomplete_evaluated": int(len(inc_rows)),
            "validation_stations_configured": int(rep.validation_stations_configured),
            "validation_stations_excluded": int(rep.validation_stations_found),
            "daily_rows_preserved": int(len(monthly_result.daily_data)),
        },
        "model_selection": {
            "lambda": model_parameters["lambda"],
            "eff_df": model_parameters["eff_df"],
            "gcv_score": model_parameters["gcv_score"],
            "gcv_score_units": "(mm/month)^2",
            "gcv_score_definition": (
                "Penalized Generalized Cross-Validation criterion minimized to select lambda: "
                "MSE / [1 - (cost * (EDF - nt) + nt) / n]^2"
            ),
            "tau_hat_gcv": model_parameters["tau_hat_gcv"],
            "tau_hat_gcv_units": "mm/month",
            "tau_hat_gcv_definition": (
                "GCV-based residual standard deviation (nugget SD) estimate: "
                "sqrt(RSS / (n - EDF)), distinct from gcv_score"
            ),
            "rho_hat": model_parameters["rho_hat"],
            "sigma_hat": model_parameters["sigma_hat"],
            "boundary_optimum": model_parameters["warning_table_gcv"]["boundary_optimum"],
            "boundary_side": model_parameters["warning_table_gcv"]["boundary_side"],
            "warning_table_warning": model_parameters["warning_table_gcv"]["warning"],
            "warning_table_refine": model_parameters["warning_table_gcv"]["refine"],
            "n_r_warnings": len(model_parameters["r_warnings"]),
            "r_warnings": model_parameters["r_warnings"],
            "max_abs_fit_vs_predict_diff": model_parameters["max_abs_fit_vs_predict_diff"],
            "timing_sec": {
                **model_parameters["timing_sec"],
                "python_subprocess_wall": model_parameters["python_subprocess_wall_sec"],
            },
        },
        "grid_raw_stats_mm": _grid_distribution_stats(grid_raw_2d, include_negative_stats=True),
        "grid_nonneg_stats_mm": _grid_distribution_stats(
            grid_nonneg_2d, include_negative_stats=False
        ),
        "in_sample_fitting_diagnostics": {
            "diagnostic_scope": "in_sample_fitting_only_not_independent_validation",
            "residual_definition": "observed_monthly_total_mm - fitted_mm",
            "bias_definition": "mean(fitted_mm - observed_monthly_total_mm)",
            "raw": {
                "all_fit": _compute_fitting_metrics(
                    fit_rows["observed_monthly_total_mm"].to_numpy(),
                    fit_rows["fitted_raw_mm"].to_numpy(),
                ),
                "physical_fit": _compute_fitting_metrics(
                    fit_phys["observed_monthly_total_mm"].to_numpy(),
                    fit_phys["fitted_raw_mm"].to_numpy(),
                ),
                "era5_fit": _compute_fitting_metrics(
                    fit_era5["observed_monthly_total_mm"].to_numpy(),
                    fit_era5["fitted_raw_mm"].to_numpy(),
                ),
            },
            "nonneg": {
                "all_fit": _compute_fitting_metrics(
                    fit_rows["observed_monthly_total_mm"].to_numpy(),
                    fit_rows["fitted_nonneg_mm"].to_numpy(),
                ),
                "physical_fit": _compute_fitting_metrics(
                    fit_phys["observed_monthly_total_mm"].to_numpy(),
                    fit_phys["fitted_nonneg_mm"].to_numpy(),
                ),
                "era5_fit": _compute_fitting_metrics(
                    fit_era5["observed_monthly_total_mm"].to_numpy(),
                    fit_era5["fitted_nonneg_mm"].to_numpy(),
                ),
            },
        },
        "incomplete_stations_prediction_summary": _summarize_incomplete_predictions(inc_rows),
    }

    output_paths: dict[str, Path] = {}
    if save_outputs:
        resolved_out = resolve_monthly_output_dir(
            config=config,
            year=year,
            month=month,
            output_dir=output_dir,
            project_root=project_root,
        )
        output_paths = save_background_outputs(
            year=year,
            month=month,
            grid=grid,
            grid_raw_2d=grid_raw_2d,
            grid_nonneg_2d=grid_nonneg_2d,
            station_diagnostics=station_diag,
            model_parameters=model_parameters,
            summary_statistics=summary_statistics,
            output_dir=resolved_out,
        )

    return MonthlyBackgroundResult(
        year=year,
        month=month,
        monthly_totals=monthly_result,
        grid=grid,
        grid_raw_2d=grid_raw_2d,
        grid_nonneg_2d=grid_nonneg_2d,
        station_diagnostics=station_diag,
        model_parameters=model_parameters,
        summary_statistics=summary_statistics,
        output_paths=output_paths,
    )


def run_monthly_tps_background(
    config: dict[str, Any] | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    input_csv: str | Path | None = None,
    dataset_name: str | None = None,
    external_root: str | Path | None = None,
    year: int | None = None,
    month: int | None = None,
    min_completeness_pct: float | None = None,
    output_dir: str | Path | None = None,
    save_outputs: bool = True,
    r_script_path: Path = DEFAULT_R_SCRIPT_PATH,
) -> MonthlyBackgroundResult:
    """Prepare monthly totals, build the native grid, and fit the monthly TPS background."""
    cfg = config if config is not None else load_config(config_path)
    pilot_cfg = cfg.get("pilot", {})
    target_year = int(pilot_cfg.get("year", 2014) if year is None else year)
    target_month = int(pilot_cfg.get("month", 1) if month is None else month)

    monthly_result = compute_monthly_totals(
        config=cfg,
        input_csv=input_csv,
        dataset_name=dataset_name,
        external_root=external_root,
        year=target_year,
        month=target_month,
        min_completeness_pct=min_completeness_pct,
        audit_only=False,
    )
    grid = build_native_grid(config=cfg)
    return fit_monthly_tps_background_from_monthly(
        monthly_result=monthly_result,
        grid=grid,
        config=cfg,
        output_dir=output_dir,
        save_outputs=save_outputs,
        r_script_path=r_script_path,
    )


def format_background_report(result: MonthlyBackgroundResult) -> str:
    """Format an aggregated, confidentiality-safe diagnostic summary."""
    s = result.summary_statistics
    sc = s["station_counts"]
    ms = s["model_selection"]
    gr = s["grid_raw_stats_mm"]
    gn = s["grid_nonneg_stats_mm"]
    fr = s["in_sample_fitting_diagnostics"]["raw"]["all_fit"]
    fn = s["in_sample_fitting_diagnostics"]["nonneg"]["all_fit"]
    inc = s["incomplete_stations_prediction_summary"]

    lines = [
        "=" * 78,
        f"EM-ENS-V1 — MONTHLY FULL 2D TPS BACKGROUND ({result.year:04d}-{result.month:02d}, NO ELEVATION)",
        "=" * 78,
        f"Engine / R / fields     : {result.model_parameters['engine']} | {result.model_parameters['r_version']} | fields {result.model_parameters['fields_version']}",
        f"TPS parameters          : m={result.model_parameters['m']}, method={result.model_parameters['method']}, GCV={result.model_parameters['GCV']}, cost={result.model_parameters['cost']}, scale.type={result.model_parameters['scale_type']}, lon.lat={result.model_parameters['lon_lat']}",
        f"Sites fitted / eval     : {sc['fit_complete_total']} complete ({sc['fit_physical']} physical + {sc['fit_era5']} ERA5) | {sc['available_total']} evaluated ({sc['incomplete_evaluated']} incomplete)",
        f"Validation excluded     : {sc['validation_stations_excluded']}/{sc['validation_stations_configured']} stations | daily rows preserved={sc['daily_rows_preserved']}",
        "-" * 78,
        f"Selected lambda         : {ms['lambda']:.10g}",
        f"Effective df (EDF)      : {ms['eff_df']:.6f}",
        f"GCV score               : {ms['gcv_score']:.6f} (mm/month)^2  [minimized GCV criterion]",
        f"GCV residual SD (tauHat): {ms['tau_hat_gcv']:.6f} mm/month      [sqrt(RSS / (n - EDF))]",
        f"Boundary optimum        : {ms['boundary_optimum']} (side={ms['boundary_side']}, warning={ms['warning_table_warning']}, refine={ms['warning_table_refine']})",
        f"R warnings count        : {ms['n_r_warnings']}",
        f"Fit vs predict max diff : {ms['max_abs_fit_vs_predict_diff']:.3e}",
        f"Timing (sec)            : fit={ms['timing_sec']['fit_tps']:.3f}, pred_sta={ms['timing_sec']['predict_stations']:.3f}, pred_grid={ms['timing_sec']['predict_grid']:.3f}, total_R={ms['timing_sec']['total_r']:.3f}, wall={ms['timing_sec']['python_subprocess_wall']:.3f}",
        "-" * 78,
        f"Grid raw ({gr['n_cells']} px)   : min={gr['min']:.2f}, p05={gr['p05']:.2f}, p25={gr['p25']:.2f}, med={gr['median']:.2f}, mean={gr['mean']:.2f}, p75={gr['p75']:.2f}, p95={gr['p95']:.2f}, max={gr['max']:.2f} mm",
        f"Negative pixels (raw)   : {gr['n_negative_pixels']} / {gr['n_cells']} ({gr['pct_negative_pixels']:.2f}%)",
        f"Grid nonneg ({gn['n_cells']} px): min={gn['min']:.2f}, p05={gn['p05']:.2f}, p25={gn['p25']:.2f}, med={gn['median']:.2f}, mean={gn['mean']:.2f}, p75={gn['p75']:.2f}, p95={gn['p95']:.2f}, max={gn['max']:.2f} mm (zeros={gn['n_zero_pixels']}, {gn['pct_zero_pixels']:.2f}%)",
        "-" * 78,
        "In-sample fitting diagnostics (NOT independent validation):",
        f"  [raw,    n={fr['n']}] RMSE={fr['rmse_mm']:.3f} mm | MAE={fr['mae_mm']:.3f} mm | Bias(pred-obs)={fr['bias_pred_minus_obs_mm']:+.3f} mm | r={fr['pearson_r']:.4f} | R2={fr['r2']:.4f} | neg_fit={fr['n_negative_fitted']}",
        f"  [nonneg, n={fn['n']}] RMSE={fn['rmse_mm']:.3f} mm | MAE={fn['mae_mm']:.3f} mm | Bias(pred-obs)={fn['bias_pred_minus_obs_mm']:+.3f} mm | r={fn['pearson_r']:.4f} | R2={fn['r2']:.4f}",
    ]
    if inc["count"] > 0:
        lines.append(
            f"  [incomplete sites, n={inc['count']}] pred_raw=[{inc['raw_mm']['min']:.2f}..{inc['raw_mm']['max']:.2f}] mm, pred_nonneg=[{inc['nonneg_mm']['min']:.2f}..{inc['nonneg_mm']['max']:.2f}] mm (neg_raw={inc['n_negative_raw']})"
        )
    if ms["n_r_warnings"] > 0:
        lines.append("-" * 78)
        lines.append("R numerical warnings:")
        for w in ms["r_warnings"]:
            lines.append(f"  - {w}")
    if result.output_paths:
        lines.append("-" * 78)
        for key, path in result.output_paths.items():
            lines.append(f"Saved {key:<20s}: {path}")
    lines.append("=" * 78)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fit and predict the EM-ENS-V1 monthly full 2D TPS precipitation "
            "background without elevation using R fields::Tps."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--external-root", type=Path, default=None)
    parser.add_argument("--input-csv", type=Path, default=None)
    parser.add_argument("--year", type=int, default=None)
    parser.add_argument("--month", type=int, choices=range(1, 13), default=None)
    parser.add_argument("--min-completeness-pct", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-save", action="store_true")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    result = run_monthly_tps_background(
        config_path=args.config,
        input_csv=args.input_csv,
        dataset_name=args.dataset,
        external_root=args.external_root,
        year=args.year,
        month=args.month,
        min_completeness_pct=args.min_completeness_pct,
        output_dir=args.output_dir,
        save_outputs=not args.no_save,
    )
    print(format_background_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
