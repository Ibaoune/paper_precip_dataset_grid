#!/usr/bin/env python3
"""Controlled comparison of historical ThinPlateSpline vs GCV-smoothed R fields::Tps.

Applies both TPS engines to strictly identical inputs for a single month:
- identical complete monthly totals (including ERA5 auxiliary points, excluding
  the independent validation stations);
- identical `[Longitude, Latitude]` coordinates in degrees;
- identical native 0.1-degree grid (`161 x 171 = 27 531` cells);
- no elevation and no square-root transformation.

Reuses `ThinPlateSpline` from `scripts/training/eobs/Interpolation_methods.py`
strictly in read-only mode (no historical files modified) and does NOT rely on
historical NetCDF outputs whose station inputs differ.

Compares raw and zero-clamped non-negative fields separately over both the
Moroccan territory (`DA_REGIONS_12R.shp`, WGS84) and the full native grid,
exports a comparative CSV table, JSON report, and NetCDF strictly outside Git,
and leaves daily observations untouched.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

try:
    from scripts.training.em_ensemble.background import (
        DEFAULT_R_SCRIPT_PATH,
        MonthlyBackgroundResult,
        _compute_fitting_metrics,
        _grid_distribution_stats,
        _summarize_incomplete_predictions,
        fit_monthly_tps_background_from_monthly,
        resolve_monthly_output_dir,
    )
    from scripts.training.em_ensemble.grid import NativeGrid, build_native_grid
    from scripts.training.em_ensemble.monthly_totals import (
        MonthlyTotalsResult,
        compute_monthly_totals,
    )
    from scripts.training.em_ensemble.plot_background import (
        _resolve_shapefile_path,
        compute_morocco_mask,
        load_morocco_geometries,
    )
    from scripts.training.em_ensemble.prepare_data import (
        DEFAULT_CONFIG_PATH,
        PROJECT_ROOT,
        DataIntegrityError,
        load_config,
    )
except ModuleNotFoundError:
    from background import (  # type: ignore[no-redef]
        DEFAULT_R_SCRIPT_PATH,
        MonthlyBackgroundResult,
        _compute_fitting_metrics,
        _grid_distribution_stats,
        _summarize_incomplete_predictions,
        fit_monthly_tps_background_from_monthly,
        resolve_monthly_output_dir,
    )
    from grid import NativeGrid, build_native_grid  # type: ignore[no-redef]
    from monthly_totals import (  # type: ignore[no-redef]
        MonthlyTotalsResult,
        compute_monthly_totals,
    )
    from plot_background import (  # type: ignore[no-redef]
        _resolve_shapefile_path,
        compute_morocco_mask,
        load_morocco_geometries,
    )
    from prepare_data import (  # type: ignore[no-redef]
        DEFAULT_CONFIG_PATH,
        PROJECT_ROOT,
        DataIntegrityError,
        load_config,
    )


HISTORICAL_TPS_MODULE_PATH = (
    PROJECT_ROOT / "scripts" / "training" / "eobs" / "Interpolation_methods.py"
)


@dataclass
class ControlledTPSComparisonResult:
    """Results of controlled original-vs-GCV monthly TPS comparison."""

    year: int
    month: int
    monthly_totals: MonthlyTotalsResult
    grid: NativeGrid
    gcv_result: MonthlyBackgroundResult
    orig_raw_2d: np.ndarray
    orig_nonneg_2d: np.ndarray
    diff_raw_2d: np.ndarray
    diff_nonneg_2d: np.ndarray
    orig_station_diagnostics: pd.DataFrame
    morocco_mask: np.ndarray
    comparison_table: pd.DataFrame
    report: dict[str, Any]
    output_paths: dict[str, Path]


def load_historical_tps_class(
    module_path: Path = HISTORICAL_TPS_MODULE_PATH,
) -> type:
    """Dynamically import `ThinPlateSpline` from `eobs/Interpolation_methods.py` read-only."""
    path = Path(module_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Historical TPS module not found: {path}")
    spec = importlib.util.spec_from_file_location("eobs_historical_interpolation_methods", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "ThinPlateSpline"):
        raise AttributeError(f"ThinPlateSpline class not found in {path}")
    return module.ThinPlateSpline


def _sha256_of_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        contiguous = np.ascontiguousarray(arr)
        h.update(str(contiguous.shape).encode("ascii"))
        h.update(str(contiguous.dtype).encode("ascii"))
        h.update(contiguous.tobytes())
    return h.hexdigest()


def _masked_distribution_stats(
    field_2d: np.ndarray,
    mask: np.ndarray,
    include_negative_stats: bool,
) -> dict[str, Any]:
    """Compute spatial distribution statistics on a boolean mask."""
    vals = np.asarray(field_2d, dtype=np.float64)[mask]
    n_cells = int(vals.size)
    finite_mask = np.isfinite(vals)
    n_nonfinite = int(n_cells - np.sum(finite_mask))
    finite_vals = vals[finite_mask]

    if finite_vals.size == 0:
        return {"n_cells": n_cells, "n_nonfinite": n_nonfinite}

    probs = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    q01, q05, q10, q25, q50, q75, q90, q95, q99 = np.quantile(finite_vals, probs)
    out: dict[str, Any] = {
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
        out["n_negative_pixels"] = n_neg
        out["pct_negative_pixels"] = float(100.0 * n_neg / n_cells)
        out["min_negative_value_mm"] = float(np.min(finite_vals[neg_mask])) if n_neg > 0 else None
    else:
        zero_mask = np.isclose(finite_vals, 0.0, atol=1e-12)
        n_zero = int(np.sum(zero_mask))
        out["n_zero_pixels"] = n_zero
        out["pct_zero_pixels"] = float(100.0 * n_zero / n_cells)
    return out


def _spatial_difference_stats(
    gcv_2d: np.ndarray,
    orig_2d: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Compute spatial difference metrics for `gcv_2d - orig_2d` over a boolean mask."""
    g = np.asarray(gcv_2d, dtype=np.float64)[mask]
    o = np.asarray(orig_2d, dtype=np.float64)[mask]
    diff = g - o
    n = int(diff.size)
    if n == 0:
        return {"n_cells": 0}

    q01, q05, q25, q50, q75, q95, q99 = np.quantile(
        diff, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    )
    spatial_r = (
        float(np.corrcoef(g, o)[0, 1])
        if n > 1 and np.std(g) > 0.0 and np.std(o) > 0.0
        else None
    )
    return {
        "n_cells": n,
        "definition": "gcv_tps_minus_original_tps",
        "min_mm": float(np.min(diff)),
        "p01_mm": float(q01),
        "p05_mm": float(q05),
        "p25_mm": float(q25),
        "median_mm": float(q50),
        "mean_mm": float(np.mean(diff)),
        "std_mm": float(np.std(diff, ddof=1)) if n > 1 else 0.0,
        "rmsd_mm": float(np.sqrt(np.mean(diff**2))),
        "mae_mm": float(np.mean(np.abs(diff))),
        "max_abs_diff_mm": float(np.max(np.abs(diff))),
        "p75_mm": float(q75),
        "p95_mm": float(q95),
        "p99_mm": float(q99),
        "max_mm": float(np.max(diff)),
        "spatial_pearson_r": spatial_r,
    }


def _fit_and_predict_original_tps(
    fit_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    grid: NativeGrid,
    tps_cls: type,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any]]:
    """Run the untouched historical `ThinPlateSpline` on identical `[Longitude, Latitude]` inputs."""
    coords_fit = fit_df[["Longitude", "Latitude"]].to_numpy(dtype=np.float64)
    y_fit = fit_df["monthly_total_mm"].to_numpy(dtype=np.float64)
    coords_eval = eval_df[["Longitude", "Latitude"]].to_numpy(dtype=np.float64)
    coords_grid = grid.coords_lon_lat

    tps = tps_cls(function="thin_plate")

    t0 = time.perf_counter()
    tps.fit(coords_fit, y_fit)
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    pred_sta_raw = np.asarray(tps.predict(coords_eval), dtype=np.float64)
    predict_sta_sec = time.perf_counter() - t1

    t2 = time.perf_counter()
    pred_grid_raw_flat = np.asarray(tps.predict(coords_grid), dtype=np.float64)
    predict_grid_sec = time.perf_counter() - t2

    total_sec = fit_sec + predict_sta_sec + predict_grid_sec

    if not (np.all(np.isfinite(pred_sta_raw)) and np.all(np.isfinite(pred_grid_raw_flat))):
        raise RuntimeError("Non-finite predictions returned by historical ThinPlateSpline.")

    pred_sta_nonneg = np.maximum(pred_sta_raw, 0.0)
    pred_grid_nonneg_flat = np.maximum(pred_grid_raw_flat, 0.0)

    raw_2d = grid.reshape_to_2d(pred_grid_raw_flat)
    nonneg_2d = grid.reshape_to_2d(pred_grid_nonneg_flat)

    # Exact trace of smoother matrix K (K + 1e-12 I)^-1 (informational EDF proxy; exact interpolator -> ~n)
    distances = np.linalg.norm(coords_fit[:, None, :] - coords_fit[None, :, :], axis=2)
    K = distances**2 * np.log(distances + 1e-12)
    n_pts = coords_fit.shape[0]
    hat_matrix = np.linalg.solve(K + 1e-12 * np.eye(n_pts), K).T
    edf_trace = float(np.trace(hat_matrix))

    station_diag = eval_df.rename(
        columns={"monthly_total_mm": "observed_monthly_total_mm"}
    ).copy()
    station_diag["fitted_raw_mm"] = pred_sta_raw
    station_diag["fitted_nonneg_mm"] = pred_sta_nonneg
    station_diag["is_negative_fitted_raw"] = pred_sta_raw < 0.0

    is_fit = station_diag["selected_for_tps"].to_numpy(dtype=bool)
    obs_all = station_diag["observed_monthly_total_mm"].to_numpy(dtype=np.float64)
    res_raw = np.full(len(station_diag), np.nan, dtype=np.float64)
    res_nonneg = np.full(len(station_diag), np.nan, dtype=np.float64)
    res_raw[is_fit] = obs_all[is_fit] - pred_sta_raw[is_fit]
    res_nonneg[is_fit] = obs_all[is_fit] - pred_sta_nonneg[is_fit]
    station_diag["residual_raw_mm"] = res_raw
    station_diag["residual_nonneg_mm"] = res_nonneg

    meta = {
        "engine": "eobs::ThinPlateSpline",
        "source_module": "scripts/training/eobs/Interpolation_methods.py",
        "use_elevation": False,
        "transform": "none",
        "coordinate_order": ["Longitude", "Latitude"],
        "coordinate_units": "degrees",
        "lambda": None,
        "lambda_note": "not_applicable_unregularized_rbf_fixed_jitter_1e-12",
        "eff_df": edf_trace,
        "eff_df_note": "trace_of_exact_rbf_smoother_matrix_approx_n",
        "polynomial_null_space": False,
        "n_fit_stations": int(n_pts),
        "n_eval_stations": int(len(eval_df)),
        "timing_sec": {
            "fit_tps": float(fit_sec),
            "predict_stations": float(predict_sta_sec),
            "predict_grid": float(predict_grid_sec),
            "total_compute": float(total_sec),
        },
    }
    return raw_2d, nonneg_2d, station_diag, meta


def _build_comparison_table(report: dict[str, Any]) -> pd.DataFrame:
    """Build a structured flat CSV table comparing original TPS, GCV TPS, and their differences."""
    rows: list[dict[str, Any]] = []

    for engine_key, label in (
        ("original_tps", "Original TPS (eobs ThinPlateSpline)"),
        ("gcv_tps", "GCV-smoothed TPS (R fields::Tps)"),
    ):
        eng = report["engines"][engine_key]
        timing = eng["timing_sec"]
        for field_type in ("raw", "nonneg"):
            ma = eng["morocco_stats_mm"][field_type]
            fg = eng["full_grid_stats_mm"][field_type]
            st_all = eng["in_sample_fitting_diagnostics"][field_type]["all_fit"]
            rows.append(
                {
                    "row_type": "engine",
                    "engine": label,
                    "field_type": field_type,
                    "lambda": eng["lambda"],
                    "eff_df": eng["eff_df"],
                    "gcv_score": eng.get("gcv_score"),
                    "tau_hat_gcv_mm": eng.get("tau_hat_gcv"),
                    "morocco_n_pixels": ma["n_cells"],
                    "morocco_min_mm": ma["min"],
                    "morocco_p05_mm": ma["p05"],
                    "morocco_p25_mm": ma["p25"],
                    "morocco_median_mm": ma["median"],
                    "morocco_mean_mm": ma["mean"],
                    "morocco_std_mm": ma["std"],
                    "morocco_p75_mm": ma["p75"],
                    "morocco_p95_mm": ma["p95"],
                    "morocco_max_mm": ma["max"],
                    "morocco_neg_pixels": ma.get("n_negative_pixels", 0),
                    "morocco_neg_pct": ma.get("pct_negative_pixels", 0.0),
                    "full_grid_neg_pixels": fg.get("n_negative_pixels", 0),
                    "full_grid_neg_pct": fg.get("pct_negative_pixels", 0.0),
                    "station_n_fit": st_all["n"],
                    "station_rmse_mm": st_all["rmse_mm"],
                    "station_mae_mm": st_all["mae_mm"],
                    "station_bias_pred_minus_obs_mm": st_all["bias_pred_minus_obs_mm"],
                    "station_pearson_r": st_all["pearson_r"],
                    "station_r2": st_all["r2"],
                    "fit_sec": timing["fit_tps"],
                    "predict_grid_sec": timing["predict_grid"],
                    "total_compute_sec": timing["total_compute"],
                    "diff_morocco_rmsd_mm": np.nan,
                    "diff_morocco_mae_mm": np.nan,
                    "diff_morocco_max_abs_mm": np.nan,
                    "spatial_pearson_r": np.nan,
                }
            )

    for field_type in ("raw", "nonneg"):
        dm = report["spatial_difference_gcv_minus_original"]["morocco"][field_type]
        rows.append(
            {
                "row_type": "difference",
                "engine": "GCV-smoothed TPS minus Original TPS",
                "field_type": field_type,
                "lambda": np.nan,
                "eff_df": np.nan,
                "gcv_score": np.nan,
                "tau_hat_gcv_mm": np.nan,
                "morocco_n_pixels": dm["n_cells"],
                "morocco_min_mm": dm["min_mm"],
                "morocco_p05_mm": dm["p05_mm"],
                "morocco_p25_mm": dm["p25_mm"],
                "morocco_median_mm": dm["median_mm"],
                "morocco_mean_mm": dm["mean_mm"],
                "morocco_std_mm": dm["std_mm"],
                "morocco_p75_mm": dm["p75_mm"],
                "morocco_p95_mm": dm["p95_mm"],
                "morocco_max_mm": dm["max_mm"],
                "morocco_neg_pixels": np.nan,
                "morocco_neg_pct": np.nan,
                "full_grid_neg_pixels": np.nan,
                "full_grid_neg_pct": np.nan,
                "station_n_fit": np.nan,
                "station_rmse_mm": np.nan,
                "station_mae_mm": np.nan,
                "station_bias_pred_minus_obs_mm": np.nan,
                "station_pearson_r": np.nan,
                "station_r2": np.nan,
                "fit_sec": np.nan,
                "predict_grid_sec": np.nan,
                "total_compute_sec": np.nan,
                "diff_morocco_rmsd_mm": dm["rmsd_mm"],
                "diff_morocco_mae_mm": dm["mae_mm"],
                "diff_morocco_max_abs_mm": dm["max_abs_diff_mm"],
                "spatial_pearson_r": dm["spatial_pearson_r"],
            }
        )

    return pd.DataFrame(rows)


def save_comparison_outputs(
    year: int,
    month: int,
    grid: NativeGrid,
    orig_raw_2d: np.ndarray,
    orig_nonneg_2d: np.ndarray,
    gcv_raw_2d: np.ndarray,
    gcv_nonneg_2d: np.ndarray,
    diff_raw_2d: np.ndarray,
    diff_nonneg_2d: np.ndarray,
    comparison_table: pd.DataFrame,
    report: dict[str, Any],
    output_dir: Path,
) -> dict[str, Path]:
    """Save controlled comparison NetCDF, CSV summary table, and JSON report outside Git."""
    import xarray as xr

    output_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{year:04d}_{month:02d}"

    nc_path = output_dir / f"em_ens_v1_tps_comparison_{tag}.nc"
    csv_path = output_dir / f"tps_comparison_summary_{tag}.csv"
    json_path = output_dir / f"tps_comparison_report_{tag}.json"

    ds = xr.Dataset(
        data_vars={
            "orig_tps_raw": (("lat", "lon"), np.asarray(orig_raw_2d, dtype=np.float64), {"units": "mm/month"}),
            "orig_tps_nonneg": (("lat", "lon"), np.asarray(orig_nonneg_2d, dtype=np.float64), {"units": "mm/month"}),
            "gcv_tps_raw": (("lat", "lon"), np.asarray(gcv_raw_2d, dtype=np.float64), {"units": "mm/month"}),
            "gcv_tps_nonneg": (("lat", "lon"), np.asarray(gcv_nonneg_2d, dtype=np.float64), {"units": "mm/month"}),
            "diff_gcv_minus_orig_raw": (
                ("lat", "lon"),
                np.asarray(diff_raw_2d, dtype=np.float64),
                {"units": "mm/month", "long_name": "GCV-smoothed TPS minus original TPS (raw)"},
            ),
            "diff_gcv_minus_orig_nonneg": (
                ("lat", "lon"),
                np.asarray(diff_nonneg_2d, dtype=np.float64),
                {"units": "mm/month", "long_name": "GCV-smoothed TPS minus original TPS (non-negative)"},
            ),
        },
        coords={
            "lat": ("lat", np.asarray(grid.lats, dtype=np.float64), {"units": "degrees_north"}),
            "lon": ("lon", np.asarray(grid.lons, dtype=np.float64), {"units": "degrees_east"}),
        },
        attrs={
            "title": f"EM-ENS-V1 Controlled Monthly TPS Engine Comparison ({year:04d}-{month:02d})",
            "version": "EM-ENS-V1",
            "year": int(year),
            "month": int(month),
            "use_elevation": "false",
            "transform": "none",
            "identical_inputs_verified": "true",
            "n_fit_stations": int(report["input_identity_check"]["n_fit_stations"]),
            "n_fit_era5": int(report["input_identity_check"]["n_fit_era5"]),
            "note": (
                "Both engines were fitted to identical monthly inputs without elevation or "
                "square-root transform. Historical NetCDF outputs were NOT used as reference."
            ),
        },
    )
    encoding = {
        name: {"dtype": "float64", "zlib": True, "complevel": 4}
        for name in ds.data_vars
    }
    encoding["lat"] = {"dtype": "float64"}
    encoding["lon"] = {"dtype": "float64"}
    ds.to_netcdf(nc_path, engine="netcdf4", encoding=encoding)
    ds.close()

    comparison_table.to_csv(csv_path, index=False)
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=False)

    return {
        "comparison_netcdf": nc_path,
        "comparison_csv": csv_path,
        "comparison_json": json_path,
    }


def compare_monthly_tps_from_monthly(
    monthly_result: MonthlyTotalsResult,
    grid: NativeGrid,
    config: dict[str, Any],
    morocco_mask: np.ndarray | None = None,
    shapefile_path: Path | None = None,
    output_dir: str | Path | None = None,
    save_outputs: bool = True,
    r_script_path: Path = DEFAULT_R_SCRIPT_PATH,
    historical_tps_path: Path = HISTORICAL_TPS_MODULE_PATH,
    project_root: Path = PROJECT_ROOT,
) -> ControlledTPSComparisonResult:
    """Compare original `ThinPlateSpline` and GCV `fields::Tps` on strictly identical inputs."""
    if not monthly_result.prepared.integrity.is_valid_for_modeling:
        raise DataIntegrityError(
            "Cannot compare TPS engines on invalid prepared station data.",
            report=monthly_result.prepared.integrity,
        )

    all_monthly = monthly_result.all_monthly
    bg_monthly = monthly_result.background_monthly
    ym_pairs = all_monthly[["Year", "Month"]].drop_duplicates()
    if len(ym_pairs) != 1:
        raise ValueError(
            f"Controlled comparison expects a single (Year, Month), found {len(ym_pairs)}."
        )
    year = int(ym_pairs.iloc[0]["Year"])
    month = int(ym_pairs.iloc[0]["Month"])

    fit_df = bg_monthly.sort_values("Station").reset_index(drop=True).copy()
    eval_df = all_monthly.sort_values("Station").reset_index(drop=True).copy()

    # Cryptographic fingerprint of the exact inputs shared by both engines
    input_hash = _sha256_of_arrays(
        fit_df["Longitude"].to_numpy(dtype=np.float64),
        fit_df["Latitude"].to_numpy(dtype=np.float64),
        fit_df["monthly_total_mm"].to_numpy(dtype=np.float64),
        grid.coords_lon_lat,
    )

    # 1. Fit GCV-smoothed full 2D TPS (R fields::Tps) without modifying monthly_result
    gcv_result = fit_monthly_tps_background_from_monthly(
        monthly_result=monthly_result,
        grid=grid,
        config=config,
        output_dir=output_dir,
        save_outputs=False,
        r_script_path=r_script_path,
        project_root=project_root,
    )

    # 2. Fit untouched historical ThinPlateSpline on the exact same inputs
    tps_cls = load_historical_tps_class(historical_tps_path)
    orig_raw_2d, orig_nonneg_2d, orig_sta_diag, orig_meta = _fit_and_predict_original_tps(
        fit_df=fit_df,
        eval_df=eval_df,
        grid=grid,
        tps_cls=tps_cls,
    )

    # Verify exact station alignment between both engines
    if gcv_result.station_diagnostics["Station"].tolist() != orig_sta_diag["Station"].tolist():
        raise RuntimeError("Station list mismatch between GCV TPS and original TPS.")
    if not (
        np.allclose(
            gcv_result.station_diagnostics["Longitude"].to_numpy(dtype=np.float64),
            orig_sta_diag["Longitude"].to_numpy(dtype=np.float64),
            rtol=0.0,
            atol=1e-12,
        )
        and np.allclose(
            gcv_result.station_diagnostics["Latitude"].to_numpy(dtype=np.float64),
            orig_sta_diag["Latitude"].to_numpy(dtype=np.float64),
            rtol=0.0,
            atol=1e-12,
        )
        and np.allclose(
            gcv_result.station_diagnostics["observed_monthly_total_mm"].to_numpy(dtype=np.float64),
            orig_sta_diag["observed_monthly_total_mm"].to_numpy(dtype=np.float64),
            rtol=0.0,
            atol=1e-12,
        )
    ):
        raise RuntimeError("Input station coordinates or totals differ between TPS engines.")

    if morocco_mask is None:
        shp = _resolve_shapefile_path(
            config,
            shapefile_path=shapefile_path,
            project_root=project_root,
        )
        _, _, union_poly = load_morocco_geometries(shp)
        mask_ma = compute_morocco_mask(grid.lats, grid.lons, union_poly)
    else:
        mask_ma = np.asarray(morocco_mask, dtype=bool)
        if mask_ma.shape != grid.shape:
            raise ValueError(f"Expected morocco_mask shape {grid.shape}, got {mask_ma.shape}.")

    full_mask = np.ones(grid.shape, dtype=bool)
    diff_raw_2d = gcv_result.grid_raw_2d - orig_raw_2d
    diff_nonneg_2d = gcv_result.grid_nonneg_2d - orig_nonneg_2d

    orig_fit_rows = orig_sta_diag.loc[orig_sta_diag["selected_for_tps"]]
    orig_fit_phys = orig_fit_rows.loc[~orig_fit_rows["is_era5"]]
    orig_fit_era5 = orig_fit_rows.loc[orig_fit_rows["is_era5"]]
    orig_inc_rows = orig_sta_diag.loc[~orig_sta_diag["selected_for_tps"]]

    orig_in_sample = {
        "diagnostic_scope": "in_sample_fitting_only_not_independent_validation",
        "raw": {
            "all_fit": _compute_fitting_metrics(
                orig_fit_rows["observed_monthly_total_mm"].to_numpy(),
                orig_fit_rows["fitted_raw_mm"].to_numpy(),
            ),
            "physical_fit": _compute_fitting_metrics(
                orig_fit_phys["observed_monthly_total_mm"].to_numpy(),
                orig_fit_phys["fitted_raw_mm"].to_numpy(),
            ),
            "era5_fit": _compute_fitting_metrics(
                orig_fit_era5["observed_monthly_total_mm"].to_numpy(),
                orig_fit_era5["fitted_raw_mm"].to_numpy(),
            ),
        },
        "nonneg": {
            "all_fit": _compute_fitting_metrics(
                orig_fit_rows["observed_monthly_total_mm"].to_numpy(),
                orig_fit_rows["fitted_nonneg_mm"].to_numpy(),
            ),
            "physical_fit": _compute_fitting_metrics(
                orig_fit_phys["observed_monthly_total_mm"].to_numpy(),
                orig_fit_phys["fitted_nonneg_mm"].to_numpy(),
            ),
            "era5_fit": _compute_fitting_metrics(
                orig_fit_era5["observed_monthly_total_mm"].to_numpy(),
                orig_fit_era5["fitted_nonneg_mm"].to_numpy(),
            ),
        },
    }

    gcv_timing = gcv_result.model_parameters["timing_sec"]
    gcv_report_entry = {
        "engine": "fields::Tps",
        "lambda": gcv_result.model_parameters["lambda"],
        "eff_df": gcv_result.model_parameters["eff_df"],
        "gcv_score": gcv_result.model_parameters["gcv_score"],
        "tau_hat_gcv": gcv_result.model_parameters["tau_hat_gcv"],
        "boundary_optimum": gcv_result.model_parameters["warning_table_gcv"]["boundary_optimum"],
        "timing_sec": {
            "fit_tps": gcv_timing["fit_tps"],
            "predict_stations": gcv_timing["predict_stations"],
            "predict_grid": gcv_timing["predict_grid"],
            "total_compute": gcv_timing["total_r"],
            "python_subprocess_wall": gcv_result.model_parameters["python_subprocess_wall_sec"],
        },
        "morocco_stats_mm": {
            "raw": _masked_distribution_stats(gcv_result.grid_raw_2d, mask_ma, True),
            "nonneg": _masked_distribution_stats(gcv_result.grid_nonneg_2d, mask_ma, False),
        },
        "full_grid_stats_mm": {
            "raw": _grid_distribution_stats(gcv_result.grid_raw_2d, True),
            "nonneg": _grid_distribution_stats(gcv_result.grid_nonneg_2d, False),
        },
        "in_sample_fitting_diagnostics": gcv_result.summary_statistics[
            "in_sample_fitting_diagnostics"
        ],
        "incomplete_stations_prediction_summary": gcv_result.summary_statistics[
            "incomplete_stations_prediction_summary"
        ],
    }

    orig_report_entry = {
        **orig_meta,
        "gcv_score": None,
        "tau_hat_gcv": None,
        "morocco_stats_mm": {
            "raw": _masked_distribution_stats(orig_raw_2d, mask_ma, True),
            "nonneg": _masked_distribution_stats(orig_nonneg_2d, mask_ma, False),
        },
        "full_grid_stats_mm": {
            "raw": _grid_distribution_stats(orig_raw_2d, True),
            "nonneg": _grid_distribution_stats(orig_nonneg_2d, False),
        },
        "in_sample_fitting_diagnostics": orig_in_sample,
        "incomplete_stations_prediction_summary": _summarize_incomplete_predictions(orig_inc_rows),
    }

    report: dict[str, Any] = {
        "version": "EM-ENS-V1",
        "year": year,
        "month": month,
        "input_identity_check": {
            "identical_inputs_verified": True,
            "sha256_inputs": input_hash,
            "n_fit_stations": int(len(fit_df)),
            "n_fit_physical": int((~fit_df["is_era5"]).sum()),
            "n_fit_era5": int(fit_df["is_era5"].sum()),
            "n_eval_stations": int(len(eval_df)),
            "validation_stations_excluded": int(
                monthly_result.prepared.integrity.validation_stations_found
            ),
            "grid_shape": [grid.n_lat, grid.n_lon],
            "n_grid_cells": int(grid.n_cells),
            "morocco_pixels": int(np.sum(mask_ma)),
            "use_elevation": False,
            "transform": "none",
            "historical_netcdf_used": False,
        },
        "engines": {
            "original_tps": orig_report_entry,
            "gcv_tps": gcv_report_entry,
        },
        "spatial_difference_gcv_minus_original": {
            "morocco": {
                "raw": _spatial_difference_stats(gcv_result.grid_raw_2d, orig_raw_2d, mask_ma),
                "nonneg": _spatial_difference_stats(
                    gcv_result.grid_nonneg_2d, orig_nonneg_2d, mask_ma
                ),
            },
            "full_grid": {
                "raw": _spatial_difference_stats(gcv_result.grid_raw_2d, orig_raw_2d, full_mask),
                "nonneg": _spatial_difference_stats(
                    gcv_result.grid_nonneg_2d, orig_nonneg_2d, full_mask
                ),
            },
        },
    }

    comparison_table = _build_comparison_table(report)
    output_paths: dict[str, Path] = {}
    if save_outputs:
        resolved_out = resolve_monthly_output_dir(
            config=config,
            year=year,
            month=month,
            output_dir=output_dir,
            project_root=project_root,
        )
        output_paths = save_comparison_outputs(
            year=year,
            month=month,
            grid=grid,
            orig_raw_2d=orig_raw_2d,
            orig_nonneg_2d=orig_nonneg_2d,
            gcv_raw_2d=gcv_result.grid_raw_2d,
            gcv_nonneg_2d=gcv_result.grid_nonneg_2d,
            diff_raw_2d=diff_raw_2d,
            diff_nonneg_2d=diff_nonneg_2d,
            comparison_table=comparison_table,
            report=report,
            output_dir=resolved_out,
        )

    return ControlledTPSComparisonResult(
        year=year,
        month=month,
        monthly_totals=monthly_result,
        grid=grid,
        gcv_result=gcv_result,
        orig_raw_2d=orig_raw_2d,
        orig_nonneg_2d=orig_nonneg_2d,
        diff_raw_2d=diff_raw_2d,
        diff_nonneg_2d=diff_nonneg_2d,
        orig_station_diagnostics=orig_sta_diag,
        morocco_mask=mask_ma,
        comparison_table=comparison_table,
        report=report,
        output_paths=output_paths,
    )


def run_controlled_tps_comparison(
    config: dict[str, Any] | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    input_csv: str | Path | None = None,
    dataset_name: str | None = None,
    external_root: str | Path | None = None,
    year: int | None = None,
    month: int | None = None,
    min_completeness_pct: float | None = None,
    shapefile_path: Path | None = None,
    output_dir: str | Path | None = None,
    save_outputs: bool = True,
) -> ControlledTPSComparisonResult:
    """Prepare identical monthly inputs and compare original vs GCV-smoothed TPS."""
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
    return compare_monthly_tps_from_monthly(
        monthly_result=monthly_result,
        grid=grid,
        config=cfg,
        shapefile_path=shapefile_path,
        output_dir=output_dir,
        save_outputs=save_outputs,
    )


def format_comparison_report(result: ControlledTPSComparisonResult) -> str:
    """Format an aggregated, confidentiality-safe controlled comparison summary."""
    r = result.report
    ic = r["input_identity_check"]
    orig = r["engines"]["original_tps"]
    gcv = r["engines"]["gcv_tps"]
    dm_raw = r["spatial_difference_gcv_minus_original"]["morocco"]["raw"]
    dm_nn = r["spatial_difference_gcv_minus_original"]["morocco"]["nonneg"]

    lines = [
        "=" * 80,
        f"EM-ENS-V1 — CONTROLLED MONTHLY TPS COMPARISON ({result.year:04d}-{result.month:02d})",
        "=" * 80,
        f"Identical inputs check  : verified={ic['identical_inputs_verified']} | fit={ic['n_fit_stations']} ({ic['n_fit_physical']} phys + {ic['n_fit_era5']} ERA5) | eval={ic['n_eval_stations']} | grid={ic['grid_shape'][0]}x{ic['grid_shape'][1]} | Morocco={ic['morocco_pixels']} px",
        f"Constraints             : use_elevation={ic['use_elevation']}, transform={ic['transform']}, historical_netcdf_used={ic['historical_netcdf_used']}",
        "-" * 80,
    ]
    for name, eng in (("Original TPS (eobs)", orig), ("GCV TPS (fields)", gcv)):
        mr = eng["morocco_stats_mm"]["raw"]
        mn = eng["morocco_stats_mm"]["nonneg"]
        sr = eng["in_sample_fitting_diagnostics"]["raw"]["all_fit"]
        t = eng["timing_sec"]
        lam_str = "N/A (1e-12 jitter)" if eng["lambda"] is None else f"{eng['lambda']:.6g}"
        lines.extend(
            [
                f"[{name}] lambda={lam_str} | EDF={eng['eff_df']:.2f} | compute={t['total_compute']:.3f}s (fit={t['fit_tps']:.3f}s, grid={t['predict_grid']:.3f}s)",
                f"  Morocco raw    : min={mr['min']:.2f}, med={mr['median']:.2f}, mean={mr['mean']:.2f}, p95={mr['p95']:.2f}, max={mr['max']:.2f} mm | neg={mr['n_negative_pixels']}/{mr['n_cells']} ({mr['pct_negative_pixels']:.2f}%)",
                f"  Morocco nonneg : min={mn['min']:.2f}, med={mn['median']:.2f}, mean={mn['mean']:.2f}, p95={mn['p95']:.2f}, max={mn['max']:.2f} mm",
                f"  In-sample fit  : RMSE={sr['rmse_mm']:.3f}, MAE={sr['mae_mm']:.3f}, Bias={sr['bias_pred_minus_obs_mm']:+.3f} mm, r={sr['pearson_r']:.4f}, R2={sr['r2']:.4f}",
            ]
        )
    lines.extend(
        [
            "-" * 80,
            "Spatial difference over Morocco (GCV-smoothed TPS minus Original TPS):",
            f"  [raw]    mean={dm_raw['mean_mm']:+.2f}, std={dm_raw['std_mm']:.2f}, RMSD={dm_raw['rmsd_mm']:.2f}, MAE={dm_raw['mae_mm']:.2f}, range=[{dm_raw['min_mm']:+.2f}..{dm_raw['max_mm']:+.2f}] mm, r={dm_raw['spatial_pearson_r']:.4f}",
            f"  [nonneg] mean={dm_nn['mean_mm']:+.2f}, std={dm_nn['std_mm']:.2f}, RMSD={dm_nn['rmsd_mm']:.2f}, MAE={dm_nn['mae_mm']:.2f}, range=[{dm_nn['min_mm']:+.2f}..{dm_nn['max_mm']:+.2f}] mm, r={dm_nn['spatial_pearson_r']:.4f}",
        ]
    )
    if result.output_paths:
        lines.append("-" * 80)
        for k, p in result.output_paths.items():
            lines.append(f"Saved {k:<20s}: {p}")
    lines.append("=" * 80)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run controlled comparison between historical ThinPlateSpline and "
            "GCV-smoothed R fields::Tps under strictly identical monthly inputs."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--external-root", type=Path, default=None)
    parser.add_argument("--input-csv", type=Path, default=None)
    parser.add_argument("--year", type=int, default=None)
    parser.add_argument("--month", type=int, choices=range(1, 13), default=None)
    parser.add_argument("--min-completeness-pct", type=float, default=None)
    parser.add_argument("--shapefile", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-save", action="store_true")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    result = run_controlled_tps_comparison(
        config_path=args.config,
        input_csv=args.input_csv,
        dataset_name=args.dataset,
        external_root=args.external_root,
        year=args.year,
        month=args.month,
        min_completeness_pct=args.min_completeness_pct,
        shapefile_path=args.shapefile,
        output_dir=args.output_dir,
        save_outputs=not args.no_save,
    )
    print(format_comparison_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
