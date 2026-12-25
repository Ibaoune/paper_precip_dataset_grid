#!/usr/bin/env python3
"""Synthetic unit tests for EM-ENS-V1 monthly full 2D TPS background."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

EM_DIR = Path(__file__).resolve().parents[1]
if str(EM_DIR) not in sys.path:
    sys.path.insert(0, str(EM_DIR))

from background import (  # noqa: E402
    fit_monthly_tps_background_from_monthly,
    run_monthly_tps_background,
    validate_tps_config,
)
from grid import build_native_grid  # noqa: E402
from monthly_totals import build_monthly_totals_from_prepared  # noqa: E402
from prepare_data import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    load_config,
    prepare_em_data,
)


def _write_synthetic_january_csv(
    path: Path,
    station_specs: list[tuple[str, float, float, float, int]],
    year: int = 2014,
    month: int = 1,
) -> Path:
    """Write a synthetic daily precipitation CSV for a single month.

    Each entry in `station_specs` is `(station_id, lat, lon, monthly_total_mm, n_days)`.
    Daily precipitation is distributed uniformly over the first `n_days` calendar days
    so the monthly total equals `monthly_total_mm` exactly.
    """
    rows: list[dict[str, object]] = []
    for station_id, lat, lon, monthly_total_mm, n_days in station_specs:
        daily_val = float(monthly_total_mm) / float(n_days)
        for day in range(1, n_days + 1):
            rows.append(
                {
                    "Date": f"{year:04d}-{month:02d}-{day:02d}",
                    "Station": station_id,
                    "Precipitation": daily_val,
                    "Latitude": lat,
                    "Longitude": lon,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _make_small_grid_config(base_config: dict) -> dict:
    """Return a copy of `base_config` with a compact synthetic grid for fast checks."""
    cfg = copy.deepcopy(base_config)
    cfg["grid"] = {
        "lat_min": 22.0,
        "lat_max": 36.0,
        "lon_min": -16.0,
        "lon_max": -2.0,
        "resolution": 2.0,
    }
    return cfg


def _build_plane_station_specs(
    include_incomplete: bool = True,
    include_validation: bool = False,
) -> list[tuple[str, float, float, float, int]]:
    """Build an anisotropic linear plane `z = 120 + 3.5*lon + 9.0*(lat - 25)`.

    Because a linear plane lies in the 2D TPS null space (`m = 2`), swapping
    longitude and latitude or breaking C-order reshaping causes large errors.
    """
    specs: list[tuple[str, float, float, float, int]] = []
    lats = [23.0, 26.0, 29.0, 32.0, 35.0]
    lons = [-15.0, -11.0, -7.0, -3.0]
    idx = 0
    for lat in lats:
        for lon in lons:
            idx += 1
            station_id = "A" if idx == 1 else ("B" if idx == 2 else f"SYN_{idx:02d}")
            total_mm = 120.0 + 3.5 * lon + 9.0 * (lat - 25.0)
            specs.append((station_id, lat, lon, total_mm, 31))

    if include_incomplete:
        # Present for 15/31 days -> excluded from TPS fit, still predicted by fitted model
        specs.append(("INC_01", 30.5, -8.5, 40.0, 15))
        specs.append(("INC_02", 27.5, -12.5, 25.0, 20))

    if include_validation:
        # Validation stations with extreme values that would severely distort the plane if included
        specs.append(("MARRAKECH1", 31.6, -8.0, 490.0 * 31, 31))
        specs.append(("AGADIR-MASSIRA", 30.3, -9.4, 480.0 * 31, 31))

    return specs


def _build_negative_overshoot_station_specs() -> list[tuple[str, float, float, float, int]]:
    """Build a smooth positive dataset whose TPS extrapolates below zero in the dry south-west."""
    specs: list[tuple[str, float, float, float, int]] = []
    # High totals in the north-east, zero totals along a dry central-south band,
    # and no stations in the far south-west -> smooth 2D TPS extrapolates < 0 in SW.
    coords = [
        ("ST_01", 35.5, -2.5, 190.0),
        ("ST_02", 35.0, -4.5, 165.0),
        ("ST_03", 34.5, -6.5, 140.0),
        ("ST_04", 34.0, -3.0, 150.0),
        ("ST_05", 33.5, -5.5, 115.0),
        ("ST_06", 33.0, -7.5, 85.0),
        ("ST_07", 32.5, -4.0, 95.0),
        ("ST_08", 32.0, -6.5, 55.0),
        ("ST_09", 31.5, -8.5, 25.0),
        ("ST_10", 31.0, -5.0, 35.0),
        ("ST_11", 30.5, -7.5, 10.0),
        ("ST_12", 30.0, -9.5, 2.0),
        ("ST_13", 29.5, -6.0, 5.0),
        ("ST_14", 29.0, -8.5, 0.0),
        ("ST_15", 28.5, -10.5, 0.0),
        ("A", 28.0, -9.0, 0.0),
        ("B", 27.5, -11.0, 0.0),
        ("ST_18", 31.2, -10.0, 1.0),
    ]
    for st_id, lat, lon, total in coords:
        specs.append((st_id, lat, lon, total, 31))
    specs.append(("INC_SW", 24.0, -14.5, 0.0, 12))
    return specs


class TestMonthlyTPSBackground(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base_config = load_config(DEFAULT_CONFIG_PATH)

    def test_tps_config_invariants(self) -> None:
        tps_cfg = validate_tps_config(self.base_config)
        self.assertEqual(tps_cfg["engine"], "fields::Tps")
        self.assertEqual(tps_cfg["m"], 2)
        self.assertEqual(tps_cfg["method"], "GCV")
        self.assertTrue(tps_cfg["GCV"])
        self.assertAlmostEqual(tps_cfg["cost"], 1.1)
        self.assertEqual(tps_cfg["scale_type"], "unscaled")
        self.assertFalse(tps_cfg["lon_lat"])
        self.assertEqual(tps_cfg["coordinate_order"], ["Longitude", "Latitude"])
        self.assertEqual(tps_cfg["coordinate_units"], "degrees")
        self.assertIsNone(tps_cfg["lambda"])
        self.assertFalse(tps_cfg["use_elevation"])
        self.assertEqual(tps_cfg["transform"], "none")

    def test_spatial_ordering_station_predictions_and_native_grid_netcdf(self) -> None:
        """Anisotropic linear plane verifies lon/lat order, C-order 2D grid, station predictions, and native 161x171 NetCDF."""
        import xarray as xr

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = _write_synthetic_january_csv(
                tmp_dir / "plane.csv",
                _build_plane_station_specs(include_incomplete=True, include_validation=False),
            )
            out_dir = tmp_dir / "bg_out"

            result = run_monthly_tps_background(
                config=self.base_config,
                input_csv=csv_path,
                year=2014,
                month=1,
                output_dir=out_dir,
                save_outputs=True,
            )

            # Native 0.1-degree grid dimensions (161 x 171 = 27 531)
            self.assertEqual(result.grid.shape, (161, 171))
            self.assertEqual(result.grid_raw_2d.shape, (161, 171))
            self.assertEqual(result.grid_nonneg_2d.shape, (161, 171))
            self.assertTrue(np.all(np.isfinite(result.grid_raw_2d)))
            self.assertTrue(np.all(np.isfinite(result.grid_nonneg_2d)))

            # Exact recovery of anisotropic linear plane on 2D grid confirms lon/lat order & C-order reshape
            lon2d, lat2d = np.meshgrid(result.grid.lons, result.grid.lats)
            expected_plane = 120.0 + 3.5 * lon2d + 9.0 * (lat2d - 25.0)
            np.testing.assert_allclose(result.grid_raw_2d, expected_plane, rtol=0.0, atol=1e-4)

            # Predictions at ALL available stations (20 complete incl. ERA5 + 2 incomplete = 22)
            diag = result.station_diagnostics
            self.assertEqual(len(diag), 22)
            self.assertEqual(int(diag["selected_for_tps"].sum()), 20)
            self.assertEqual(int((~diag["selected_for_tps"]).sum()), 2)
            self.assertEqual(int(diag["is_era5"].sum()), 2)
            self.assertTrue(np.all(np.isfinite(diag["fitted_raw_mm"])))
            self.assertTrue(np.all(np.isfinite(diag["fitted_nonneg_mm"])))

            # Verify incomplete sites were predicted with the same fitted plane model
            inc = diag.loc[~diag["selected_for_tps"]]
            expected_inc = 120.0 + 3.5 * inc["Longitude"].to_numpy() + 9.0 * (inc["Latitude"].to_numpy() - 25.0)
            np.testing.assert_allclose(inc["fitted_raw_mm"].to_numpy(), expected_inc, rtol=0.0, atol=1e-4)
            self.assertTrue(inc["residual_raw_mm"].isna().all())

            # Internal fit vs predict consistency check from R
            self.assertLess(result.model_parameters["max_abs_fit_vs_predict_diff"], 1e-10)
            self.assertEqual(result.model_parameters["scale_type"], "unscaled")
            self.assertEqual(result.model_parameters["x_center"], [0, 0])
            self.assertEqual(result.model_parameters["x_scale"], [1, 1])

            # Saved outputs exist and NetCDF coordinates match native grid bit-for-bit
            for key in ("netcdf", "station_diagnostics", "model_parameters", "summary_statistics"):
                self.assertTrue(result.output_paths[key].exists())

            with xr.open_dataset(result.output_paths["netcdf"]) as ds:
                self.assertTrue(np.array_equal(ds["lat"].values, result.grid.lats))
                self.assertTrue(np.array_equal(ds["lon"].values, result.grid.lons))
                self.assertIn("precip_background_raw", ds.data_vars)
                self.assertIn("precip_background_nonneg", ds.data_vars)
                np.testing.assert_allclose(ds["precip_background_raw"].values, result.grid_raw_2d, rtol=0.0, atol=1e-12)
                np.testing.assert_allclose(ds["precip_background_nonneg"].values, result.grid_nonneg_2d, rtol=0.0, atol=1e-12)

            with result.output_paths["summary_statistics"].open("r", encoding="utf-8") as fh:
                saved_summary = json.load(fh)
            self.assertEqual(
                saved_summary["in_sample_fitting_diagnostics"]["diagnostic_scope"],
                "in_sample_fitting_only_not_independent_validation",
            )

    def test_negative_predictions_preserved_separately_and_clamped(self) -> None:
        """Raw negative extrapolations are kept separately from zero-clamped non-negative outputs."""
        import xarray as xr

        cfg = _make_small_grid_config(self.base_config)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = _write_synthetic_january_csv(
                tmp_dir / "neg.csv",
                _build_negative_overshoot_station_specs(),
            )
            result = run_monthly_tps_background(
                config=cfg,
                input_csv=csv_path,
                year=2014,
                month=1,
                output_dir=tmp_dir / "out",
                save_outputs=True,
            )

            self.assertTrue(np.all(np.isfinite(result.grid_raw_2d)))
            self.assertTrue(np.all(np.isfinite(result.grid_nonneg_2d)))
            self.assertLess(float(np.min(result.grid_raw_2d)), 0.0)
            self.assertGreaterEqual(float(np.min(result.grid_nonneg_2d)), 0.0)
            np.testing.assert_array_equal(
                result.grid_nonneg_2d,
                np.maximum(result.grid_raw_2d, 0.0),
            )

            n_neg_expected = int(np.sum(result.grid_raw_2d < 0.0))
            self.assertGreater(n_neg_expected, 0)
            self.assertEqual(
                result.summary_statistics["grid_raw_stats_mm"]["n_negative_pixels"],
                n_neg_expected,
            )
            self.assertAlmostEqual(
                result.summary_statistics["grid_raw_stats_mm"]["pct_negative_pixels"],
                100.0 * n_neg_expected / result.grid.n_cells,
            )

            # Station raw vs nonneg separation (including incomplete site in SW)
            diag = result.station_diagnostics
            np.testing.assert_array_equal(
                diag["fitted_nonneg_mm"].to_numpy(),
                np.maximum(diag["fitted_raw_mm"].to_numpy(), 0.0),
            )

            with xr.open_dataset(result.output_paths["netcdf"]) as ds:
                self.assertLess(float(ds["precip_background_raw"].min()), 0.0)
                self.assertGreaterEqual(float(ds["precip_background_nonneg"].min()), 0.0)
                self.assertEqual(int(ds["is_negative_raw"].sum()), n_neg_expected)

    def test_numerical_reproducibility_across_runs(self) -> None:
        """Two independent TPS runs on identical inputs must produce bit-for-bit identical results."""
        cfg = _make_small_grid_config(self.base_config)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_synthetic_january_csv(
                Path(tmp) / "repro.csv",
                _build_negative_overshoot_station_specs(),
            )
            res1 = run_monthly_tps_background(
                config=cfg,
                input_csv=csv_path,
                year=2014,
                month=1,
                save_outputs=False,
            )
            res2 = run_monthly_tps_background(
                config=cfg,
                input_csv=csv_path,
                year=2014,
                month=1,
                save_outputs=False,
            )

            self.assertEqual(res1.model_parameters["lambda"], res2.model_parameters["lambda"])
            self.assertEqual(res1.model_parameters["eff_df"], res2.model_parameters["eff_df"])
            self.assertEqual(res1.model_parameters["gcv_score"], res2.model_parameters["gcv_score"])
            np.testing.assert_array_equal(res1.grid_raw_2d, res2.grid_raw_2d)
            np.testing.assert_array_equal(res1.grid_nonneg_2d, res2.grid_nonneg_2d)
            pd.testing.assert_frame_equal(
                res1.station_diagnostics,
                res2.station_diagnostics,
                check_exact=True,
                check_dtype=True,
            )

    def test_validation_stations_excluded_and_daily_observations_preserved(self) -> None:
        """Validation stations do not enter TPS fitting, and daily data stay bit-for-bit intact."""
        cfg = _make_small_grid_config(self.base_config)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_without_val = _write_synthetic_january_csv(
                tmp_dir / "without_val.csv",
                _build_plane_station_specs(include_incomplete=True, include_validation=False),
            )
            csv_with_val = _write_synthetic_january_csv(
                tmp_dir / "with_val.csv",
                _build_plane_station_specs(include_incomplete=True, include_validation=True),
            )

            prepared_val = prepare_em_data(
                config=cfg,
                input_csv=csv_with_val,
                year=2014,
                month=1,
            )
            independent_daily_copy = prepared_val.data.copy(deep=True)

            monthly_val = build_monthly_totals_from_prepared(prepared_val, cfg)
            grid = build_native_grid(cfg)
            res_with_val = fit_monthly_tps_background_from_monthly(
                monthly_result=monthly_val,
                grid=grid,
                config=cfg,
                save_outputs=False,
            )

            res_without_val = run_monthly_tps_background(
                config=cfg,
                input_csv=csv_without_val,
                year=2014,
                month=1,
                save_outputs=False,
            )

            # Validation stations strictly excluded from fitting and evaluation tables
            self.assertEqual(
                res_with_val.summary_statistics["station_counts"]["validation_stations_excluded"],
                2,
            )
            self.assertNotIn("MARRAKECH1", set(res_with_val.station_diagnostics["Station"]))
            self.assertNotIn("AGADIR-MASSIRA", set(res_with_val.station_diagnostics["Station"]))

            # Presence of extreme validation stations in raw CSV has zero effect on TPS predictions
            np.testing.assert_array_equal(res_with_val.grid_raw_2d, res_without_val.grid_raw_2d)
            np.testing.assert_array_equal(res_with_val.grid_nonneg_2d, res_without_val.grid_nonneg_2d)

            # Daily observations (including incomplete stations) strictly preserved against independent copy
            pd.testing.assert_frame_equal(
                res_with_val.monthly_totals.daily_data,
                independent_daily_copy,
                check_exact=True,
                check_dtype=True,
            )
            self.assertIn("INC_01", set(res_with_val.monthly_totals.daily_data["Station"]))
            self.assertIn("INC_02", set(res_with_val.monthly_totals.daily_data["Station"]))


if __name__ == "__main__":
    unittest.main()
