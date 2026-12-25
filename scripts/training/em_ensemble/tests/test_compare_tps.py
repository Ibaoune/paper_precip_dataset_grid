#!/usr/bin/env python3
"""Synthetic unit tests for controlled TPS comparison and regional clipping diagnostics."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

EM_DIR = Path(__file__).resolve().parents[1]
if str(EM_DIR) not in sys.path:
    sys.path.insert(0, str(EM_DIR))

from clipping_diagnostics import (  # noqa: E402
    assign_disjoint_region_ids,
    compute_regional_clipping_diagnostics,
    save_regional_clipping_csv,
)
from compare_tps import (  # noqa: E402
    compare_monthly_tps_from_monthly,
    load_historical_tps_class,
)
from grid import build_native_grid  # noqa: E402
from monthly_totals import build_monthly_totals_from_prepared  # noqa: E402
from prepare_data import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    load_config,
    prepare_em_data,
)


def _write_noisy_synthetic_month_csv(path: Path) -> Path:
    """Create a synthetic January 2014 CSV with signal + local noise, ERA5, incomplete, and validation sites."""
    rng = np.random.default_rng(201401)
    rows: list[dict[str, object]] = []

    lats = [23.0, 26.0, 29.0, 32.0, 35.0]
    lons = [-15.0, -11.5, -8.0, -4.5]
    idx = 0
    for lat in lats:
        for lon in lons:
            idx += 1
            st_id = "A" if idx == 1 else ("B" if idx == 2 else f"SYN_{idx:02d}")
            # Smooth N-S gradient + station-scale perturbation so original TPS != GCV TPS
            base = max(0.0, 10.0 + 12.0 * (lat - 24.0) + 2.0 * (lon + 10.0))
            noise = float(rng.normal(0.0, 14.0)) if idx > 2 else 0.0
            monthly_total = max(0.0, base + noise)
            daily_val = monthly_total / 31.0
            for day in range(1, 32):
                rows.append(
                    {
                        "Date": f"2014-01-{day:02d}",
                        "Station": st_id,
                        "Precipitation": daily_val,
                        "Latitude": lat,
                        "Longitude": lon,
                    }
                )

    # Incomplete station (excluded from TPS fit, evaluated by both engines, kept in daily_data)
    for day in range(1, 16):
        rows.append(
            {
                "Date": f"2014-01-{day:02d}",
                "Station": "INC_TEST",
                "Precipitation": 2.0,
                "Latitude": 30.0,
                "Longitude": -9.0,
            }
        )

    # Validation station with extreme value (must be excluded identically from BOTH engines)
    for day in range(1, 32):
        rows.append(
            {
                "Date": f"2014-01-{day:02d}",
                "Station": "MARRAKECH1",
                "Precipitation": 450.0,
                "Latitude": 31.6,
                "Longitude": -8.0,
            }
        )

    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class TestControlledTPSComparisonAndClipping(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base_config = load_config(DEFAULT_CONFIG_PATH)

    def test_controlled_comparison_identical_inputs_and_exact_differences(self) -> None:
        """Both TPS engines receive identical inputs, differences match exactly, and daily data stay intact."""
        import xarray as xr

        cfg = copy.deepcopy(self.base_config)
        cfg["grid"] = {
            "lat_min": 22.0,
            "lat_max": 36.0,
            "lon_min": -16.0,
            "lon_max": -2.0,
            "resolution": 2.0,
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = _write_noisy_synthetic_month_csv(tmp_dir / "synth_comp.csv")

            prepared = prepare_em_data(config=cfg, input_csv=csv_path, year=2014, month=1)
            independent_daily_copy = prepared.data.copy(deep=True)
            monthly = build_monthly_totals_from_prepared(prepared, cfg)
            grid = build_native_grid(cfg)

            # Synthetic domain mask covering central sub-domain
            lon2d, lat2d = np.meshgrid(grid.lons, grid.lats)
            domain_mask = (lat2d >= 24.0) & (lat2d <= 34.0) & (lon2d >= -14.0) & (lon2d <= -4.0)

            res = compare_monthly_tps_from_monthly(
                monthly_result=monthly,
                grid=grid,
                config=cfg,
                morocco_mask=domain_mask,
                output_dir=tmp_dir / "comp_out",
                save_outputs=True,
            )

            # 1. Input identity invariants
            ic = res.report["input_identity_check"]
            self.assertTrue(ic["identical_inputs_verified"])
            self.assertFalse(ic["use_elevation"])
            self.assertEqual(ic["transform"], "none")
            self.assertFalse(ic["historical_netcdf_used"])
            self.assertEqual(ic["n_fit_stations"], 20)
            self.assertEqual(ic["n_fit_era5"], 2)
            self.assertEqual(ic["n_eval_stations"], 21)
            self.assertEqual(ic["validation_stations_excluded"], 1)

            gcv_sta = res.gcv_result.station_diagnostics
            orig_sta = res.orig_station_diagnostics
            self.assertEqual(gcv_sta["Station"].tolist(), orig_sta["Station"].tolist())
            self.assertNotIn("MARRAKECH1", set(orig_sta["Station"]))
            np.testing.assert_array_equal(
                gcv_sta["Longitude"].to_numpy(), orig_sta["Longitude"].to_numpy()
            )
            np.testing.assert_array_equal(
                gcv_sta["Latitude"].to_numpy(), orig_sta["Latitude"].to_numpy()
            )
            np.testing.assert_array_equal(
                gcv_sta["observed_monthly_total_mm"].to_numpy(),
                orig_sta["observed_monthly_total_mm"].to_numpy(),
            )

            # 2. Raw and non-negative difference identities
            np.testing.assert_array_equal(res.orig_nonneg_2d, np.maximum(res.orig_raw_2d, 0.0))
            np.testing.assert_array_equal(
                res.gcv_result.grid_nonneg_2d,
                np.maximum(res.gcv_result.grid_raw_2d, 0.0),
            )
            np.testing.assert_array_equal(
                res.diff_raw_2d,
                res.gcv_result.grid_raw_2d - res.orig_raw_2d,
            )
            np.testing.assert_array_equal(
                res.diff_nonneg_2d,
                res.gcv_result.grid_nonneg_2d - res.orig_nonneg_2d,
            )

            # 3. Verify reported spatial difference metrics match direct NumPy calculation
            for ftype, arr in (("raw", res.diff_raw_2d), ("nonneg", res.diff_nonneg_2d)):
                dm = res.report["spatial_difference_gcv_minus_original"]["morocco"][ftype]
                vals = arr[domain_mask]
                self.assertAlmostEqual(dm["mean_mm"], float(np.mean(vals)), places=10)
                self.assertAlmostEqual(dm["rmsd_mm"], float(np.sqrt(np.mean(vals**2))), places=10)
                self.assertAlmostEqual(dm["mae_mm"], float(np.mean(np.abs(vals))), places=10)
                self.assertAlmostEqual(dm["min_mm"], float(np.min(vals)), places=10)
                self.assertAlmostEqual(dm["max_mm"], float(np.max(vals)), places=10)
                self.assertAlmostEqual(dm["max_abs_diff_mm"], float(np.max(np.abs(vals))), places=10)

            # 4. Verify engine characteristics & distinction between gcv_score and tau_hat_gcv
            orig_eng = res.report["engines"]["original_tps"]
            gcv_eng = res.report["engines"]["gcv_tps"]
            self.assertIsNone(orig_eng["lambda"])
            self.assertAlmostEqual(orig_eng["eff_df"], 20.0, places=3)
            self.assertLess(orig_eng["in_sample_fitting_diagnostics"]["raw"]["all_fit"]["rmse_mm"], 1e-6)

            self.assertGreater(gcv_eng["lambda"], 0.0)
            self.assertLess(gcv_eng["eff_df"], 20.0)
            n_fit = 20
            fit_rmse = gcv_eng["in_sample_fitting_diagnostics"]["raw"]["all_fit"]["rmse_mm"]
            expected_tau_hat = float(np.sqrt((n_fit * fit_rmse**2) / (n_fit - gcv_eng["eff_df"])))
            self.assertAlmostEqual(gcv_eng["tau_hat_gcv"], expected_tau_hat, places=4)
            self.assertNotAlmostEqual(gcv_eng["gcv_score"], gcv_eng["tau_hat_gcv"], places=2)

            # 5. Saved CSV / JSON / NetCDF artifacts match memory
            self.assertEqual(len(res.comparison_table), 6)
            for key in ("comparison_netcdf", "comparison_csv", "comparison_json"):
                self.assertTrue(res.output_paths[key].exists())

            with xr.open_dataset(res.output_paths["comparison_netcdf"]) as ds:
                np.testing.assert_allclose(ds["diff_gcv_minus_orig_raw"].values, res.diff_raw_2d, atol=1e-12)
                np.testing.assert_allclose(ds["diff_gcv_minus_orig_nonneg"].values, res.diff_nonneg_2d, atol=1e-12)

            with res.output_paths["comparison_json"].open("r", encoding="utf-8") as fh:
                loaded_report = json.load(fh)
            self.assertEqual(loaded_report["input_identity_check"]["sha256_inputs"], ic["sha256_inputs"])

            # 6. Daily observations preserved bit-for-bit against independent copy
            pd.testing.assert_frame_equal(
                res.monthly_totals.daily_data,
                independent_daily_copy,
                check_exact=True,
                check_dtype=True,
            )

    def test_historical_tps_reused_read_only(self) -> None:
        """Historical ThinPlateSpline class is importable without modifying scripts/training/eobs/."""
        tps_cls = load_historical_tps_class()
        tps = tps_cls(function="thin_plate")
        x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=float)
        y = np.array([10.0, 20.0, 30.0, 40.0], dtype=float)
        tps.fit(x, y)
        np.testing.assert_allclose(tps.predict(x), y, atol=1e-6)

    def test_regional_clipping_diagnostics_disjoint_partition_and_exact_adjustments(self) -> None:
        """Regional clipping counts partition the domain disjointly and compute exact nonneg - raw shifts."""
        lats = np.array([25.0, 27.0, 29.0, 31.0], dtype=np.float64)
        lons = np.array([-10.0, -8.0, -6.0], dtype=np.float64)

        # Two adjacent boxes sharing the horizontal border lat=28.0 (and a third outside cell)
        regions = gpd.GeoDataFrame(
            {
                "Code_Regio": ["01.", "02."],
                "Nom_Region": ["South_Test", "North_Test"],
                "geometry": [
                    box(-10.5, 24.5, -5.5, 28.0),  # covers lat 25, 27 (6 cells)
                    box(-10.5, 28.0, -5.5, 31.5),  # covers lat 29, 31 (6 cells)
                ],
            },
            crs="EPSG:4326",
        )

        raw_2d = np.array(
            [
                [-10.0, -4.0, 2.0],   # lat 25 (South)
                [-6.0, 8.0, 10.0],    # lat 27 (South)
                [15.0, 20.0, 25.0],   # lat 29 (North)
                [30.0, 35.0, 40.0],   # lat 31 (North)
            ],
            dtype=np.float64,
        )
        nonneg_2d = np.maximum(raw_2d, 0.0)

        region_ids, _ = assign_disjoint_region_ids(lats, lons, regions)
        self.assertEqual(int(np.sum(region_ids == 0)), 6)
        self.assertEqual(int(np.sum(region_ids == 1)), 6)

        df = compute_regional_clipping_diagnostics(lats, lons, raw_2d, nonneg_2d, regions)
        self.assertEqual(len(df), 3)  # 2 regions + ALL total

        south = df.loc[df["region_code"] == "01."].iloc[0]
        north = df.loc[df["region_code"] == "02."].iloc[0]
        total = df.loc[df["region_code"] == "ALL"].iloc[0]

        # South: 3 negative pixels (-10, -4, -6), sum adj = 20 over 6 pixels
        self.assertEqual(int(south["n_pixels"]), 6)
        self.assertEqual(int(south["n_negative_pixels"]), 3)
        self.assertAlmostEqual(float(south["pct_negative_pixels"]), 50.0)
        self.assertAlmostEqual(float(south["raw_min_mm"]), -10.0)
        self.assertAlmostEqual(float(south["max_clipping_adjustment_mm"]), 10.0)
        self.assertAlmostEqual(float(south["mean_clipping_adjustment_mm"]), 20.0 / 6.0)
        self.assertAlmostEqual(float(south["mean_clipping_on_negative_pixels_mm"]), 20.0 / 3.0)
        self.assertAlmostEqual(
            float(south["delta_regional_mean_mm"]),
            float(south["nonneg_mean_mm"] - south["raw_mean_mm"]),
        )

        # North: 0 negative pixels
        self.assertEqual(int(north["n_negative_pixels"]), 0)
        self.assertAlmostEqual(float(north["mean_clipping_adjustment_mm"]), 0.0)
        self.assertAlmostEqual(float(north["max_clipping_adjustment_mm"]), 0.0)
        self.assertAlmostEqual(float(north["delta_regional_mean_mm"]), 0.0)

        # Disjoint sum equality
        self.assertEqual(int(total["n_pixels"]), int(south["n_pixels"] + north["n_pixels"]))
        self.assertEqual(
            int(total["n_negative_pixels"]),
            int(south["n_negative_pixels"] + north["n_negative_pixels"]),
        )
        self.assertAlmostEqual(float(total["mean_clipping_adjustment_mm"]), 20.0 / 12.0)

        # CSV export & inconsistent-clipping guard
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = save_regional_clipping_csv(df, Path(tmp) / "clip.csv")
            self.assertTrue(out_csv.exists())
            reloaded = pd.read_csv(out_csv)
            self.assertEqual(len(reloaded), 3)

        with self.assertRaises(ValueError):
            compute_regional_clipping_diagnostics(lats, lons, raw_2d, raw_2d, regions)


if __name__ == "__main__":
    unittest.main()
