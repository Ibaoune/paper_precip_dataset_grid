"""Synthetic unit tests for EM-ENS-V1 native 0.1-degree grid generation."""

from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import xarray as xr

from scripts.training.em_ensemble.grid import (
    build_native_grid,
    compare_grid_to_netcdf,
    format_grid_report,
    generate_native_grid_arrays,
)
from scripts.training.em_ensemble.prepare_data import DEFAULT_CONFIG_PATH, load_config


class TestNativeGrid(unittest.TestCase):
    """Verify native grid dimensions, corners, ordering, and 1D/2D correspondence."""

    def test_native_dimensions_and_dtypes(self) -> None:
        grid = build_native_grid(config_path=DEFAULT_CONFIG_PATH)
        self.assertEqual(grid.n_lat, 161)
        self.assertEqual(grid.n_lon, 171)
        self.assertEqual(grid.n_cells, 27531)
        self.assertEqual(grid.shape, (161, 171))
        self.assertEqual(grid.coords_lat_lon.shape, (27531, 2))
        self.assertEqual(grid.lats.dtype, np.float64)
        self.assertEqual(grid.lons.dtype, np.float64)
        self.assertEqual(grid.coords_lat_lon.dtype, np.float64)
        self.assertTrue(np.all(np.diff(grid.lats) > 0))
        self.assertTrue(np.all(np.diff(grid.lons) > 0))
        self.assertTrue(np.allclose(np.diff(grid.lats), 0.1, atol=1e-12))
        self.assertTrue(np.allclose(np.diff(grid.lons), 0.1, atol=1e-12))

    def test_corners_and_boundary_indices(self) -> None:
        grid = build_native_grid(config_path=DEFAULT_CONFIG_PATH)
        corners = grid.corners()

        self.assertAlmostEqual(corners["south_west"][0], 21.0, places=12)
        self.assertAlmostEqual(corners["south_west"][1], -17.0, places=12)
        self.assertAlmostEqual(corners["south_east"][0], 21.0, places=12)
        self.assertAlmostEqual(corners["south_east"][1], 0.0, places=11)
        self.assertAlmostEqual(corners["north_west"][0], 37.0, places=11)
        self.assertAlmostEqual(corners["north_west"][1], -17.0, places=12)
        self.assertAlmostEqual(corners["north_east"][0], 37.0, places=11)
        self.assertAlmostEqual(corners["north_east"][1], 0.0, places=11)

        # Verify exact flattened indices for the 4 corners
        np.testing.assert_array_equal(grid.coords_lat_lon[0], [grid.lats[0], grid.lons[0]])
        np.testing.assert_array_equal(
            grid.coords_lat_lon[grid.n_lon - 1], [grid.lats[0], grid.lons[-1]]
        )
        np.testing.assert_array_equal(
            grid.coords_lat_lon[(grid.n_lat - 1) * grid.n_lon],
            [grid.lats[-1], grid.lons[0]],
        )
        np.testing.assert_array_equal(
            grid.coords_lat_lon[-1], [grid.lats[-1], grid.lons[-1]]
        )

    def test_flattened_to_2d_spatial_ordering_correspondence(self) -> None:
        grid = build_native_grid(config_path=DEFAULT_CONFIG_PATH)

        # Longitude varies fastest (inner index); latitude is outer index
        np.testing.assert_array_equal(grid.coords_lat_lon[1], [grid.lats[0], grid.lons[1]])
        np.testing.assert_array_equal(
            grid.coords_lat_lon[grid.n_lon], [grid.lats[1], grid.lons[0]]
        )

        # Evaluate analytical bijection f(lat, lon) on flattened points and reshape to 2D
        flat_signal = 1000.0 * grid.coords_lat_lon[:, 0] + grid.coords_lat_lon[:, 1]
        field_2d = grid.reshape_to_2d(flat_signal)
        self.assertEqual(field_2d.shape, (161, 171))

        expected_2d = 1000.0 * grid.lats[:, None] + grid.lons[None, :]
        np.testing.assert_array_equal(field_2d, expected_2d)

        # Verify explicit index mapping k = i * n_lon + j on sampled interior & edge cells
        for i in (0, 1, 80, 159, 160):
            for j in (0, 1, 85, 169, 170):
                k = i * grid.n_lon + j
                self.assertEqual(grid.coords_lat_lon[k, 0], grid.lats[i])
                self.assertEqual(grid.coords_lat_lon[k, 1], grid.lons[j])
                self.assertEqual(field_2d[i, j], flat_signal[k])

        # Round-trip flatten_from_2d
        np.testing.assert_array_equal(grid.flatten_from_2d(field_2d), flat_signal)

        # Lon-lat view swaps columns cleanly
        lon_lat = grid.coords_lon_lat
        np.testing.assert_array_equal(lon_lat[:, 0], grid.coords_lat_lon[:, 1])
        np.testing.assert_array_equal(lon_lat[:, 1], grid.coords_lat_lon[:, 0])

    def test_matches_historical_eobs_formula_and_synthetic_netcdf(self) -> None:
        grid = build_native_grid(config_path=DEFAULT_CONFIG_PATH)

        # Exact formula used in scripts/training/eobs/grid_generation.py
        ref_lats = np.arange(21.0, 37.0 + 0.1, 0.1)
        ref_lons = np.arange(-17.0, 0.0 + 0.1, 0.1)
        ref_coords = np.array(np.meshgrid(ref_lats, ref_lons)).T.reshape(-1, 2)

        np.testing.assert_array_equal(grid.lats, ref_lats)
        np.testing.assert_array_equal(grid.lons, ref_lons)
        np.testing.assert_array_equal(grid.coords_lat_lon, ref_coords)

        with tempfile.TemporaryDirectory() as tmp:
            nc_path = Path(tmp) / "synthetic_ref.nc"
            ds = xr.Dataset(
                data_vars={"precip": (("lat", "lon"), np.zeros((161, 171), dtype=np.float32))},
                coords={"lat": ref_lats, "lon": ref_lons},
            )
            ds.to_netcdf(nc_path)

            cmp_res = compare_grid_to_netcdf(grid, nc_path)
            self.assertTrue(cmp_res["same_shape"])
            self.assertTrue(cmp_res["exact_lat_equal"])
            self.assertTrue(cmp_res["exact_lon_equal"])
            self.assertEqual(cmp_res["max_abs_lat_diff"], 0.0)
            self.assertEqual(cmp_res["max_abs_lon_diff"], 0.0)

            report = format_grid_report(grid, comparison=cmp_res)
            self.assertIn("161 x 171 = 27531", report)
            self.assertIn("lat=True, lon=True", report)

    def test_validation_guards(self) -> None:
        grid = build_native_grid(config_path=DEFAULT_CONFIG_PATH)
        with self.assertRaises(ValueError):
            grid.reshape_to_2d(np.zeros(10))
        with self.assertRaises(ValueError):
            grid.flatten_from_2d(np.zeros((10, 10)))
        with self.assertRaises(ValueError):
            generate_native_grid_arrays(21.0, 37.0, -17.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            generate_native_grid_arrays(37.0, 21.0, -17.0, 0.0, 0.1)

        bad_cfg = copy.deepcopy(load_config(DEFAULT_CONFIG_PATH))
        bad_cfg["features"]["use_elevation"] = True
        with self.assertRaises(ValueError):
            build_native_grid(config=bad_cfg)


if __name__ == "__main__":
    unittest.main()
