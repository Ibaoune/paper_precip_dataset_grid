#!/usr/bin/env python3
"""Native 0.1-degree interpolation grid reproducing the historical EM grid.

Constructs the regular latitude-longitude grid from `config.yaml` with exact
bit-for-bit agreement with `scripts/training/eobs/grid_generation.py` and the
assembled historical NetCDF `eobs.nc`:

- 161 latitudes generated via `np.arange(21.0, 37.0 + 0.1, 0.1)` (`float64`);
- 171 longitudes generated via `np.arange(-17.0, 0.0 + 0.1, 0.1)` (`float64`);
- 27 531 flattened grid points in `(lat, lon)` C-order (longitude varying fastest),
  matching `np.array(np.meshgrid(lats, lons)).T.reshape(-1, 2)` and
  `values.reshape((len(lats), len(lons)))`.

Operates strictly without elevation and without resolution changes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scripts.training.em_ensemble.prepare_data import (
        DEFAULT_CONFIG_PATH,
        load_config,
    )
except ModuleNotFoundError:
    from prepare_data import (  # type: ignore[no-redef]
        DEFAULT_CONFIG_PATH,
        load_config,
    )


@dataclass(frozen=True)
class NativeGrid:
    """Immutable native EM interpolation grid container."""

    lats: np.ndarray
    lons: np.ndarray
    coords_lat_lon: np.ndarray
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    resolution: float

    @property
    def n_lat(self) -> int:
        return int(self.lats.shape[0])

    @property
    def n_lon(self) -> int:
        return int(self.lons.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.coords_lat_lon.shape[0])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_lat, self.n_lon)

    @property
    def coords_lon_lat(self) -> np.ndarray:
        """Return `(n_cells, 2)` coordinates ordered as `[lon, lat]`."""
        return self.coords_lat_lon[:, [1, 0]].copy()

    def reshape_to_2d(self, flat_values: np.ndarray) -> np.ndarray:
        """Reshape a 1D `(n_cells,)` vector to `(n_lat, n_lon)` in C-order."""
        arr = np.asarray(flat_values)
        if arr.ndim != 1 or arr.shape[0] != self.n_cells:
            raise ValueError(
                f"Expected 1D array of length {self.n_cells}, got shape {arr.shape}."
            )
        return arr.reshape(self.shape, order="C")

    def flatten_from_2d(self, field_2d: np.ndarray) -> np.ndarray:
        """Flatten a 2D `(n_lat, n_lon)` field to `(n_cells,)` in C-order."""
        arr = np.asarray(field_2d)
        if arr.shape != self.shape:
            raise ValueError(
                f"Expected 2D array of shape {self.shape}, got shape {arr.shape}."
            )
        return arr.reshape(-1, order="C")

    def corners(self) -> dict[str, tuple[float, float]]:
        """Return `(lat, lon)` coordinates of the four grid corners."""
        return {
            "south_west": (float(self.lats[0]), float(self.lons[0])),
            "south_east": (float(self.lats[0]), float(self.lons[-1])),
            "north_west": (float(self.lats[-1]), float(self.lons[0])),
            "north_east": (float(self.lats[-1]), float(self.lons[-1])),
        }


def generate_native_grid_arrays(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    resolution: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate `(coords_lat_lon, lats, lons)` identically to `eobs/grid_generation.py`."""
    if resolution <= 0.0:
        raise ValueError(f"Grid resolution must be strictly positive, got {resolution}.")
    if lat_max <= lat_min:
        raise ValueError(f"lat_max ({lat_max}) must exceed lat_min ({lat_min}).")
    if lon_max <= lon_min:
        raise ValueError(f"lon_max ({lon_max}) must exceed lon_min ({lon_min}).")

    lats = np.arange(lat_min, lat_max + resolution, resolution, dtype=np.float64)
    lons = np.arange(lon_min, lon_max + resolution, resolution, dtype=np.float64)
    coords_lat_lon = np.array(np.meshgrid(lats, lons)).T.reshape(-1, 2)
    return coords_lat_lon, lats, lons


def build_native_grid(
    config: dict[str, Any] | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> NativeGrid:
    """Build the native EM 0.1-degree grid from `config.yaml` (without elevation)."""
    cfg = config if config is not None else load_config(config_path)
    if cfg.get("features", {}).get("use_elevation", False):
        raise ValueError("EM-ENS-V1 grid.py requires features.use_elevation to be false.")

    grid_cfg = cfg["grid"]
    lat_min = float(grid_cfg["lat_min"])
    lat_max = float(grid_cfg["lat_max"])
    lon_min = float(grid_cfg["lon_min"])
    lon_max = float(grid_cfg["lon_max"])
    resolution = float(grid_cfg["resolution"])

    coords_lat_lon, lats, lons = generate_native_grid_arrays(
        lat_min=lat_min,
        lat_max=lat_max,
        lon_min=lon_min,
        lon_max=lon_max,
        resolution=resolution,
    )
    return NativeGrid(
        lats=lats,
        lons=lons,
        coords_lat_lon=coords_lat_lon,
        lat_min=lat_min,
        lat_max=lat_max,
        lon_min=lon_min,
        lon_max=lon_max,
        resolution=resolution,
    )


def compare_grid_to_netcdf(grid: NativeGrid, netcdf_path: str | Path) -> dict[str, Any]:
    """Compare a `NativeGrid` against `lat` and `lon` coordinates in a NetCDF file."""
    import xarray as xr

    path = Path(netcdf_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Reference NetCDF not found: {path}")

    with xr.open_dataset(path) as ds:
        ref_lats = np.asarray(ds["lat"].values)
        ref_lons = np.asarray(ds["lon"].values)

    same_shape = (grid.lats.shape == ref_lats.shape) and (grid.lons.shape == ref_lons.shape)
    exact_lat = bool(np.array_equal(grid.lats, ref_lats))
    exact_lon = bool(np.array_equal(grid.lons, ref_lons))
    max_abs_lat = float(np.max(np.abs(grid.lats - ref_lats))) if grid.lats.shape == ref_lats.shape else float("nan")
    max_abs_lon = float(np.max(np.abs(grid.lons - ref_lons))) if grid.lons.shape == ref_lons.shape else float("nan")

    return {
        "reference_path": str(path),
        "ref_n_lat": int(ref_lats.shape[0]),
        "ref_n_lon": int(ref_lons.shape[0]),
        "ref_lat_dtype": str(ref_lats.dtype),
        "ref_lon_dtype": str(ref_lons.dtype),
        "same_shape": same_shape,
        "exact_lat_equal": exact_lat,
        "exact_lon_equal": exact_lon,
        "max_abs_lat_diff": max_abs_lat,
        "max_abs_lon_diff": max_abs_lon,
    }


def format_grid_report(
    grid: NativeGrid,
    comparison: dict[str, Any] | None = None,
) -> str:
    """Format a concise technical summary of the native EM grid."""
    corners = grid.corners()
    lat_diffs = np.diff(grid.lats)
    lon_diffs = np.diff(grid.lons)
    lines = [
        "=" * 74,
        "EM-ENS-V1 — NATIVE 0.1-DEGREE INTERPOLATION GRID (NO ELEVATION)",
        "=" * 74,
        f"Dimensions (lat x lon)  : {grid.n_lat} x {grid.n_lon} = {grid.n_cells} pixels",
        f"Dtype (lat / lon)       : {grid.lats.dtype} / {grid.lons.dtype}",
        f"Configured bounds       : lat=[{grid.lat_min}, {grid.lat_max}], lon=[{grid.lon_min}, {grid.lon_max}], res={grid.resolution}",
        f"Exact lat range         : [{grid.lats[0]!r} .. {grid.lats[-1]!r}] (step [{lat_diffs.min()!r}, {lat_diffs.max()!r}])",
        f"Exact lon range         : [{grid.lons[0]!r} .. {grid.lons[-1]!r}] (step [{lon_diffs.min()!r}, {lon_diffs.max()!r}])",
        f"Flattened array shape   : {grid.coords_lat_lon.shape} (order: lat outer, lon inner / C-order)",
        f"Corner SW (idx 0)       : {corners['south_west']}",
        f"Corner SE (idx {grid.n_lon - 1})     : {corners['south_east']}",
        f"Corner NW (idx {(grid.n_lat - 1) * grid.n_lon})   : {corners['north_west']}",
        f"Corner NE (idx {grid.n_cells - 1})   : {corners['north_east']}",
    ]
    if comparison is not None:
        lines.extend(
            [
                "-" * 74,
                f"Comparison vs NetCDF    : {comparison['reference_path']}",
                f"Reference dims          : {comparison['ref_n_lat']} x {comparison['ref_n_lon']} ({comparison['ref_lat_dtype']} / {comparison['ref_lon_dtype']})",
                f"Exact bit-for-bit match : lat={comparison['exact_lat_equal']}, lon={comparison['exact_lon_equal']}",
                f"Max abs diff (lat/lon)  : {comparison['max_abs_lat_diff']:.3e} / {comparison['max_abs_lon_diff']:.3e}",
            ]
        )
    lines.append("=" * 74)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and inspect the native 0.1-degree EM interpolation grid."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--compare-nc",
        type=Path,
        default=None,
        help="Optional NetCDF file (e.g. data/generated/interpolation_output/eobs.nc) to compare coordinates against.",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    grid = build_native_grid(config_path=args.config)
    comparison = (
        compare_grid_to_netcdf(grid, args.compare_nc)
        if args.compare_nc is not None
        else None
    )
    print(format_grid_report(grid, comparison=comparison))
    if comparison is not None and not (
        comparison["exact_lat_equal"] and comparison["exact_lon_equal"]
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
