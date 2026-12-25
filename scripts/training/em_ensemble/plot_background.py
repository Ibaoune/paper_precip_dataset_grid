#!/usr/bin/env python3
"""Reproducible scientific diagnostic figures (F01-F05) for EM-ENS-V1 monthly TPS.

Generates standardized publication-grade figures (300 dpi individual PNGs plus a
combined multi-page PDF) from the saved outputs of `background.py`:

- F01: Observed monthly precipitation.
- F02: TPS monthly precipitation background.
- F03: Side-by-side comparison of observed and TPS monthly precipitation (shared scale).
- F03 (overlay diagnostic): Observed monthly precipitation overlaid on TPS background.
- F04: Observed versus fitted monthly precipitation (1:1 diagonal and in-sample metrics).
- F05: Monthly TPS fitting residuals (zero-centered diverging scale).

Uses the Moroccan administrative boundaries already available in the project
(`data/raw/boundaries/DA_12Region_Shapefiles/DA_REGIONS_12R.shp`), a shared
sequential precipitation color scale across comparable precipitation maps, a
zero-centered diverging scale for residuals, distinct symbols for physical
stations versus ERA5 pseudo-stations, units in `mm/month`, and a strict
distinction between in-sample fitting diagnostics and independent validation.
"""

from __future__ import annotations

import argparse
import calendar
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.prepared import prep
import xarray as xr

try:
    from scripts.training.em_ensemble.background import resolve_monthly_output_dir
    from scripts.training.em_ensemble.prepare_data import (
        DEFAULT_CONFIG_PATH,
        PROJECT_ROOT,
        load_config,
    )
except ModuleNotFoundError:
    from background import resolve_monthly_output_dir  # type: ignore[no-redef]
    from prepare_data import (  # type: ignore[no-redef]
        DEFAULT_CONFIG_PATH,
        PROJECT_ROOT,
        load_config,
    )


# Shared sequential precipitation bounds (mm/month) for comparable fields
PRECIP_BOUNDS = np.array(
    [0.0, 5.0, 15.0, 30.0, 50.0, 75.0, 100.0, 125.0, 150.0, 175.0, 200.0, 250.0],
    dtype=float,
)
# Zero-centered symmetric diverging residual bounds (mm/month) for F05
RESIDUAL_BOUNDS = np.array(
    [-75.0, -50.0, -30.0, -15.0, -5.0, 5.0, 15.0, 30.0, 50.0, 75.0],
    dtype=float,
)
MAP_EXTENT = (-17.4, -0.5, 20.5, 36.4)  # (lon_min, lon_max, lat_min, lat_max)
MEAN_LAT_DEG = 28.5


def _configure_matplotlib_style() -> None:
    """Apply clean publication-grade matplotlib typography and styling."""
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.8,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#374151",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _format_lon(val: float, _pos: int) -> str:
    if abs(val) < 1e-9:
        return "0°"
    return f"{abs(val):.0f}°W" if val < 0 else f"{val:.0f}°E"


def _format_lat(val: float, _pos: int) -> str:
    if abs(val) < 1e-9:
        return "0°"
    return f"{val:.0f}°N" if val > 0 else f"{abs(val):.0f}°S"


def _resolve_shapefile_path(
    config: dict[str, Any],
    shapefile_path: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    if shapefile_path is not None:
        candidate = shapefile_path.expanduser()
    else:
        rel = config.get("visualization", {}).get(
            "morocco_shapefile",
            "data/raw/boundaries/DA_12Region_Shapefiles/DA_REGIONS_12R.shp",
        )
        candidate = Path(rel)
    if not candidate.is_absolute():
        candidate = (project_root / candidate).resolve()
    if not candidate.exists():
        raise FileNotFoundError(f"Morocco boundary shapefile not found: {candidate}")
    return candidate


def _resolve_figures_dir(
    config: dict[str, Any],
    year: int,
    month: int,
    output_dir: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    if output_dir is not None:
        target = output_dir.expanduser()
        if not target.is_absolute():
            target = (project_root / target).resolve()
        return target
    out_cfg = config.get("outputs", {})
    root_rel = out_cfg.get("root_dir", "data/generated/em_ensemble_v1")
    fig_sub = out_cfg.get("figures_subdir", "figures")
    base = Path(root_rel)
    if not base.is_absolute():
        base = project_root / base
    return (base / fig_sub / f"monthly_background_{year:04d}_{month:02d}").resolve()


def load_morocco_geometries(
    shapefile_path: Path,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, Any]:
    """Load Morocco 12-region shapefile in WGS84, dissolved border, and union polygon."""
    regions = gpd.read_file(shapefile_path)
    if regions.crs is not None and regions.crs.to_epsg() != 4326:
        regions = regions.to_crs(epsg=4326)
    national = regions.dissolve()
    union_poly = unary_union(regions.geometry)
    return regions, national, union_poly


def compute_morocco_mask(lats: np.ndarray, lons: np.ndarray, union_poly: Any) -> np.ndarray:
    """Return boolean `(n_lat, n_lon)` mask of grid centers covered by Morocco."""
    prepared = prep(union_poly)
    lon2d, lat2d = np.meshgrid(lons, lats)
    mask = np.array(
        [prepared.covers(Point(x, y)) for x, y in zip(lon2d.ravel(), lat2d.ravel())],
        dtype=bool,
    ).reshape(lon2d.shape)
    return mask


def _centers_to_edges(coords: np.ndarray) -> np.ndarray:
    """Convert monotonic 1D coordinate centers into cell edges for `pcolormesh`."""
    arr = np.asarray(coords, dtype=np.float64)
    diffs = np.diff(arr)
    edges = np.empty(arr.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (arr[:-1] + arr[1:])
    edges[0] = arr[0] - 0.5 * diffs[0]
    edges[-1] = arr[-1] + 0.5 * diffs[-1]
    return edges


def _style_morocco_map_axis(
    ax: plt.Axes,
    regions: gpd.GeoDataFrame,
    national: gpd.GeoDataFrame,
    fill_land: bool = True,
    show_ylabel: bool = True,
) -> None:
    """Apply clean, light Morocco map framing, boundaries, graticule, and aspect ratio."""
    ax.set_facecolor("#f3f6fa")
    if fill_land:
        national.plot(ax=ax, facecolor="#fafaf8", edgecolor="none", zorder=1)
    regions.boundary.plot(
        ax=ax,
        edgecolor="#94a3b8",
        linewidth=0.25,
        alpha=0.45,
        zorder=3,
    )
    national.boundary.plot(
        ax=ax,
        edgecolor="#1f2937",
        linewidth=0.95,
        zorder=4,
    )

    ax.set_xlim(MAP_EXTENT[0], MAP_EXTENT[1])
    ax.set_ylim(MAP_EXTENT[2], MAP_EXTENT[3])
    ax.set_aspect(1.0 / np.cos(np.deg2rad(MEAN_LAT_DEG)))

    ax.set_xticks(np.arange(-16.0, 0.1, 4.0))
    ax.set_yticks(np.arange(22.0, 36.1, 3.0))
    ax.xaxis.set_major_formatter(FuncFormatter(_format_lon))
    ax.yaxis.set_major_formatter(FuncFormatter(_format_lat))
    ax.set_xlabel("Longitude")
    if show_ylabel:
        ax.set_ylabel("Latitude")
    else:
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelleft=False)
    ax.grid(True, linestyle=":", linewidth=0.35, color="#94a3b8", alpha=0.40, zorder=0)


def _plot_station_points(
    ax: plt.Axes,
    fit_df: pd.DataFrame,
    values_col: str,
    cmap: mpl.colors.Colormap,
    norm: mpl.colors.Normalize,
    phys_size: float = 34.0,
    era5_size: float = 62.0,
) -> None:
    """Plot physical stations (circles) and ERA5 pseudo-stations (triangles)."""
    phys = fit_df.loc[~fit_df["is_era5"]]
    era5 = fit_df.loc[fit_df["is_era5"]]

    ax.scatter(
        phys["Longitude"],
        phys["Latitude"],
        c=phys[values_col],
        cmap=cmap,
        norm=norm,
        marker="o",
        s=phys_size,
        edgecolors="#111827",
        linewidths=0.45,
        zorder=5,
    )
    ax.scatter(
        era5["Longitude"],
        era5["Latitude"],
        c=era5[values_col],
        cmap=cmap,
        norm=norm,
        marker="^",
        s=era5_size,
        edgecolors="#111827",
        linewidths=0.75,
        zorder=6,
    )


def _add_station_type_legend(
    ax: plt.Axes,
    n_phys: int,
    n_era5: int,
    loc: str = "lower right",
) -> None:
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#cbd5e1",
            markeredgecolor="#111827",
            markeredgewidth=0.6,
            markersize=6.4,
            label=f"Physical stations (n = {n_phys})",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            markerfacecolor="#cbd5e1",
            markeredgecolor="#111827",
            markeredgewidth=0.75,
            markersize=7.2,
            label=f"ERA5 points (n = {n_era5})",
        ),
    ]
    ax.legend(
        handles=handles,
        loc=loc,
        frameon=True,
        facecolor="white",
        edgecolor="#d1d5db",
        framealpha=0.92,
        borderpad=0.45,
        handletextpad=0.45,
    )


def _build_shared_precip_cmap_norm() -> tuple[mpl.colors.Colormap, BoundaryNorm]:
    cmap = mpl.colormaps["YlGnBu"].copy()
    cmap.set_over("#081d58")
    norm = BoundaryNorm(PRECIP_BOUNDS, ncolors=cmap.N, extend="max")
    return cmap, norm


def _build_residual_cmap_norm() -> tuple[mpl.colors.Colormap, BoundaryNorm]:
    cmap = mpl.colormaps["RdBu"].copy()
    cmap.set_under("#4d0000")
    cmap.set_over("#053061")
    norm = BoundaryNorm(RESIDUAL_BOUNDS, ncolors=cmap.N, extend="both")
    return cmap, norm


def _make_f01_observed_map(
    fit_df: pd.DataFrame,
    regions: gpd.GeoDataFrame,
    national: gpd.GeoDataFrame,
    period_label: str,
) -> plt.Figure:
    """F01: Spatial distribution of observed monthly precipitation."""
    cmap, norm = _build_shared_precip_cmap_norm()
    fig, ax = plt.subplots(figsize=(7.2, 6.4), constrained_layout=True)

    _style_morocco_map_axis(ax, regions, national, fill_land=True)
    _plot_station_points(ax, fit_df, "observed_monthly_total_mm", cmap, norm)

    n_phys = int((~fit_df["is_era5"]).sum())
    n_era5 = int(fit_df["is_era5"].sum())
    _add_station_type_legend(ax, n_phys=n_phys, n_era5=n_era5, loc="lower right")

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(
        sm,
        ax=ax,
        extend="max",
        ticks=PRECIP_BOUNDS,
        fraction=0.044,
        pad=0.025,
        shrink=0.88,
    )
    cbar.set_label("Monthly Precipitation (mm/month)")

    ax.set_title(
        f"Observed Monthly Precipitation ({period_label})",
        pad=8,
    )
    return fig


def _make_f02_tps_background_map(
    lats: np.ndarray,
    lons: np.ndarray,
    field_nonneg_masked: np.ndarray,
    regions: gpd.GeoDataFrame,
    national: gpd.GeoDataFrame,
    period_label: str,
) -> plt.Figure:
    """F02: TPS monthly precipitation background."""
    cmap, norm = _build_shared_precip_cmap_norm()
    fig, ax = plt.subplots(figsize=(7.2, 6.4), constrained_layout=True)

    _style_morocco_map_axis(ax, regions, national, fill_land=True)
    lon_edges = _centers_to_edges(lons)
    lat_edges = _centers_to_edges(lats)
    mesh = ax.pcolormesh(
        lon_edges,
        lat_edges,
        field_nonneg_masked,
        cmap=cmap,
        norm=norm,
        shading="flat",
        zorder=2,
    )

    cbar = fig.colorbar(
        mesh,
        ax=ax,
        extend="max",
        ticks=PRECIP_BOUNDS,
        fraction=0.044,
        pad=0.025,
        shrink=0.88,
    )
    cbar.set_label("Monthly Precipitation (mm/month)")

    ax.set_title(
        f"TPS Monthly Precipitation Background ({period_label})",
        pad=8,
    )
    return fig


def _make_f03_side_by_side_map(
    lats: np.ndarray,
    lons: np.ndarray,
    field_nonneg_masked: np.ndarray,
    fit_df: pd.DataFrame,
    regions: gpd.GeoDataFrame,
    national: gpd.GeoDataFrame,
    period_label: str,
) -> plt.Figure:
    """F03: Side-by-side comparison of observed and TPS monthly precipitation."""
    cmap, norm = _build_shared_precip_cmap_norm()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.9), constrained_layout=True)

    # (a) Observed monthly precipitation
    ax_obs = axes[0]
    _style_morocco_map_axis(ax_obs, regions, national, fill_land=True, show_ylabel=True)
    _plot_station_points(
        ax_obs,
        fit_df,
        "observed_monthly_total_mm",
        cmap,
        norm,
        phys_size=30.0,
        era5_size=56.0,
    )
    n_phys = int((~fit_df["is_era5"]).sum())
    n_era5 = int(fit_df["is_era5"].sum())
    _add_station_type_legend(ax_obs, n_phys=n_phys, n_era5=n_era5, loc="lower right")
    ax_obs.set_title("(a) Observed monthly precipitation", fontsize=10.8, pad=6)

    # (b) TPS monthly precipitation background
    ax_tps = axes[1]
    _style_morocco_map_axis(ax_tps, regions, national, fill_land=True, show_ylabel=False)
    lon_edges = _centers_to_edges(lons)
    lat_edges = _centers_to_edges(lats)
    mesh = ax_tps.pcolormesh(
        lon_edges,
        lat_edges,
        field_nonneg_masked,
        cmap=cmap,
        norm=norm,
        shading="flat",
        zorder=2,
    )
    ax_tps.set_title("(b) TPS monthly precipitation background", fontsize=10.8, pad=6)

    cbar = fig.colorbar(
        mesh,
        ax=axes,
        extend="max",
        ticks=PRECIP_BOUNDS,
        fraction=0.028,
        pad=0.02,
        shrink=0.88,
    )
    cbar.set_label("Monthly Precipitation (mm/month)")

    fig.suptitle(
        f"Observed and Interpolated Monthly Precipitation ({period_label})",
        fontsize=12.0,
        fontweight="bold",
    )
    return fig


def _make_f03_overlay_map(
    lats: np.ndarray,
    lons: np.ndarray,
    field_nonneg_masked: np.ndarray,
    fit_df: pd.DataFrame,
    regions: gpd.GeoDataFrame,
    national: gpd.GeoDataFrame,
    period_label: str,
) -> plt.Figure:
    """F03 diagnostic overlay: Observed precipitation overlaid on TPS background."""
    cmap, norm = _build_shared_precip_cmap_norm()
    fig, ax = plt.subplots(figsize=(7.2, 6.4), constrained_layout=True)

    _style_morocco_map_axis(ax, regions, national, fill_land=True)
    lon_edges = _centers_to_edges(lons)
    lat_edges = _centers_to_edges(lats)
    mesh = ax.pcolormesh(
        lon_edges,
        lat_edges,
        field_nonneg_masked,
        cmap=cmap,
        norm=norm,
        shading="flat",
        zorder=2,
    )
    _plot_station_points(
        ax,
        fit_df,
        "observed_monthly_total_mm",
        cmap,
        norm,
        phys_size=30.0,
        era5_size=58.0,
    )

    n_phys = int((~fit_df["is_era5"]).sum())
    n_era5 = int(fit_df["is_era5"].sum())
    _add_station_type_legend(ax, n_phys=n_phys, n_era5=n_era5, loc="lower right")

    cbar = fig.colorbar(
        mesh,
        ax=ax,
        extend="max",
        ticks=PRECIP_BOUNDS,
        fraction=0.044,
        pad=0.025,
        shrink=0.88,
    )
    cbar.set_label("Monthly Precipitation (mm/month)")

    ax.set_title(
        f"Observed and TPS Monthly Precipitation Overlay ({period_label})",
        pad=8,
    )
    return fig


def _make_f04_observed_vs_fitted_scatter(
    fit_df: pd.DataFrame,
    summary_stats: dict[str, Any],
    period_label: str,
) -> plt.Figure:
    """F04: Observed versus fitted monthly precipitation (in-sample diagnostics)."""
    fig, ax = plt.subplots(figsize=(6.8, 6.4), constrained_layout=True)

    phys = fit_df.loc[~fit_df["is_era5"]]
    era5 = fit_df.loc[fit_df["is_era5"]]

    ax.scatter(
        phys["observed_monthly_total_mm"],
        phys["fitted_nonneg_mm"],
        marker="o",
        s=40,
        color="#1d4ed8",
        alpha=0.78,
        edgecolors="#0f172a",
        linewidths=0.45,
        label=f"Physical stations (n = {len(phys)})",
        zorder=4,
    )
    ax.scatter(
        era5["observed_monthly_total_mm"],
        era5["fitted_nonneg_mm"],
        marker="^",
        s=68,
        color="#ea580c",
        alpha=0.92,
        edgecolors="#0f172a",
        linewidths=0.75,
        label=f"ERA5 points (n = {len(era5)})",
        zorder=5,
    )

    max_val = float(
        max(
            fit_df["observed_monthly_total_mm"].max(),
            fit_df["fitted_nonneg_mm"].max(),
        )
    )
    axis_max = float(np.ceil((max_val * 1.06) / 20.0) * 20.0)
    ax.plot(
        [0.0, axis_max],
        [0.0, axis_max],
        linestyle="--",
        color="#1f2937",
        linewidth=1.15,
        label="1:1 line",
        zorder=3,
    )

    ax.set_xlim(-5.0, axis_max)
    ax.set_ylim(-5.0, axis_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.35, color="#94a3b8", alpha=0.45, zorder=0)
    ax.set_xlabel("Observed Monthly Precipitation (mm/month)")
    ax.set_ylabel("Fitted Monthly Precipitation (mm/month)")

    m_all = summary_stats["in_sample_fitting_diagnostics"]["nonneg"]["all_fit"]
    metrics_text = (
        "In-sample fit (not independent validation)\n"
        f"n = {m_all['n']}   |   r = {m_all['pearson_r']:.3f}   |   R² = {m_all['r2']:.3f}\n"
        f"RMSE = {m_all['rmse_mm']:.2f} mm/month\n"
        f"MAE = {m_all['mae_mm']:.2f} mm/month\n"
        f"Bias = {m_all['bias_pred_minus_obs_mm']:+.2f} mm/month"
    )
    ax.text(
        0.035,
        0.965,
        metrics_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.8,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "white",
            "edgecolor": "#d1d5db",
            "alpha": 0.94,
        },
        zorder=6,
    )

    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#d1d5db",
        framealpha=0.94,
    )

    ax.set_title(
        f"Observed versus Fitted Monthly Precipitation ({period_label})",
        pad=8,
    )
    return fig


def _make_f05_residuals_map(
    fit_df: pd.DataFrame,
    regions: gpd.GeoDataFrame,
    national: gpd.GeoDataFrame,
    period_label: str,
) -> plt.Figure:
    """F05: Spatial distribution of monthly TPS fitting residuals."""
    cmap, norm = _build_residual_cmap_norm()
    fig, ax = plt.subplots(figsize=(7.2, 6.4), constrained_layout=True)

    _style_morocco_map_axis(ax, regions, national, fill_land=True)
    ordered_df = fit_df.assign(_abs_res=fit_df["residual_raw_mm"].abs()).sort_values(
        "_abs_res", ascending=True
    )
    _plot_station_points(ax, ordered_df, "residual_raw_mm", cmap, norm)

    n_phys = int((~fit_df["is_era5"]).sum())
    n_era5 = int(fit_df["is_era5"].sum())
    _add_station_type_legend(ax, n_phys=n_phys, n_era5=n_era5, loc="lower right")

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(
        sm,
        ax=ax,
        extend="both",
        ticks=RESIDUAL_BOUNDS,
        fraction=0.044,
        pad=0.025,
        shrink=0.88,
    )
    cbar.set_label("TPS Fitting Residual: Observed − Fitted (mm/month)")

    ax.text(
        0.025,
        0.975,
        "In-sample fitting residuals\n(not independent validation)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": "white",
            "edgecolor": "#d1d5db",
            "alpha": 0.92,
        },
        zorder=7,
    )

    ax.set_title(
        f"Monthly TPS Fitting Residuals ({period_label})",
        pad=8,
    )
    return fig


def generate_monthly_tps_figures(
    config: dict[str, Any] | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    year: int | None = None,
    month: int | None = None,
    background_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    shapefile_path: str | Path | None = None,
    dpi: int | None = None,
) -> dict[str, Path]:
    """Generate standardized F01-F05 PNGs (300 dpi) and combined multi-page PDF."""
    _configure_matplotlib_style()

    cfg = config if config is not None else load_config(config_path)
    pilot_cfg = cfg.get("pilot", {})
    target_year = int(pilot_cfg.get("year", 2014) if year is None else year)
    target_month = int(pilot_cfg.get("month", 1) if month is None else month)
    fig_dpi = int(cfg.get("visualization", {}).get("dpi", 300) if dpi is None else dpi)

    bg_dir = resolve_monthly_output_dir(
        config=cfg,
        year=target_year,
        month=target_month,
        output_dir=background_dir,
    )
    fig_dir = _resolve_figures_dir(
        config=cfg,
        year=target_year,
        month=target_month,
        output_dir=Path(output_dir) if output_dir is not None else None,
    )
    fig_dir.mkdir(parents=True, exist_ok=True)

    tag = f"{target_year:04d}_{target_month:02d}"
    period_label = f"{calendar.month_name[target_month]} {target_year}"

    nc_path = bg_dir / f"em_ens_v1_monthly_tps_background_{tag}.nc"
    stations_path = bg_dir / f"station_diagnostics_{tag}.csv"
    summary_path = bg_dir / f"summary_statistics_{tag}.json"

    for p in (nc_path, stations_path, summary_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Expected monthly TPS output not found: {p}. Run background.py first."
            )

    shp_path = _resolve_shapefile_path(
        cfg,
        shapefile_path=Path(shapefile_path) if shapefile_path is not None else None,
    )
    regions, national, union_poly = load_morocco_geometries(shp_path)

    with xr.open_dataset(nc_path) as ds:
        lats = np.asarray(ds["lat"].values, dtype=np.float64)
        lons = np.asarray(ds["lon"].values, dtype=np.float64)
        nonneg_2d = np.asarray(ds["precip_background_nonneg"].values, dtype=np.float64)

    station_df = pd.read_csv(stations_path, dtype={"Station": str})
    fit_df = station_df.loc[station_df["selected_for_tps"]].copy()

    with summary_path.open("r", encoding="utf-8") as fh:
        summary_stats = json.load(fh)

    morocco_mask = compute_morocco_mask(lats, lons, union_poly)
    field_nonneg_masked = np.where(morocco_mask, nonneg_2d, np.nan)

    figures_spec: list[tuple[str, str, plt.Figure]] = [
        (
            "F01",
            f"F01_observed_monthly_precipitation_{tag}.png",
            _make_f01_observed_map(fit_df, regions, national, period_label),
        ),
        (
            "F02",
            f"F02_tps_monthly_precipitation_background_{tag}.png",
            _make_f02_tps_background_map(
                lats,
                lons,
                field_nonneg_masked,
                regions,
                national,
                period_label,
            ),
        ),
        (
            "F03",
            f"F03_observed_and_interpolated_monthly_precipitation_{tag}.png",
            _make_f03_side_by_side_map(
                lats,
                lons,
                field_nonneg_masked,
                fit_df,
                regions,
                national,
                period_label,
            ),
        ),
        (
            "F03_overlay",
            f"F03_overlay_observed_and_interpolated_monthly_precipitation_{tag}.png",
            _make_f03_overlay_map(
                lats,
                lons,
                field_nonneg_masked,
                fit_df,
                regions,
                national,
                period_label,
            ),
        ),
        (
            "F04",
            f"F04_observed_vs_fitted_monthly_precipitation_{tag}.png",
            _make_f04_observed_vs_fitted_scatter(
                fit_df, summary_stats, period_label
            ),
        ),
        (
            "F05",
            f"F05_spatial_distribution_tps_residuals_{tag}.png",
            _make_f05_residuals_map(fit_df, regions, national, period_label),
        ),
    ]

    output_paths: dict[str, Path] = {}
    pdf_path = fig_dir / f"EM_ENS_V1_monthly_tps_diagnostics_{tag}.pdf"

    with PdfPages(pdf_path) as pdf:
        info = pdf.infodict()
        info["Title"] = f"EM-ENS-V1 Monthly TPS Background Diagnostics ({period_label})"
        info["Subject"] = "Cornes et al. (2018) full 2D TPS monthly background without elevation"
        for key, filename, fig in figures_spec:
            png_path = fig_dir / filename
            fig.savefig(png_path, dpi=fig_dpi, bbox_inches="tight")
            pdf.savefig(fig, dpi=fig_dpi, bbox_inches="tight")
            plt.close(fig)
            output_paths[key] = png_path

    output_paths["PDF"] = pdf_path
    return output_paths


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate standardized publication-quality diagnostic figures "
            "(PNG 300 dpi and combined PDF) for the EM-ENS-V1 monthly TPS background."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--year", type=int, default=None)
    parser.add_argument("--month", type=int, choices=range(1, 13), default=None)
    parser.add_argument("--background-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--shapefile", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=None)
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    paths = generate_monthly_tps_figures(
        config_path=args.config,
        year=args.year,
        month=args.month,
        background_dir=args.background_dir,
        output_dir=args.output_dir,
        shapefile_path=args.shapefile,
        dpi=args.dpi,
    )
    print("=" * 74)
    print("EM-ENS-V1 — MONTHLY TPS DIAGNOSTIC FIGURES GENERATED")
    print("=" * 74)
    for key, path in paths.items():
        print(f"  {key:<12s}: {path}")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
