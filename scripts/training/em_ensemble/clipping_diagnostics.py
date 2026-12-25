#!/usr/bin/env python3
"""Regional diagnostics of negative monthly TPS predictions and zero clipping.

Quantifies negative raw TPS predictions and the effect of post-hoc zero clipping
(`nonneg = max(0, raw)`, adjustment `nonneg - raw >= 0`) over Morocco and across
each Moroccan administrative region (`DA_REGIONS_12R.shp`), without modifying
the clipping rule itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point
from shapely.prepared import prep


def assign_disjoint_region_ids(
    lats: np.ndarray,
    lons: np.ndarray,
    regions_gdf: gpd.GeoDataFrame,
    code_col: str = "Code_Regio",
) -> tuple[np.ndarray, pd.DataFrame]:
    """Assign each `(lat, lon)` grid cell center to at most one administrative region.

    Regions are sorted deterministically by `code_col` (when present) and cells
    lying on shared internal borders are assigned strictly once so regional pixel
    counts partition the Morocco union mask without double counting.
    """
    gdf = regions_gdf.copy()
    if code_col in gdf.columns:
        gdf = gdf.sort_values(code_col).reset_index(drop=True)
    else:
        gdf = gdf.reset_index(drop=True)

    lon2d, lat2d = np.meshgrid(np.asarray(lons, dtype=np.float64), np.asarray(lats, dtype=np.float64))
    n_lat, n_lon = lon2d.shape
    flat_lons = lon2d.ravel()
    flat_lats = lat2d.ravel()
    points = [Point(x, y) for x, y in zip(flat_lons, flat_lats)]

    region_idx = np.full(flat_lons.size, -1, dtype=np.int32)
    for idx, geom in enumerate(gdf.geometry):
        prepared = prep(geom)
        unassigned = np.flatnonzero(region_idx == -1)
        for pos in unassigned:
            if prepared.covers(points[pos]):
                region_idx[pos] = idx

    return region_idx.reshape((n_lat, n_lon)), gdf


def _summarize_mask_clipping(
    raw_2d: np.ndarray,
    nonneg_2d: np.ndarray,
    mask: np.ndarray,
    region_code: str,
    region_name: str,
) -> dict[str, Any]:
    """Compute clipping statistics on a boolean spatial mask."""
    raw_vals = raw_2d[mask]
    nonneg_vals = nonneg_2d[mask]
    adj_vals = nonneg_vals - raw_vals
    n_pixels = int(raw_vals.size)

    if n_pixels == 0:
        return {
            "region_code": region_code,
            "region_name": region_name,
            "n_pixels": 0,
            "n_negative_pixels": 0,
            "pct_negative_pixels": np.nan,
            "raw_min_mm": np.nan,
            "raw_mean_mm": np.nan,
            "nonneg_mean_mm": np.nan,
            "mean_clipping_adjustment_mm": np.nan,
            "mean_clipping_on_negative_pixels_mm": np.nan,
            "max_clipping_adjustment_mm": np.nan,
            "delta_regional_mean_mm": np.nan,
            "delta_regional_mean_pct": np.nan,
        }

    neg_mask = raw_vals < 0.0
    n_neg = int(np.sum(neg_mask))
    pct_neg = 100.0 * n_neg / n_pixels
    raw_min = float(np.min(raw_vals))
    raw_mean = float(np.mean(raw_vals))
    nonneg_mean = float(np.mean(nonneg_vals))
    mean_adj = float(np.mean(adj_vals))
    mean_adj_neg = float(np.mean(adj_vals[neg_mask])) if n_neg > 0 else 0.0
    max_adj = float(np.max(adj_vals))
    delta_mean = float(nonneg_mean - raw_mean)
    delta_pct = float(100.0 * delta_mean / raw_mean) if raw_mean > 0.0 else np.nan

    return {
        "region_code": region_code,
        "region_name": region_name,
        "n_pixels": n_pixels,
        "n_negative_pixels": n_neg,
        "pct_negative_pixels": pct_neg,
        "raw_min_mm": raw_min,
        "raw_mean_mm": raw_mean,
        "nonneg_mean_mm": nonneg_mean,
        "mean_clipping_adjustment_mm": mean_adj,
        "mean_clipping_on_negative_pixels_mm": mean_adj_neg,
        "max_clipping_adjustment_mm": max_adj,
        "delta_regional_mean_mm": delta_mean,
        "delta_regional_mean_pct": delta_pct,
    }


def compute_regional_clipping_diagnostics(
    lats: np.ndarray,
    lons: np.ndarray,
    raw_2d: np.ndarray,
    nonneg_2d: np.ndarray,
    regions_gdf: gpd.GeoDataFrame,
    code_col: str = "Code_Regio",
    name_col: str = "Nom_Region",
) -> pd.DataFrame:
    """Quantify negative predictions and zero clipping (`nonneg - raw`) per region and over Morocco."""
    raw = np.asarray(raw_2d, dtype=np.float64)
    nonneg = np.asarray(nonneg_2d, dtype=np.float64)
    expected_shape = (len(lats), len(lons))

    if raw.shape != expected_shape or nonneg.shape != expected_shape:
        raise ValueError(
            f"Expected raw/nonneg shapes {expected_shape}, got {raw.shape} and {nonneg.shape}."
        )
    if not (np.all(np.isfinite(raw)) and np.all(np.isfinite(nonneg))):
        raise ValueError("Non-finite values found in raw or non-negative TPS fields.")
    if not np.allclose(nonneg, np.maximum(raw, 0.0), rtol=0.0, atol=1e-12):
        raise ValueError("nonneg_2d does not match max(0, raw_2d).")

    region_ids, ordered_gdf = assign_disjoint_region_ids(
        lats=lats,
        lons=lons,
        regions_gdf=regions_gdf,
        code_col=code_col,
    )

    rows: list[dict[str, Any]] = []
    for idx, row in ordered_gdf.iterrows():
        code = str(row[code_col]).strip() if code_col in ordered_gdf.columns else f"{idx + 1:02d}"
        name = str(row[name_col]).strip() if name_col in ordered_gdf.columns else f"Region_{idx + 1:02d}"
        rows.append(
            _summarize_mask_clipping(
                raw_2d=raw,
                nonneg_2d=nonneg,
                mask=(region_ids == idx),
                region_code=code,
                region_name=name,
            )
        )

    # Total over Morocco (disjoint union of all regions)
    rows.append(
        _summarize_mask_clipping(
            raw_2d=raw,
            nonneg_2d=nonneg,
            mask=(region_ids >= 0),
            region_code="ALL",
            region_name="Morocco (Total)",
        )
    )
    return pd.DataFrame(rows)


def save_regional_clipping_csv(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save regional clipping diagnostics DataFrame to CSV."""
    path = Path(output_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
