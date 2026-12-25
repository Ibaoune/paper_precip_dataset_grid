#!/usr/bin/env python3
"""Data preparation, integrity auditing, and diagnostics for EM-ENS-V1.

This module prepares daily station precipitation observations for the
Cornes et al. (2018) ensemble EM workflow (V1, without elevation).

Design principles
-----------------
1. Configurable input paths (YAML profile or explicit CLI path).
2. Preserves ERA5 auxiliary pseudo-stations (A-J) whenever present and
   explicitly distinguishes physical observations from ERA5 points.
3. Excludes the 10 independent validation stations identically to the
   historical deterministic EM implementation (`scripts/training/eobs/main.py`).
4. Audits station identifiers, coordinates, physical bounds, and duplicates.
5. Strictly refuses any silent resolution of duplicates or coordinate
   conflicts (`DuplicateDataError` raised in normal preparation mode;
   no rows are ever silently dropped, merged, or modified).
6. Computes daily available/wet counts and monthly completeness diagnostics.
7. Operates entirely without elevation data.
8. Keeps console diagnostics aggregated so no individual confidential
   station observations, names, or coordinates are exposed.
"""

from __future__ import annotations

import argparse
import calendar
from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")

WET_CLASSES: tuple[tuple[str, int, int | None], ...] = (
    ("0", 0, 0),
    ("1-3", 1, 3),
    ("4-9", 4, 9),
    ("10-19", 10, 19),
    ("20-49", 20, 49),
    ("50-99", 50, 99),
    (">=100", 100, None),
)


class DataIntegrityError(ValueError):
    """Base error raised when input station data fail integrity checks."""

    def __init__(self, message: str, report: "IntegrityReport | None" = None) -> None:
        super().__init__(message)
        self.report = report


class DuplicateDataError(DataIntegrityError):
    """Raised when duplicate observations or coordinate conflicts are detected.

    EM-ENS-V1 strictly refuses any silent deduplication or coordinate selection.
    """


@dataclass(frozen=True)
class IntegrityReport:
    """Aggregated, confidentiality-safe data integrity summary."""

    input_path: Path
    total_rows_loaded: int
    rows_after_period_filter: int
    rows_excluded_validation: int
    rows_retained: int
    validation_stations_configured: int
    validation_stations_found: int
    unique_station_ids: int
    unique_physical_ids: int
    unique_era5_ids: int
    unique_coord_sites: int
    unique_physical_sites: int
    unique_era5_sites: int
    missing_values_by_col: dict[str, int]
    invalid_dates: int
    non_numeric_precip: int
    out_of_range_precip: int
    out_of_bounds_coords: int
    duplicate_station_date_rows: int
    duplicate_coord_date_rows: int
    multi_coord_station_count: int
    shared_coord_site_count: int
    blocking_issues: tuple[str, ...]

    @property
    def is_valid_for_modeling(self) -> bool:
        return len(self.blocking_issues) == 0


@dataclass
class PreparedEMData:
    """Container returned by `prepare_em_data` and `audit_em_data`."""

    data: pd.DataFrame
    integrity: IntegrityReport
    daily_stats: pd.DataFrame
    monthly_completeness: pd.DataFrame
    monthly_summary: dict[str, Any]
    wet_class_distribution: pd.DataFrame


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML configuration for EM-ENS-V1."""
    path = Path(config_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML configuration structure in {path}")
    if cfg.get("features", {}).get("use_elevation", False):
        raise ValueError(
            "EM-ENS-V1 prepare_data.py is configured without elevation "
            "(features.use_elevation must be false)."
        )
    return cfg


def resolve_input_path(
    config: dict[str, Any],
    input_csv: str | Path | None = None,
    dataset_name: str | None = None,
    external_root: str | Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Resolve input CSV path from explicit path or named config profile.

    Supports environment-variable expansion (e.g. `${EM_TEAM_DATA_ROOT}`) and
    an optional `external_root` override so no personal or HPC-specific
    absolute paths need to be hardcoded in configuration files.
    """
    inputs_cfg = config.get("inputs", {})
    ext_env_name = str(inputs_cfg.get("external_root_env", "EM_TEAM_DATA_ROOT"))

    if input_csv is not None:
        raw_path = os.path.expandvars(str(input_csv))
        candidate = Path(raw_path).expanduser()
    else:
        profile = dataset_name or inputs_cfg.get("default_dataset")
        datasets = inputs_cfg.get("datasets", {})
        if not profile or profile not in datasets:
            raise ValueError(
                f"Unknown dataset profile '{profile}'. "
                f"Available profiles: {sorted(datasets.keys())}"
            )
        template = str(datasets[profile])
        if external_root is not None:
            ext_str = str(external_root)
            template = template.replace(f"${{{ext_env_name}}}", ext_str)
            template = template.replace(f"${ext_env_name}", ext_str)
        expanded = os.path.expandvars(template)
        unresolved = re.findall(r"\$\{([^}]+)\}", expanded)
        if unresolved:
            raise ValueError(
                f"Unresolved environment variable(s) {unresolved} in dataset profile "
                f"'{profile}'. Export {ext_env_name}, pass --external-root, or pass "
                "--input-csv explicitly."
            )
        candidate = Path(expanded).expanduser()

    if not candidate.is_absolute():
        candidate = (project_root / candidate).resolve()
    if not candidate.exists():
        raise FileNotFoundError(f"Input station CSV not found: {candidate}")
    return candidate


def _normalize_dataframe_schema(
    raw_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, int], int, int]:
    """Validate required columns, parse dates/numerics without dropping rows."""
    col_cfg = config["columns"]
    required_map = {
        col_cfg["date"]: "Date",
        col_cfg["station"]: "Station",
        col_cfg["precipitation"]: "Precipitation",
        col_cfg["latitude"]: "Latitude",
        col_cfg["longitude"]: "Longitude",
    }
    missing_cols = [c for c in required_map if c not in raw_df.columns]
    if missing_cols:
        raise DataIntegrityError(
            f"Missing required columns in station CSV: {missing_cols}"
        )

    df = raw_df[list(required_map.keys())].rename(columns=required_map).copy()

    # Check raw nulls before type coercion
    raw_nulls = {col: int(df[col].isna().sum()) for col in df.columns}

    # Preserve station strings without silently merging whitespace variants
    df["Station"] = df["Station"].astype("string")

    parsed_dates = pd.to_datetime(df["Date"], errors="coerce")
    invalid_dates = int(parsed_dates.isna().sum() - raw_nulls["Date"])
    df["Date"] = parsed_dates

    parsed_precip = pd.to_numeric(df["Precipitation"], errors="coerce")
    non_numeric_precip = int(parsed_precip.isna().sum() - raw_nulls["Precipitation"])
    df["Precipitation"] = parsed_precip.astype(float)

    df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce").astype(float)
    df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce").astype(float)

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month

    return df, raw_nulls, max(0, invalid_dates), max(0, non_numeric_precip)


def _select_time_window(
    df: pd.DataFrame,
    config: dict[str, Any],
    year: int | None = None,
    month: int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Filter DataFrame to configured period or specific year/month window."""
    if month is not None and year is None:
        raise ValueError("`month` cannot be specified without `year`.")
    if year is not None and (start_date is not None or end_date is not None):
        raise ValueError("Specify either (year[, month]) or (start_date, end_date), not both.")

    if year is not None:
        if month is not None:
            if not 1 <= month <= 12:
                raise ValueError(f"Invalid month: {month}. Must be in 1..12.")
            last_day = calendar.monthrange(year, month)[1]
            win_start = pd.Timestamp(year=year, month=month, day=1)
            win_end = pd.Timestamp(year=year, month=month, day=last_day)
        else:
            win_start = pd.Timestamp(year=year, month=1, day=1)
            win_end = pd.Timestamp(year=year, month=12, day=31)
    else:
        period_cfg = config.get("period", {})
        win_start = pd.Timestamp(start_date or period_cfg["start_date"])
        win_end = pd.Timestamp(end_date or period_cfg["end_date"])

    if win_end < win_start:
        raise ValueError(f"End date ({win_end.date()}) precedes start date ({win_start.date()}).")

    mask = df["Date"].between(win_start, win_end, inclusive="both")
    filtered = df.loc[mask].copy()
    calendar_dates = pd.date_range(start=win_start, end=win_end, freq="D")
    return filtered, calendar_dates


def compute_daily_statistics(
    df: pd.DataFrame,
    calendar_dates: pd.DatetimeIndex,
    wet_threshold_mm: float = 0.0,
) -> pd.DataFrame:
    """Compute daily available and wet counts split by physical vs ERA5."""
    valid_p = df["Precipitation"].notna()
    df_valid = df.loc[valid_p]
    phys = df_valid.loc[~df_valid["is_era5"]]
    era5 = df_valid.loc[df_valid["is_era5"]]

    def _daily_nunique(frame: pd.DataFrame) -> pd.Series:
        if frame.empty:
            return pd.Series(0, index=calendar_dates, dtype=int)
        return (
            frame.groupby("Date")["Station"]
            .nunique()
            .reindex(calendar_dates, fill_value=0)
            .astype(int)
        )

    def _daily_rows(frame: pd.DataFrame) -> pd.Series:
        if frame.empty:
            return pd.Series(0, index=calendar_dates, dtype=int)
        return (
            frame.groupby("Date")
            .size()
            .reindex(calendar_dates, fill_value=0)
            .astype(int)
        )

    def _daily_mean(frame: pd.DataFrame) -> pd.Series:
        if frame.empty:
            return pd.Series(np.nan, index=calendar_dates, dtype=float)
        return (
            frame.groupby("Date")["Precipitation"]
            .mean()
            .reindex(calendar_dates)
            .astype(float)
        )

    wet_all = df_valid.loc[df_valid["Precipitation"] > wet_threshold_mm]
    wet_phys = phys.loc[phys["Precipitation"] > wet_threshold_mm]
    wet_era5 = era5.loc[era5["Precipitation"] > wet_threshold_mm]

    stats = pd.DataFrame(
        {
            "date": calendar_dates,
            "avail_rows_total": _daily_rows(df_valid).values,
            "avail_ids_total": _daily_nunique(df_valid).values,
            "avail_rows_physical": _daily_rows(phys).values,
            "avail_ids_physical": _daily_nunique(phys).values,
            "avail_rows_era5": _daily_rows(era5).values,
            "avail_ids_era5": _daily_nunique(era5).values,
            "wet_rows_total": _daily_rows(wet_all).values,
            "wet_ids_total": _daily_nunique(wet_all).values,
            "wet_rows_physical": _daily_rows(wet_phys).values,
            "wet_ids_physical": _daily_nunique(wet_phys).values,
            "wet_rows_era5": _daily_rows(wet_era5).values,
            "wet_ids_era5": _daily_nunique(wet_era5).values,
            "mean_precip_total_mm": _daily_mean(df_valid).values,
            "mean_precip_physical_mm": _daily_mean(phys).values,
            "mean_precip_era5_mm": _daily_mean(era5).values,
        }
    )

    stats["wet_fraction_ids_total"] = np.where(
        stats["avail_ids_total"] > 0,
        stats["wet_ids_total"] / stats["avail_ids_total"],
        np.nan,
    )
    stats["wet_fraction_ids_physical"] = np.where(
        stats["avail_ids_physical"] > 0,
        stats["wet_ids_physical"] / stats["avail_ids_physical"],
        np.nan,
    )
    return stats


def summarize_wet_classes(wet_counts: pd.Series) -> pd.DataFrame:
    """Classify daily wet-station counts into the standard Cornes/EM buckets."""
    total_days = len(wet_counts)
    rows = []
    for label, lo, hi in WET_CLASSES:
        if hi is None:
            mask = wet_counts >= lo
        else:
            mask = (wet_counts >= lo) & (wet_counts <= hi)
        n_days = int(mask.sum())
        pct = (100.0 * n_days / total_days) if total_days > 0 else 0.0
        rows.append({"wet_class": label, "days": n_days, "pct_days": pct})
    return pd.DataFrame(rows)


def compute_monthly_completeness(
    df: pd.DataFrame,
    calendar_dates: pd.DatetimeIndex,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Diagnose station-month completeness without modifying observations."""
    mc_cfg = config.get("monthly_completeness", {})
    warn_pct = float(mc_cfg.get("missing_pct_threshold", 20.0))
    severe_pct = float(mc_cfg.get("severe_missing_pct_threshold", 50.0))
    low_days = int(mc_cfg.get("low_obs_days_threshold", 10))

    ym_pairs = (
        pd.DataFrame({"Year": calendar_dates.year, "Month": calendar_dates.month})
        .drop_duplicates()
        .reset_index(drop=True)
    )
    n_months = len(ym_pairs)

    def _empty_subset() -> dict[str, Any]:
        return {
            "unique_stations": 0,
            "months_in_window": int(n_months),
            "theoretical_station_months": 0,
            "present_station_months": 0,
            "absent_station_months": 0,
            "complete_station_months": 0,
            "complete_pct_of_present": 0.0,
            "incomplete_station_months": 0,
            "incomplete_pct_of_present": 0.0,
            f"missing_ge_{int(warn_pct)}pct": 0,
            f"missing_ge_{int(severe_pct)}pct": 0,
            f"observed_le_{low_days}d": 0,
            "observed_eq_1d": 0,
            "incomplete_with_zero_total": 0,
            "over_row_count_station_months": 0,
        }

    if df.empty:
        empty_df = pd.DataFrame(
            columns=[
                "Station",
                "is_era5",
                "Year",
                "Month",
                "expected_days",
                "observed_days",
                "row_count",
                "missing_days",
                "missing_pct",
                "is_complete",
                "is_over_row_count",
                "monthly_total_mm",
            ]
        )
        return empty_df, {
            "all": _empty_subset(),
            "physical": _empty_subset(),
            "era5": _empty_subset(),
        }

    grouped = (
        df.groupby(["Station", "is_era5", "Year", "Month"], observed=True)
        .agg(
            observed_days=("Date", "nunique"),
            row_count=("Date", "size"),
            monthly_total_mm=("Precipitation", "sum"),
        )
        .reset_index()
    )
    grouped["expected_days"] = [
        calendar.monthrange(int(y), int(m))[1]
        for y, m in zip(grouped["Year"], grouped["Month"])
    ]
    grouped["missing_days"] = grouped["expected_days"] - grouped["observed_days"]
    grouped["missing_pct"] = 100.0 * grouped["missing_days"] / grouped["expected_days"]
    grouped["is_complete"] = grouped["missing_days"] == 0
    grouped["is_over_row_count"] = grouped["row_count"] > grouped["expected_days"]

    def _summarize_subset(sub: pd.DataFrame, n_unique_stations: int) -> dict[str, Any]:
        theo = int(n_unique_stations * n_months)
        present = int(len(sub))
        absent = max(0, theo - present)
        complete = int(sub["is_complete"].sum())
        incomplete_df = sub.loc[~sub["is_complete"]]
        incomplete = int(len(incomplete_df))
        over_rows = int(sub["is_over_row_count"].sum())
        ge_warn = int((incomplete_df["missing_pct"] >= warn_pct).sum())
        ge_severe = int((incomplete_df["missing_pct"] >= severe_pct).sum())
        le_low = int((incomplete_df["observed_days"] <= low_days).sum())
        one_day = int((incomplete_df["observed_days"] == 1).sum())
        zero_total_incomp = int((incomplete_df["monthly_total_mm"] == 0.0).sum())
        return {
            "unique_stations": int(n_unique_stations),
            "months_in_window": int(n_months),
            "theoretical_station_months": theo,
            "present_station_months": present,
            "absent_station_months": absent,
            "complete_station_months": complete,
            "complete_pct_of_present": (100.0 * complete / present) if present else 0.0,
            "incomplete_station_months": incomplete,
            "incomplete_pct_of_present": (100.0 * incomplete / present) if present else 0.0,
            f"missing_ge_{int(warn_pct)}pct": ge_warn,
            f"missing_ge_{int(severe_pct)}pct": ge_severe,
            f"observed_le_{low_days}d": le_low,
            "observed_eq_1d": one_day,
            "incomplete_with_zero_total": zero_total_incomp,
            "over_row_count_station_months": over_rows,
        }

    n_all = int(df["Station"].nunique())
    n_phys = int(df.loc[~df["is_era5"], "Station"].nunique())
    n_era5 = int(df.loc[df["is_era5"], "Station"].nunique())

    summary = {
        "all": _summarize_subset(grouped, n_all),
        "physical": _summarize_subset(grouped.loc[~grouped["is_era5"]], n_phys),
        "era5": _summarize_subset(grouped.loc[grouped["is_era5"]], n_era5),
    }
    return grouped, summary


def prepare_em_data(
    config: dict[str, Any] | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    input_csv: str | Path | None = None,
    dataset_name: str | None = None,
    external_root: str | Path | None = None,
    year: int | None = None,
    month: int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    audit_only: bool = False,
) -> PreparedEMData:
    """Load, filter, validate, and diagnose station observations for EM-ENS-V1.

    Parameters
    ----------
    config : dict, optional
        Preloaded configuration dictionary. Loaded from `config_path` if omitted.
    config_path : str | Path
        Path to `config.yaml`.
    input_csv : str | Path, optional
        Explicit path to a station CSV file (overrides `dataset_name`).
    dataset_name : str, optional
        Named dataset profile from `config["inputs"]["datasets"]`.
    external_root : str | Path, optional
        Optional base directory overriding `EM_TEAM_DATA_ROOT` for external profiles.
    year, month : int, optional
        Optional year (and month) slice to prepare.
    start_date, end_date : str, optional
        Optional explicit date range (`YYYY-MM-DD`).
    audit_only : bool, default False
        If False (default, modeling mode), raises `DuplicateDataError` or
        `DataIntegrityError` on any blocking issue and never resolves duplicates
        silently. If True (read-only audit mode), still performs zero silent
        modification/deduplication and flags `integrity.is_valid_for_modeling`
        as False, while returning the unmodified diagnostics for inspection.
    """
    cfg = config if config is not None else load_config(config_path)
    csv_path = resolve_input_path(
        cfg,
        input_csv=input_csv,
        dataset_name=dataset_name,
        external_root=external_root,
    )

    raw_df = pd.read_csv(csv_path)
    total_rows_loaded = int(len(raw_df))

    df, raw_nulls, invalid_dates, non_numeric_precip = _normalize_dataframe_schema(raw_df, cfg)

    # Filter time window (retaining rows with valid dates inside the window)
    df_period, calendar_dates = _select_time_window(
        df,
        cfg,
        year=year,
        month=month,
        start_date=start_date,
        end_date=end_date,
    )
    rows_after_period_filter = int(len(df_period))

    st_cfg = cfg["stations"]
    val_stations = set(st_cfg.get("validation_stations", []))
    era5_stations = set(st_cfg.get("era5_pseudo_stations", []))

    present_val_stations = val_stations.intersection(set(df_period["Station"].dropna().unique()))
    if st_cfg.get("exclude_validation_stations", True):
        val_mask = df_period["Station"].isin(val_stations)
        rows_excluded_validation = int(val_mask.sum())
        df_work = df_period.loc[~val_mask].copy()
    else:
        rows_excluded_validation = 0
        df_work = df_period.copy()

    # Classify physical observations vs ERA5 auxiliary points (keep ERA5 if present)
    df_work["is_era5"] = df_work["Station"].isin(era5_stations)
    df_work["station_type"] = np.where(df_work["is_era5"], "era5", "physical")

    if not st_cfg.get("keep_era5_if_present", True):
        df_work = df_work.loc[~df_work["is_era5"]].copy()

    # Quality & integrity checks on retained data (ZERO silent modification)
    qc = cfg["quality_checks"]
    decimals = int(qc.get("coord_round_decimals", 7))
    lat_r = df_work["Latitude"].round(decimals)
    lon_r = df_work["Longitude"].round(decimals)

    min_p = float(qc.get("min_precip_mm", 0.0))
    max_p = float(qc.get("max_precip_mm", 500.0))
    out_of_range_precip = int(
        (~df_work["Precipitation"].between(min_p, max_p, inclusive="both")).sum()
    )

    lat_lo = float(qc.get("lat_min_valid", 20.0))
    lat_hi = float(qc.get("lat_max_valid", 38.0))
    lon_lo = float(qc.get("lon_min_valid", -18.0))
    lon_hi = float(qc.get("lon_max_valid", 1.0))
    out_of_bounds_coords = int(
        (
            ~df_work["Latitude"].between(lat_lo, lat_hi, inclusive="both")
            | ~df_work["Longitude"].between(lon_lo, lon_hi, inclusive="both")
        ).sum()
    )

    dup_station_date = int(df_work.duplicated(subset=["Station", "Date"], keep=False).sum())
    dup_station_date_excess = int(df_work.duplicated(subset=["Station", "Date"], keep="first").sum())
    dup_coord_date_excess = int(
        pd.DataFrame({"lat_r": lat_r, "lon_r": lon_r, "Date": df_work["Date"]})
        .duplicated(subset=["lat_r", "lon_r", "Date"], keep="first")
        .sum()
    )

    site_table = (
        pd.DataFrame(
            {
                "Station": df_work["Station"],
                "is_era5": df_work["is_era5"],
                "lat_r": lat_r,
                "lon_r": lon_r,
            }
        )
        .drop_duplicates()
        .reset_index(drop=True)
    )

    coords_per_station = site_table.groupby("Station", observed=True).size()
    multi_coord_station_count = int((coords_per_station > 1).sum())

    stations_per_coord = site_table.groupby(["lat_r", "lon_r"], observed=True)["Station"].nunique()
    shared_coord_site_count = int((stations_per_coord > 1).sum())

    # Assemble blocking issues
    blocking: list[str] = []
    if len(df_work) == 0:
        blocking.append(
            "No observations remain after time-window filtering and "
            "validation-station exclusion."
        )
    if any(v > 0 for v in raw_nulls.values()):
        blocking.append(f"Null values detected in raw columns: {raw_nulls}")
    if invalid_dates > 0:
        blocking.append(f"Invalid date entries detected: {invalid_dates}")
    if non_numeric_precip > 0:
        blocking.append(f"Non-numeric precipitation entries detected: {non_numeric_precip}")
    if out_of_range_precip > 0:
        blocking.append(
            f"Precipitation values outside [{min_p}, {max_p}] mm/day: {out_of_range_precip}"
        )
    if out_of_bounds_coords > 0:
        blocking.append(
            f"Coordinates outside [{lat_lo}, {lat_hi}]N x [{lon_lo}, {lon_hi}]E: "
            f"{out_of_bounds_coords}"
        )
    if qc.get("fail_on_station_date_duplicates", True) and dup_station_date_excess > 0:
        blocking.append(
            f"Duplicate (Station, Date) rows detected: {dup_station_date_excess} excess rows "
            f"({dup_station_date} rows involved). Silent resolution is forbidden."
        )
    if qc.get("fail_on_coord_date_duplicates", True) and dup_coord_date_excess > 0:
        blocking.append(
            f"Duplicate (Latitude, Longitude, Date) rows detected: {dup_coord_date_excess} "
            f"excess rows. Silent resolution is forbidden."
        )
    if qc.get("fail_on_multi_coord_stations", True) and multi_coord_station_count > 0:
        blocking.append(
            f"Station IDs mapped to multiple (Latitude, Longitude) coordinates: "
            f"{multi_coord_station_count}. Silent resolution is forbidden."
        )
    if qc.get("fail_on_shared_coord_stations", True) and shared_coord_site_count > 0:
        blocking.append(
            f"Distinct station IDs sharing identical coordinates: "
            f"{shared_coord_site_count}. Silent resolution is forbidden."
        )

    integrity = IntegrityReport(
        input_path=csv_path,
        total_rows_loaded=total_rows_loaded,
        rows_after_period_filter=rows_after_period_filter,
        rows_excluded_validation=rows_excluded_validation,
        rows_retained=int(len(df_work)),
        validation_stations_configured=len(val_stations),
        validation_stations_found=len(present_val_stations),
        unique_station_ids=int(df_work["Station"].nunique()),
        unique_physical_ids=int(df_work.loc[~df_work["is_era5"], "Station"].nunique()),
        unique_era5_ids=int(df_work.loc[df_work["is_era5"], "Station"].nunique()),
        unique_coord_sites=int(len(site_table)),
        unique_physical_sites=int((~site_table["is_era5"]).sum()),
        unique_era5_sites=int(site_table["is_era5"].sum()),
        missing_values_by_col=raw_nulls,
        invalid_dates=invalid_dates,
        non_numeric_precip=non_numeric_precip,
        out_of_range_precip=out_of_range_precip,
        out_of_bounds_coords=out_of_bounds_coords,
        duplicate_station_date_rows=dup_station_date_excess,
        duplicate_coord_date_rows=dup_coord_date_excess,
        multi_coord_station_count=multi_coord_station_count,
        shared_coord_site_count=shared_coord_site_count,
        blocking_issues=tuple(blocking),
    )

    if blocking and not audit_only:
        is_dup_issue = (
            dup_station_date_excess > 0
            or dup_coord_date_excess > 0
            or multi_coord_station_count > 0
            or shared_coord_site_count > 0
        )
        err_cls = DuplicateDataError if is_dup_issue else DataIntegrityError
        raise err_cls(
            "Data preparation aborted due to blocking integrity issues:\n- "
            + "\n- ".join(blocking),
            report=integrity,
        )

    wet_threshold = float(qc.get("wet_threshold_mm", 0.0))
    daily_stats = compute_daily_statistics(
        df_work,
        calendar_dates=calendar_dates,
        wet_threshold_mm=wet_threshold,
    )
    wet_classes = summarize_wet_classes(daily_stats["wet_ids_total"])
    monthly_df, monthly_summary = compute_monthly_completeness(
        df_work,
        calendar_dates=calendar_dates,
        config=cfg,
    )

    return PreparedEMData(
        data=df_work,
        integrity=integrity,
        daily_stats=daily_stats,
        monthly_completeness=monthly_df,
        monthly_summary=monthly_summary,
        wet_class_distribution=wet_classes,
    )


def format_report(
    result: PreparedEMData,
    highlight_dates: list[str] | None = None,
) -> str:
    """Format an aggregated, confidentiality-safe diagnostic summary."""
    rep = result.integrity
    ds = result.daily_stats
    lines = [
        "=" * 74,
        "EM-ENS-V1 — DATA PREPARATION & INTEGRITY DIAGNOSTICS (NO ELEVATION)",
        "=" * 74,
        f"Input CSV               : {rep.input_path}",
        f"Status for modeling     : {'VALID' if rep.is_valid_for_modeling else 'BLOCKED (INTEGRITY FAILURE)'}",
        f"Rows loaded / period    : {rep.total_rows_loaded} / {rep.rows_after_period_filter}",
        f"Validation excluded     : {rep.validation_stations_found}/{rep.validation_stations_configured} stations ({rep.rows_excluded_validation} rows)",
        f"Rows retained           : {rep.rows_retained}",
        f"Unique Station IDs      : {rep.unique_station_ids} (physical={rep.unique_physical_ids}, ERA5={rep.unique_era5_ids})",
        f"Unique (Lat,Lon) sites  : {rep.unique_coord_sites} (physical={rep.unique_physical_sites}, ERA5={rep.unique_era5_sites})",
        "Integrity checks        :",
        f"  - Nulls (raw cols)    : {rep.missing_values_by_col}",
        f"  - Invalid dates       : {rep.invalid_dates}",
        f"  - Non-numeric precip  : {rep.non_numeric_precip}",
        f"  - Out-of-range precip : {rep.out_of_range_precip}",
        f"  - Out-of-bounds coords: {rep.out_of_bounds_coords}",
        f"  - Dup (Station,Date)  : {rep.duplicate_station_date_rows} excess rows",
        f"  - Dup (Lat,Lon,Date)  : {rep.duplicate_coord_date_rows} excess rows",
        f"  - Multi-coord IDs     : {rep.multi_coord_station_count}",
        f"  - Shared-coord sites  : {rep.shared_coord_site_count}",
    ]
    if rep.blocking_issues:
        lines.append("Blocking issues         :")
        for issue in rep.blocking_issues:
            lines.append(f"  * {issue}")

    lines.append("-" * 74)
    lines.append(
        f"Daily summary ({len(ds)} calendar days, "
        f"{ds['date'].min().date()} .. {ds['date'].max().date()}):"
    )
    for label, col in [
        ("Avail IDs (total)    ", "avail_ids_total"),
        ("Avail IDs (physical) ", "avail_ids_physical"),
        ("Avail IDs (ERA5)     ", "avail_ids_era5"),
        ("Avail rows (total)   ", "avail_rows_total"),
        ("Wet IDs (total)      ", "wet_ids_total"),
        ("Wet IDs (physical)   ", "wet_ids_physical"),
        ("Wet IDs (ERA5)       ", "wet_ids_era5"),
        ("Wet rows (total)     ", "wet_rows_total"),
    ]:
        s = ds[col]
        lines.append(
            f"  {label}: min={int(s.min())}, median={s.median():.1f}, "
            f"mean={s.mean():.2f}, max={int(s.max())}"
        )

    lines.append("Wet-station classes (based on unique wet IDs, total):")
    for _, row in result.wet_class_distribution.iterrows():
        lines.append(
            f"  {row['wet_class']:>6s}: {int(row['days']):5d} days ({row['pct_days']:6.2f}%)"
        )

    lines.append("-" * 74)
    lines.append("Monthly completeness diagnostics (without modifying observations):")
    for group_name in ("all", "physical", "era5"):
        ms = result.monthly_summary.get(group_name, {})
        if not ms:
            continue
        lines.append(
            f"  [{group_name:>8s}] stations={ms['unique_stations']}, "
            f"present={ms['present_station_months']}/{ms['theoretical_station_months']}, "
            f"complete={ms['complete_station_months']} ({ms['complete_pct_of_present']:.2f}%), "
            f"incomplete={ms['incomplete_station_months']} ({ms['incomplete_pct_of_present']:.2f}%), "
            f">=20%miss={ms.get('missing_ge_20pct', 0)}, "
            f"over_row_count={ms['over_row_count_station_months']}"
        )

    if highlight_dates:
        lines.append("-" * 74)
        lines.append("Highlighted dates (aggregated network counts only):")
        ts_set = [pd.Timestamp(d) for d in highlight_dates]
        sub = ds.loc[ds["date"].isin(ts_set)].sort_values("date")
        for _, r in sub.iterrows():
            tot_mean = (
                f"{r['mean_precip_total_mm']:.2f}"
                if pd.notna(r["mean_precip_total_mm"])
                else "N/A"
            )
            phys_mean = (
                f"{r['mean_precip_physical_mm']:.2f}"
                if pd.notna(r["mean_precip_physical_mm"])
                else "N/A"
            )
            era5_mean = (
                f"{r['mean_precip_era5_mm']:.2f}"
                if pd.notna(r["mean_precip_era5_mm"])
                else "N/A"
            )
            lines.append(
                f"  {r['date'].date()} | "
                f"avail(ids/rows): total={int(r['avail_ids_total'])}/{int(r['avail_rows_total'])} "
                f"[phys={int(r['avail_ids_physical'])}/{int(r['avail_rows_physical'])}, "
                f"era5={int(r['avail_ids_era5'])}] | "
                f"wet(ids/rows): total={int(r['wet_ids_total'])}/{int(r['wet_rows_total'])} "
                f"[phys={int(r['wet_ids_physical'])}/{int(r['wet_rows_physical'])}, "
                f"era5={int(r['wet_ids_era5'])}] | "
                f"mean_mm(tot/phys/era5)={tot_mean}/{phys_mean}/{era5_mean}"
            )

    lines.append("=" * 74)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare and validate daily station precipitation inputs for EM-ENS-V1 "
            "(without elevation, refusing silent duplicate resolution)."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to EM-ENS-V1 YAML configuration file.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Named dataset profile from config.yaml (e.g. local_cleaned, team_cleaned).",
    )
    parser.add_argument(
        "--external-root",
        type=Path,
        default=None,
        help="Optional root directory overriding EM_TEAM_DATA_ROOT for external dataset profiles.",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Explicit path to station CSV file (overrides --dataset).",
    )
    parser.add_argument("--year", type=int, default=None, help="Filter to a single year.")
    parser.add_argument(
        "--month",
        type=int,
        choices=range(1, 13),
        default=None,
        help="Filter to a single month (requires --year).",
    )
    parser.add_argument("--start-date", type=str, default=None, help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", type=str, default=None, help="End date (YYYY-MM-DD).")
    parser.add_argument(
        "--highlight-dates",
        nargs="*",
        default=None,
        help="Optional list of YYYY-MM-DD dates to print aggregated counts for.",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help=(
            "Inspect and report integrity failures without raising, still performing "
            "zero silent deduplication or modification."
        ),
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    result = prepare_em_data(
        config_path=args.config,
        input_csv=args.input_csv,
        dataset_name=args.dataset,
        external_root=args.external_root,
        year=args.year,
        month=args.month,
        start_date=args.start_date,
        end_date=args.end_date,
        audit_only=args.audit_only,
    )
    print(format_report(result, highlight_dates=args.highlight_dates))
    return 0 if result.integrity.is_valid_for_modeling else 2


if __name__ == "__main__":
    raise SystemExit(main())
