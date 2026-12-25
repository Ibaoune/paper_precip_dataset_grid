#!/usr/bin/env python3
"""Monthly precipitation totals and completeness selection for EM-ENS-V1 TPS background.

Reuses `prepare_data.py` to validate daily inputs (preserving ERA5 points,
excluding the 10 validation stations, refusing silent duplicate resolution,
and operating without elevation), then computes per-station monthly totals:

- computes monthly precipitation totals in mm for every station-month;
- checks exact Gregorian calendar day counts (including leap-year Februaries);
- retains only station-months meeting the configurable completeness rule
  (100% by default) for the TPS monthly background field;
- keeps separate diagnostics for excluded incomplete station-months;
- never removes or alters any observation in the daily chain.
"""

from __future__ import annotations

import argparse
import calendar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from scripts.training.em_ensemble.prepare_data import (
        DEFAULT_CONFIG_PATH,
        DataIntegrityError,
        PreparedEMData,
        load_config,
        prepare_em_data,
    )
except ModuleNotFoundError:
    from prepare_data import (  # type: ignore[no-redef]
        DEFAULT_CONFIG_PATH,
        DataIntegrityError,
        PreparedEMData,
        load_config,
        prepare_em_data,
    )


MONTHLY_COLUMNS: tuple[str, ...] = (
    "Station",
    "Latitude",
    "Longitude",
    "is_era5",
    "station_type",
    "Year",
    "Month",
    "expected_days",
    "is_leap_month",
    "observed_days",
    "missing_days",
    "completeness_pct",
    "missing_pct",
    "monthly_total_mm",
    "wet_days",
    "is_dry_month",
    "is_complete",
    "selected_for_tps",
    "exclusion_reason",
)


@dataclass
class MonthlyTotalsResult:
    """Monthly background inputs, incomplete diagnostics, and intact daily data."""

    prepared: PreparedEMData
    daily_data: pd.DataFrame
    all_monthly: pd.DataFrame
    background_monthly: pd.DataFrame
    incomplete_diagnostics: pd.DataFrame
    min_completeness_pct: float
    include_era5: bool
    summary: dict[str, Any]


def expected_days_in_month(year: int, month: int) -> int:
    """Return exact number of calendar days for (year, month), leap years included."""
    return calendar.monthrange(int(year), int(month))[1]


def _aggregate_precip_stats(values: pd.Series) -> dict[str, float | None]:
    """Return anonymous aggregate distribution statistics for monthly totals."""
    arr = values.dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return {
            "min": None,
            "p10": None,
            "p25": None,
            "median": None,
            "mean": None,
            "std": None,
            "p75": None,
            "p90": None,
            "max": None,
        }
    q10, q25, q50, q75, q90 = np.quantile(arr, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "min": float(np.min(arr)),
        "p10": float(q10),
        "p25": float(q25),
        "median": float(q50),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "p75": float(q75),
        "p90": float(q90),
        "max": float(np.max(arr)),
    }


def _summarize_group(
    all_sub: pd.DataFrame,
    warn_missing_pct: float,
) -> dict[str, Any]:
    """Compute aggregated retention/exclusion diagnostics for one station category."""
    total_sm = int(len(all_sub))
    sel = all_sub.loc[all_sub["selected_for_tps"]]
    exc = all_sub.loc[~all_sub["selected_for_tps"]]
    n_sel = int(len(sel))
    n_exc = int(len(exc))
    n_dry_sel = int(sel["is_dry_month"].sum()) if n_sel > 0 else 0
    n_leap_sel = int(sel["is_leap_month"].sum()) if n_sel > 0 else 0

    exc_diag: dict[str, Any] = {
        "count": n_exc,
        "pct_of_present": (100.0 * n_exc / total_sm) if total_sm > 0 else 0.0,
        "incomplete_count": int((~all_sub["is_complete"]).sum()),
        "missing_ge_threshold_count": int(
            (exc["missing_pct"] >= warn_missing_pct).sum()
        )
        if n_exc > 0
        else 0,
        "min_observed_days": int(exc["observed_days"].min()) if n_exc > 0 else None,
        "median_observed_days": float(exc["observed_days"].median()) if n_exc > 0 else None,
        "max_observed_days": int(exc["observed_days"].max()) if n_exc > 0 else None,
        "min_missing_days": int(exc["missing_days"].min()) if n_exc > 0 else None,
        "max_missing_days": int(exc["missing_days"].max()) if n_exc > 0 else None,
    }

    return {
        "present_station_months": total_sm,
        "selected_for_tps": n_sel,
        "selected_pct": (100.0 * n_sel / total_sm) if total_sm > 0 else 0.0,
        "dry_selected_months": n_dry_sel,
        "leap_selected_months": n_leap_sel,
        "selected_totals_mm": _aggregate_precip_stats(sel["monthly_total_mm"]),
        "excluded": exc_diag,
    }


def build_monthly_totals_from_prepared(
    prepared: PreparedEMData,
    config: dict[str, Any],
    min_completeness_pct: float | None = None,
    include_era5: bool | None = None,
    audit_only: bool = False,
) -> MonthlyTotalsResult:
    """Compute monthly totals for TPS background without mutating daily observations."""
    if not audit_only and not prepared.integrity.is_valid_for_modeling:
        raise DataIntegrityError(
            "Cannot compute TPS monthly totals from invalid prepared station data.",
            report=prepared.integrity,
        )

    mb_cfg = config.get("monthly_background", {})
    mc_cfg = config.get("monthly_completeness", {})
    qc_cfg = config.get("quality_checks", {})

    threshold_pct = float(
        mb_cfg.get("min_completeness_pct", 100.0)
        if min_completeness_pct is None
        else min_completeness_pct
    )
    if not (0.0 < threshold_pct <= 100.0):
        raise ValueError(
            f"min_completeness_pct must be in (0, 100], got {threshold_pct}."
        )

    keep_era5 = bool(
        mb_cfg.get("include_era5", True) if include_era5 is None else include_era5
    )
    wet_threshold = float(qc_cfg.get("wet_threshold_mm", 0.0))
    warn_missing_pct = float(mc_cfg.get("missing_pct_threshold", 20.0))

    # Preserve daily chain strictly untouched (read-only aggregation)
    daily_df = prepared.data

    if daily_df.empty:
        empty_monthly = pd.DataFrame(columns=list(MONTHLY_COLUMNS))
        summary = {
            "min_completeness_pct": threshold_pct,
            "include_era5": keep_era5,
            "daily_rows_input": 0,
            "daily_rows_preserved": 0,
            "daily_chain_intact": True,
            "all": _summarize_group(empty_monthly, warn_missing_pct),
            "physical": _summarize_group(empty_monthly, warn_missing_pct),
            "era5": _summarize_group(empty_monthly, warn_missing_pct),
        }
        return MonthlyTotalsResult(
            prepared=prepared,
            daily_data=daily_df,
            all_monthly=empty_monthly,
            background_monthly=empty_monthly.copy(),
            incomplete_diagnostics=empty_monthly.copy(),
            min_completeness_pct=threshold_pct,
            include_era5=keep_era5,
            summary=summary,
        )

    # Aggregate without mutating daily_df
    work = daily_df[
        [
            "Station",
            "Latitude",
            "Longitude",
            "is_era5",
            "station_type",
            "Year",
            "Month",
            "Date",
            "Precipitation",
        ]
    ]
    is_wet = work["Precipitation"] > wet_threshold

    grouped = (
        work.assign(_is_wet=is_wet.astype(int))
        .groupby(
            ["Station", "is_era5", "station_type", "Year", "Month"],
            observed=True,
            sort=True,
        )
        .agg(
            Latitude=("Latitude", "first"),
            Longitude=("Longitude", "first"),
            observed_days=("Date", "nunique"),
            monthly_total_mm=("Precipitation", "sum"),
            wet_days=("_is_wet", "sum"),
        )
        .reset_index()
    )

    grouped["Year"] = grouped["Year"].astype(int)
    grouped["Month"] = grouped["Month"].astype(int)
    grouped["observed_days"] = grouped["observed_days"].astype(int)
    grouped["wet_days"] = grouped["wet_days"].astype(int)
    grouped["monthly_total_mm"] = grouped["monthly_total_mm"].astype(float)

    grouped["expected_days"] = [
        expected_days_in_month(y, m)
        for y, m in zip(grouped["Year"], grouped["Month"])
    ]
    grouped["is_leap_month"] = (grouped["Month"] == 2) & (grouped["expected_days"] == 29)
    grouped["missing_days"] = grouped["expected_days"] - grouped["observed_days"]
    grouped["completeness_pct"] = (
        100.0 * grouped["observed_days"] / grouped["expected_days"]
    )
    grouped["missing_pct"] = 100.0 * grouped["missing_days"] / grouped["expected_days"]
    grouped["is_dry_month"] = np.isclose(grouped["monthly_total_mm"], 0.0, atol=1e-12)
    grouped["is_complete"] = grouped["observed_days"] == grouped["expected_days"]

    if threshold_pct >= 100.0:
        meets_completeness = grouped["is_complete"]
    else:
        meets_completeness = (grouped["completeness_pct"] + 1e-12) >= threshold_pct

    era5_allowed = (~grouped["is_era5"]) | keep_era5
    grouped["selected_for_tps"] = meets_completeness & era5_allowed

    reasons = np.where(
        ~era5_allowed,
        "era5_excluded_by_config",
        np.where(meets_completeness, "", "incomplete_month"),
    )
    grouped["exclusion_reason"] = reasons

    all_monthly = grouped.loc[:, list(MONTHLY_COLUMNS)].sort_values(
        ["Year", "Month", "Station"]
    ).reset_index(drop=True)

    background_monthly = (
        all_monthly.loc[all_monthly["selected_for_tps"]]
        .reset_index(drop=True)
        .copy()
    )
    incomplete_diagnostics = (
        all_monthly.loc[~all_monthly["selected_for_tps"]]
        .sort_values(["Year", "Month", "missing_days", "Station"], ascending=[True, True, False, True])
        .reset_index(drop=True)
        .copy()
    )

    if not audit_only and background_monthly.empty:
        raise DataIntegrityError(
            f"No station-months satisfy min_completeness_pct={threshold_pct:.2f}% "
            "for the TPS monthly background.",
            report=prepared.integrity,
        )

    summary = {
        "min_completeness_pct": threshold_pct,
        "include_era5": keep_era5,
        "daily_rows_input": int(len(prepared.data)),
        "daily_rows_preserved": int(len(daily_df)),
        "daily_chain_intact": bool(len(daily_df) == len(prepared.data)),
        "all": _summarize_group(all_monthly, warn_missing_pct),
        "physical": _summarize_group(
            all_monthly.loc[~all_monthly["is_era5"]], warn_missing_pct
        ),
        "era5": _summarize_group(
            all_monthly.loc[all_monthly["is_era5"]], warn_missing_pct
        ),
    }

    return MonthlyTotalsResult(
        prepared=prepared,
        daily_data=daily_df,
        all_monthly=all_monthly,
        background_monthly=background_monthly,
        incomplete_diagnostics=incomplete_diagnostics,
        min_completeness_pct=threshold_pct,
        include_era5=keep_era5,
        summary=summary,
    )


def compute_monthly_totals(
    config: dict[str, Any] | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    input_csv: str | Path | None = None,
    dataset_name: str | None = None,
    external_root: str | Path | None = None,
    year: int | None = None,
    month: int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    min_completeness_pct: float | None = None,
    include_era5: bool | None = None,
    audit_only: bool = False,
) -> MonthlyTotalsResult:
    """Prepare daily station inputs via `prepare_data.py` and compute monthly totals."""
    cfg = config if config is not None else load_config(config_path)
    prepared = prepare_em_data(
        config=cfg,
        input_csv=input_csv,
        dataset_name=dataset_name,
        external_root=external_root,
        year=year,
        month=month,
        start_date=start_date,
        end_date=end_date,
        audit_only=audit_only,
    )
    return build_monthly_totals_from_prepared(
        prepared=prepared,
        config=cfg,
        min_completeness_pct=min_completeness_pct,
        include_era5=include_era5,
        audit_only=audit_only,
    )


def format_monthly_report(result: MonthlyTotalsResult) -> str:
    """Format an aggregated, confidentiality-safe summary of monthly totals."""
    rep = result.prepared.integrity
    s = result.summary
    lines = [
        "=" * 74,
        "EM-ENS-V1 — MONTHLY PRECIPITATION TOTALS FOR TPS BACKGROUND (NO ELEVATION)",
        "=" * 74,
        f"Input CSV               : {rep.input_path}",
        f"Prepared status         : {'VALID' if rep.is_valid_for_modeling else 'BLOCKED (AUDIT-ONLY)'}",
        f"Validation excluded     : {rep.validation_stations_found}/{rep.validation_stations_configured} stations ({rep.rows_excluded_validation} daily rows)",
        f"Daily chain preserved   : {s['daily_rows_preserved']}/{s['daily_rows_input']} rows intact ({s['daily_chain_intact']})",
        f"Completeness rule       : >= {s['min_completeness_pct']:.2f}% of calendar days (include_era5={s['include_era5']})",
        "-" * 74,
        "Station-months retention & exclusion:",
    ]

    for grp in ("all", "physical", "era5"):
        g = s[grp]
        exc = g["excluded"]
        st = g["selected_totals_mm"]
        lines.append(
            f"  [{grp:>8s}] present={g['present_station_months']} | "
            f"retained_for_TPS={g['selected_for_tps']} ({g['selected_pct']:.2f}%) | "
            f"excluded={exc['count']} ({exc['pct_of_present']:.2f}%) | "
            f"dry_retained={g['dry_selected_months']}"
        )
        if st["mean"] is not None:
            lines.append(
                f"             totals_mm (retained): "
                f"min={st['min']:.2f}, p10={st['p10']:.2f}, p25={st['p25']:.2f}, "
                f"median={st['median']:.2f}, mean={st['mean']:.2f}, std={st['std']:.2f}, "
                f"p75={st['p75']:.2f}, p90={st['p90']:.2f}, max={st['max']:.2f}"
            )
        if exc["count"] > 0:
            lines.append(
                f"             excluded_incomplete: "
                f"obs_days=[{exc['min_observed_days']}..{exc['max_observed_days']}] "
                f"(median={exc['median_observed_days']:.1f}), "
                f"missing_days=[{exc['min_missing_days']}..{exc['max_missing_days']}], "
                f">=20%miss={exc['missing_ge_threshold_count']}"
            )

    lines.append("=" * 74)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute complete monthly precipitation totals for the EM-ENS-V1 "
            "TPS background without elevation and without removing daily rows."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--external-root", type=Path, default=None)
    parser.add_argument("--input-csv", type=Path, default=None)
    parser.add_argument("--year", type=int, default=None)
    parser.add_argument("--month", type=int, choices=range(1, 13), default=None)
    parser.add_argument("--start-date", type=str, default=None)
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument(
        "--min-completeness-pct",
        type=float,
        default=None,
        help="Override completeness threshold in (0, 100] (default: 100.0 from config.yaml).",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Report diagnostics even if input fails strict integrity checks.",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    result = compute_monthly_totals(
        config_path=args.config,
        input_csv=args.input_csv,
        dataset_name=args.dataset,
        external_root=args.external_root,
        year=args.year,
        month=args.month,
        start_date=args.start_date,
        end_date=args.end_date,
        min_completeness_pct=args.min_completeness_pct,
        audit_only=args.audit_only,
    )
    print(format_monthly_report(result))
    return 0 if result.prepared.integrity.is_valid_for_modeling else 2


if __name__ == "__main__":
    raise SystemExit(main())
