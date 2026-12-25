"""Synthetic unit tests for EM-ENS-V1 station preparation and integrity checks."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from scripts.training.em_ensemble.prepare_data import (
    DEFAULT_CONFIG_PATH,
    DataIntegrityError,
    DuplicateDataError,
    format_report,
    load_config,
    prepare_em_data,
    resolve_input_path,
)


def _make_synthetic_config() -> dict:
    """Build an in-memory synthetic V1 config without real station names or paths."""
    cfg = copy.deepcopy(load_config(DEFAULT_CONFIG_PATH))
    cfg["stations"]["validation_stations"] = ["SYN_VAL_1", "SYN_VAL_2"]
    cfg["stations"]["era5_pseudo_stations"] = ["A", "B"]
    return cfg


def _write_csv(directory: Path, name: str, rows: list[dict]) -> Path:
    path = directory / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _build_month_rows(
    station: str,
    lat: float,
    lon: float,
    dates: pd.DatetimeIndex,
    precip_values: list[float] | float,
) -> list[dict]:
    if isinstance(precip_values, (int, float)):
        values = [float(precip_values)] * len(dates)
    else:
        values = [float(v) for v in precip_values]
    return [
        {
            "Date": dt.strftime("%Y-%m-%d"),
            "Station": station,
            "Precipitation": val,
            "Longitude": lon,
            "Latitude": lat,
        }
        for dt, val in zip(dates, values)
    ]


class TestPrepareEMData(unittest.TestCase):
    """Automated synthetic tests covering prepare_data.py invariants."""

    def test_default_config_invariants(self) -> None:
        cfg = load_config(DEFAULT_CONFIG_PATH)
        self.assertEqual(cfg["inputs"]["default_dataset"], "team_cleaned")
        self.assertFalse(cfg["features"]["use_elevation"])
        self.assertTrue(cfg["stations"]["keep_era5_if_present"])
        self.assertTrue(cfg["stations"]["exclude_validation_stations"])
        self.assertEqual(len(cfg["stations"]["validation_stations"]), 10)
        self.assertEqual(len(cfg["stations"]["era5_pseudo_stations"]), 10)
        self.assertTrue(cfg["quality_checks"]["refuse_silent_duplicate_resolution"])

    def test_unresolved_external_root_raises_clear_error(self) -> None:
        cfg = load_config(DEFAULT_CONFIG_PATH)
        prev = os.environ.pop("EM_TEAM_DATA_ROOT", None)
        try:
            with self.assertRaises(ValueError) as ctx:
                resolve_input_path(cfg, dataset_name="team_cleaned")
            self.assertIn("EM_TEAM_DATA_ROOT", str(ctx.exception))
        finally:
            if prev is not None:
                os.environ["EM_TEAM_DATA_ROOT"] = prev

    def test_clean_dataset_preserves_era5_and_excludes_validation(self) -> None:
        cfg = _make_synthetic_config()
        dates = pd.date_range("2014-01-01", "2014-01-05", freq="D")
        rows = []
        rows += _build_month_rows("SYN_PHYS_1", 33.5, -7.5, dates, [0.0, 4.0, 0.0, 2.0, 0.0])
        rows += _build_month_rows("SYN_PHYS_2", 31.6, -8.0, dates, [0.0, 0.0, 1.0, 3.0, 0.0])
        rows += _build_month_rows("A", 25.0, -13.0, dates, [0.0, 0.5, 0.0, 0.0, 0.0])
        rows += _build_month_rows("SYN_VAL_1", 34.0, -6.8, dates, [10.0, 10.0, 10.0, 10.0, 10.0])

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(Path(tmp), "clean.csv", rows)
            res = prepare_em_data(
                config=cfg,
                input_csv=csv_path,
                start_date="2014-01-01",
                end_date="2014-01-05",
            )

        self.assertTrue(res.integrity.is_valid_for_modeling)
        self.assertEqual(res.integrity.validation_stations_found, 1)
        self.assertEqual(res.integrity.rows_excluded_validation, 5)
        self.assertEqual(res.integrity.rows_retained, 15)
        self.assertEqual(res.integrity.unique_station_ids, 3)
        self.assertEqual(res.integrity.unique_physical_ids, 2)
        self.assertEqual(res.integrity.unique_era5_ids, 1)
        self.assertNotIn("SYN_VAL_1", set(res.data["Station"].unique()))
        self.assertIn("A", set(res.data["Station"].unique()))
        self.assertEqual(set(res.data["station_type"].unique()), {"physical", "era5"})

        # Check daily wet counts on 2014-01-02: SYN_PHYS_1 (4.0) + ERA5 A (0.5)
        day2 = res.daily_stats.loc[res.daily_stats["date"] == pd.Timestamp("2014-01-02")].iloc[0]
        self.assertEqual(int(day2["avail_ids_total"]), 3)
        self.assertEqual(int(day2["wet_ids_total"]), 2)
        self.assertEqual(int(day2["wet_ids_physical"]), 1)
        self.assertEqual(int(day2["wet_ids_era5"]), 1)

    def test_duplicate_station_multi_coords_rejected_without_silent_fix(self) -> None:
        cfg = _make_synthetic_config()
        dates = pd.date_range("2014-01-01", "2014-01-03", freq="D")
        rows = []
        rows += _build_month_rows("SYN_DUP", 33.5, -7.5, dates, [0.0, 5.0, 1.0])
        rows += _build_month_rows("SYN_DUP", 34.0, -4.5, dates, [0.0, 5.0, 1.0])
        rows += _build_month_rows("SYN_OK", 31.0, -8.0, dates, [0.0, 0.0, 2.0])

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(Path(tmp), "dup_multi_coord.csv", rows)
            with self.assertRaises(DuplicateDataError) as ctx:
                prepare_em_data(
                    config=cfg,
                    input_csv=csv_path,
                    start_date="2014-01-01",
                    end_date="2014-01-03",
                )
            self.assertIsNotNone(ctx.exception.report)
            self.assertEqual(ctx.exception.report.duplicate_station_date_rows, 3)
            self.assertEqual(ctx.exception.report.multi_coord_station_count, 1)

            # Audit-only returns blocked diagnostics while preserving all rows untouched
            audit = prepare_em_data(
                config=cfg,
                input_csv=csv_path,
                start_date="2014-01-01",
                end_date="2014-01-03",
                audit_only=True,
            )
            self.assertFalse(audit.integrity.is_valid_for_modeling)
            self.assertEqual(len(audit.data), len(rows))
            self.assertEqual(audit.integrity.duplicate_station_date_rows, 3)
            self.assertEqual(audit.integrity.multi_coord_station_count, 1)

    def test_duplicate_coord_date_and_shared_coord_rejected(self) -> None:
        cfg = _make_synthetic_config()
        dates = pd.date_range("2014-01-01", "2014-01-02", freq="D")

        # Case 1: exact (Station, Lat, Lon, Date) duplicate
        rows_exact = (
            _build_month_rows("SYN_1", 33.0, -7.0, dates, [1.0, 0.0])
            + _build_month_rows("SYN_1", 33.0, -7.0, dates[:1], [1.0])
        )
        # Case 2: two distinct station IDs sharing the exact same coordinates
        rows_shared = (
            _build_month_rows("SYN_1", 33.0, -7.0, dates, [1.0, 0.0])
            + _build_month_rows("SYN_2", 33.0, -7.0, dates, [2.0, 0.0])
        )

        with tempfile.TemporaryDirectory() as tmp:
            p1 = _write_csv(Path(tmp), "dup_exact.csv", rows_exact)
            with self.assertRaises(DuplicateDataError) as ctx1:
                prepare_em_data(config=cfg, input_csv=p1, year=2014, month=1)
            self.assertEqual(ctx1.exception.report.duplicate_coord_date_rows, 1)

            p2 = _write_csv(Path(tmp), "shared_coord.csv", rows_shared)
            with self.assertRaises(DuplicateDataError) as ctx2:
                prepare_em_data(config=cfg, input_csv=p2, year=2014, month=1)
            self.assertEqual(ctx2.exception.report.shared_coord_site_count, 1)

    def test_empty_window_outside_data_rejected_but_auditable(self) -> None:
        cfg = _make_synthetic_config()
        dates = pd.date_range("2014-01-01", "2014-01-05", freq="D")
        rows = _build_month_rows("SYN_PHYS_1", 33.5, -7.5, dates, 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(Path(tmp), "jan_only.csv", rows)
            with self.assertRaises(DataIntegrityError) as ctx:
                prepare_em_data(config=cfg, input_csv=csv_path, year=2014, month=2)
            self.assertIsNotNone(ctx.exception.report)
            self.assertFalse(ctx.exception.report.is_valid_for_modeling)
            self.assertEqual(ctx.exception.report.rows_retained, 0)

            audit = prepare_em_data(
                config=cfg,
                input_csv=csv_path,
                year=2014,
                month=2,
                audit_only=True,
            )
            self.assertFalse(audit.integrity.is_valid_for_modeling)
            self.assertEqual(audit.integrity.rows_retained, 0)
            self.assertEqual(len(audit.daily_stats), 28)
            self.assertEqual(audit.monthly_summary["all"]["present_station_months"], 0)
            report_text = format_report(audit, highlight_dates=["2014-02-15"])
            self.assertIn("BLOCKED", report_text)
            self.assertIn("N/A", report_text)

    def test_empty_after_validation_exclusion_rejected_but_auditable(self) -> None:
        cfg = _make_synthetic_config()
        dates = pd.date_range("2014-01-01", "2014-01-05", freq="D")
        rows = _build_month_rows("SYN_VAL_1", 34.0, -6.8, dates, 2.5)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(Path(tmp), "val_only.csv", rows)
            with self.assertRaises(DataIntegrityError) as ctx:
                prepare_em_data(config=cfg, input_csv=csv_path, year=2014, month=1)
            self.assertEqual(ctx.exception.report.rows_after_period_filter, 5)
            self.assertEqual(ctx.exception.report.rows_excluded_validation, 5)
            self.assertEqual(ctx.exception.report.rows_retained, 0)

            audit = prepare_em_data(
                config=cfg,
                input_csv=csv_path,
                year=2014,
                month=1,
                audit_only=True,
            )
            self.assertFalse(audit.integrity.is_valid_for_modeling)
            self.assertEqual(audit.integrity.rows_retained, 0)
            self.assertEqual(audit.integrity.validation_stations_found, 1)


if __name__ == "__main__":
    unittest.main()
