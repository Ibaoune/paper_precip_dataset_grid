"""Synthetic unit tests for EM-ENS-V1 monthly totals and calendar completeness."""

from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.training.em_ensemble.monthly_totals import (
    build_monthly_totals_from_prepared,
    compute_monthly_totals,
    expected_days_in_month,
    format_monthly_report,
)
from scripts.training.em_ensemble.prepare_data import (
    DEFAULT_CONFIG_PATH,
    DataIntegrityError,
    DuplicateDataError,
    load_config,
    prepare_em_data,
)


def _make_synthetic_config() -> dict:
    cfg = copy.deepcopy(load_config(DEFAULT_CONFIG_PATH))
    cfg["stations"]["validation_stations"] = ["SYN_VAL_1"]
    cfg["stations"]["era5_pseudo_stations"] = ["A", "B"]
    return cfg


def _build_rows(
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


def _write_csv(directory: Path, name: str, rows: list[dict]) -> Path:
    path = directory / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class TestMonthlyTotals(unittest.TestCase):
    """Automated synthetic tests covering monthly_totals.py."""

    def test_expected_days_gregorian_and_leap_years(self) -> None:
        self.assertEqual(expected_days_in_month(2012, 2), 29)
        self.assertEqual(expected_days_in_month(2000, 2), 29)
        self.assertEqual(expected_days_in_month(1900, 2), 28)
        self.assertEqual(expected_days_in_month(2014, 2), 28)
        self.assertEqual(expected_days_in_month(2014, 1), 31)
        self.assertEqual(expected_days_in_month(2014, 4), 30)

    def test_default_config_monthly_background_rule_is_100pct(self) -> None:
        cfg = load_config(DEFAULT_CONFIG_PATH)
        self.assertEqual(cfg["monthly_background"]["min_completeness_pct"], 100.0)
        self.assertTrue(cfg["monthly_background"]["include_era5"])
        self.assertFalse(cfg["features"]["use_elevation"])

    def test_leap_february_29_days_vs_28_days(self) -> None:
        cfg = _make_synthetic_config()
        feb_leap = pd.date_range("2012-02-01", "2012-02-29", freq="D")
        feb_common = pd.date_range("2014-02-01", "2014-02-28", freq="D")

        rows = []
        # Complete leap Feb (29/29) -> retained
        rows += _build_rows("SYN_LEAP_FULL", 33.5, -7.5, feb_leap, 1.0)
        # Missing Feb 29 (28/29) -> excluded under 100% completeness
        rows += _build_rows("SYN_LEAP_MISS29", 32.5, -6.5, feb_leap[:-1], 2.0)
        # Complete non-leap Feb (28/28) -> retained
        rows += _build_rows("SYN_COMMON_FULL", 33.5, -7.5, feb_common, 0.5)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(Path(tmp), "feb.csv", rows)

            res_leap = compute_monthly_totals(config=cfg, input_csv=csv_path, year=2012, month=2)
            bg_leap = res_leap.background_monthly
            inc_leap = res_leap.incomplete_diagnostics

            self.assertEqual(list(bg_leap["Station"]), ["SYN_LEAP_FULL"])
            self.assertEqual(int(bg_leap.iloc[0]["expected_days"]), 29)
            self.assertEqual(int(bg_leap.iloc[0]["observed_days"]), 29)
            self.assertTrue(bool(bg_leap.iloc[0]["is_leap_month"]))
            self.assertAlmostEqual(float(bg_leap.iloc[0]["monthly_total_mm"]), 29.0, places=6)

            self.assertEqual(list(inc_leap["Station"]), ["SYN_LEAP_MISS29"])
            self.assertEqual(int(inc_leap.iloc[0]["expected_days"]), 29)
            self.assertEqual(int(inc_leap.iloc[0]["observed_days"]), 28)
            self.assertEqual(int(inc_leap.iloc[0]["missing_days"]), 1)
            self.assertEqual(inc_leap.iloc[0]["exclusion_reason"], "incomplete_month")
            # Daily rows for the incomplete station remain fully intact
            self.assertEqual(len(res_leap.daily_data), 29 + 28)

            res_common = compute_monthly_totals(config=cfg, input_csv=csv_path, year=2014, month=2)
            bg_common = res_common.background_monthly
            self.assertEqual(list(bg_common["Station"]), ["SYN_COMMON_FULL"])
            self.assertEqual(int(bg_common.iloc[0]["expected_days"]), 28)
            self.assertFalse(bool(bg_common.iloc[0]["is_leap_month"]))
            self.assertAlmostEqual(float(bg_common.iloc[0]["monthly_total_mm"]), 14.0, places=6)

    def test_known_total_dry_month_incomplete_era5_validation_and_daily_preservation(self) -> None:
        cfg = _make_synthetic_config()
        jan = pd.date_range("2014-01-01", "2014-01-31", freq="D")

        known_series = [2.5] * 10 + [10.0] * 5 + [0.0] * 16  # exact sum = 75.0 mm, 15 wet days
        rows = []
        rows += _build_rows("SYN_KNOWN", 34.2, -6.5, jan, known_series)
        rows += _build_rows("SYN_DRY", 29.5, -9.0, jan, 0.0)
        rows += _build_rows("SYN_INCOMP", 31.8, -7.8, jan[:27], 3.0)  # 27/31 = 87.10%
        rows += _build_rows("A", 25.0, -13.0, jan, 0.2)  # ERA5 exact sum = 6.2 mm
        rows += _build_rows("SYN_VAL_1", 33.9, -6.8, jan, 5.0)  # must be excluded

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(Path(tmp), "jan_mix.csv", rows)
            prepared = prepare_em_data(config=cfg, input_csv=csv_path, year=2014, month=1)
            independent_daily_copy = prepared.data.copy(deep=True)
            res = build_monthly_totals_from_prepared(prepared=prepared, config=cfg)

        # Validation station excluded everywhere
        self.assertNotIn("SYN_VAL_1", set(res.daily_data["Station"].unique()))
        self.assertNotIn("SYN_VAL_1", set(res.all_monthly["Station"].unique()))

        # Daily chain strictly preserved against independent pre-aggregation deep copy
        expected_daily_rows = 31 + 31 + 27 + 31
        self.assertEqual(len(res.daily_data), expected_daily_rows)
        pd.testing.assert_frame_equal(
            res.daily_data,
            independent_daily_copy,
            check_exact=True,
            check_dtype=True,
            check_like=False,
        )
        pd.testing.assert_frame_equal(
            prepared.data,
            independent_daily_copy,
            check_exact=True,
            check_dtype=True,
            check_like=False,
        )
        self.assertEqual(int((res.daily_data["Station"] == "SYN_INCOMP").sum()), 27)
        self.assertTrue(res.summary["daily_chain_intact"])

        # TPS background selection: SYN_KNOWN, SYN_DRY, and ERA5 A retained; SYN_INCOMP excluded
        bg = res.background_monthly.set_index("Station")
        self.assertEqual(set(bg.index), {"SYN_KNOWN", "SYN_DRY", "A"})
        self.assertAlmostEqual(float(bg.loc["SYN_KNOWN", "monthly_total_mm"]), 75.0, places=6)
        self.assertEqual(int(bg.loc["SYN_KNOWN", "wet_days"]), 15)
        self.assertFalse(bool(bg.loc["SYN_KNOWN", "is_dry_month"]))

        self.assertAlmostEqual(float(bg.loc["SYN_DRY", "monthly_total_mm"]), 0.0, places=6)
        self.assertEqual(int(bg.loc["SYN_DRY", "wet_days"]), 0)
        self.assertTrue(bool(bg.loc["SYN_DRY", "is_dry_month"]))

        self.assertAlmostEqual(float(bg.loc["A", "monthly_total_mm"]), 6.2, places=6)
        self.assertTrue(bool(bg.loc["A", "is_era5"]))
        self.assertEqual(bg.loc["A", "station_type"], "era5")

        # Separate incomplete diagnostics
        inc = res.incomplete_diagnostics
        self.assertEqual(list(inc["Station"]), ["SYN_INCOMP"])
        self.assertEqual(int(inc.iloc[0]["observed_days"]), 27)
        self.assertEqual(int(inc.iloc[0]["missing_days"]), 4)
        self.assertAlmostEqual(float(inc.iloc[0]["monthly_total_mm"]), 81.0, places=6)

        # Report stays confidentiality-safe (no station names printed)
        report_text = format_monthly_report(res)
        self.assertNotIn("SYN_KNOWN", report_text)
        self.assertNotIn("SYN_INCOMP", report_text)
        self.assertIn("retained_for_TPS=3", report_text)

    def test_configurable_completeness_threshold(self) -> None:
        cfg = _make_synthetic_config()
        jan = pd.date_range("2014-01-01", "2014-01-31", freq="D")
        rows = []
        rows += _build_rows("SYN_87PCT", 33.0, -7.0, jan[:27], 1.0)  # 27/31 = 87.10%
        rows += _build_rows("SYN_65PCT", 32.0, -8.0, jan[:20], 1.0)  # 20/31 = 64.52%

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(Path(tmp), "thresh.csv", rows)

            # Default 100% rejects all -> DataIntegrityError in modeling mode
            with self.assertRaises(DataIntegrityError):
                compute_monthly_totals(config=cfg, input_csv=csv_path, year=2014, month=1)

            # 80% retains SYN_87PCT and excludes SYN_65PCT
            res_80 = compute_monthly_totals(
                config=cfg,
                input_csv=csv_path,
                year=2014,
                month=1,
                min_completeness_pct=80.0,
            )
            self.assertEqual(list(res_80.background_monthly["Station"]), ["SYN_87PCT"])
            self.assertEqual(list(res_80.incomplete_diagnostics["Station"]), ["SYN_65PCT"])
            self.assertEqual(len(res_80.daily_data), 27 + 20)

            # Invalid threshold rejected
            with self.assertRaises(ValueError):
                compute_monthly_totals(
                    config=cfg,
                    input_csv=csv_path,
                    year=2014,
                    month=1,
                    min_completeness_pct=0.0,
                )

    def test_daily_data_unchanged_against_independent_copy_across_thresholds(self) -> None:
        cfg = _make_synthetic_config()
        jan = pd.date_range("2014-01-01", "2014-01-31", freq="D")
        rows = []
        rows += _build_rows("SYN_FULL", 34.0, -6.0, jan, 1.5)
        rows += _build_rows("SYN_PARTIAL_1", 32.5, -7.2, jan[:25], 2.0)
        rows += _build_rows("SYN_PARTIAL_2", 30.2, -8.5, jan[:10], 0.5)
        rows += _build_rows("A", 25.0, -13.0, jan, 0.1)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(Path(tmp), "daily_preservation.csv", rows)
            baseline_daily = prepare_em_data(
                config=cfg, input_csv=csv_path, year=2014, month=1
            ).data.copy(deep=True)

            # High-level entry point under strict 100% and relaxed 80% rules
            res_100 = compute_monthly_totals(
                config=cfg, input_csv=csv_path, year=2014, month=1, min_completeness_pct=100.0
            )
            res_80 = compute_monthly_totals(
                config=cfg, input_csv=csv_path, year=2014, month=1, min_completeness_pct=80.0
            )

        self.assertEqual(len(res_100.incomplete_diagnostics), 2)
        self.assertEqual(len(res_80.incomplete_diagnostics), 1)
        pd.testing.assert_frame_equal(
            res_100.daily_data, baseline_daily, check_exact=True, check_dtype=True
        )
        pd.testing.assert_frame_equal(
            res_80.daily_data, baseline_daily, check_exact=True, check_dtype=True
        )

    def test_duplicates_rejected_via_prepare_data(self) -> None:
        cfg = _make_synthetic_config()
        jan = pd.date_range("2014-01-01", "2014-01-31", freq="D")
        rows = (
            _build_rows("SYN_DUP", 33.0, -7.0, jan, 1.0)
            + _build_rows("SYN_DUP", 34.0, -5.0, jan, 1.0)
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(Path(tmp), "dup.csv", rows)
            with self.assertRaises(DuplicateDataError):
                compute_monthly_totals(config=cfg, input_csv=csv_path, year=2014, month=1)


if __name__ == "__main__":
    unittest.main()
