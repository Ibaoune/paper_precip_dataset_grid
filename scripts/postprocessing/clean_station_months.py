"""
Clean daily station precipitation observations.

A station-month is removed when at least 20% of its daily
observations are missing.

Inputs
------
data/generated/stations/ABH_cleaned.csv

Outputs
-------
data/processed/stations/ABH_cleaned_no_bad_months.csv
outputs/tables/removed_months_summary.csv
"""

from calendar import monthrange
from pathlib import Path

import pandas as pd


# ==========================================================
# PATHS
# ==========================================================


PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "intermediate"
    / "stations"
    / "ABH_cleaned.csv"
)

OUTPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "intermediate"
    / "stations"
    / "ABH_cleaned_no_bad_months.csv"
)

SUMMARY_FILE = (
    PROJECT_DIR
    / "outputs"
    / "tables"
    / "removed_months_summary.csv"
)

# ==========================================================
# SETTINGS
# ==========================================================

START_DATE = pd.Timestamp("1979-01-01")
END_DATE = pd.Timestamp("2014-12-31")

MISSING_THRESHOLD_PERCENT = 20.0


# ==========================================================
# FUNCTIONS
# ==========================================================

def load_data(file_path):
    """Load observations."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Station file not found: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        parse_dates=["Date"],
    )
    
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month

    return df


def identify_bad_months(df):
    """Identify station-months with excessive missing data."""

    records = []

    grouped = df.groupby(
        ["Station", "Year", "Month"],
        sort=True,
    )

    for (station, year, month), group in grouped:
        expected_days = monthrange(year, month)[1]
        observed_days = group["Date"].nunique()
        missing_days = expected_days - observed_days

        missing_percentage = (
            missing_days / expected_days * 100.0
        )

        if (
            missing_percentage
            >= MISSING_THRESHOLD_PERCENT
        ):
            records.append(
                {
                    "Station": station,
                    "Year": year,
                    "Month": month,
                    "Expected_days": expected_days,
                    "Observed_days": observed_days,
                    "Missing_days": missing_days,
                    "Missing_percent": missing_percentage,
                }
            )

    columns = [
        "Station",
        "Year",
        "Month",
        "Expected_days",
        "Observed_days",
        "Missing_days",
        "Missing_percent",
    ]

    return pd.DataFrame(
        records,
        columns=columns,
    )


def remove_bad_months(df, bad_months):
    """Remove all observations belonging to bad months."""

    if bad_months.empty:
        return df.copy()

    keys_to_remove = bad_months[
        ["Station", "Year", "Month"]
    ]

    merged = df.merge(
        keys_to_remove,
        on=["Station", "Year", "Month"],
        how="left",
        indicator=True,
    )

    cleaned = merged.loc[
        merged["_merge"] == "left_only"
    ].drop(columns="_merge")

    return cleaned


# ==========================================================
# MAIN
# ==========================================================

def main():
    """Run station quality control."""

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    SUMMARY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    station_data = load_data(
        INPUT_FILE
    )

    bad_months = identify_bad_months(
        station_data
    )

    cleaned_data = remove_bad_months(
        station_data,
        bad_months,
    )

    bad_months.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    cleaned_data.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(
        f"Removed station-months: {len(bad_months)}"
    )
    print(
        f"Rows after initial quality control: "
        f"{len(station_data)}"
    )
    print(
        f"Rows remaining after monthly filtering: "
        f"{len(cleaned_data)}"
    )
    print(f"Summary saved to: {SUMMARY_FILE}")
    print(f"Cleaned data saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
