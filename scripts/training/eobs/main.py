"""
Deterministic E-OBS-inspired daily precipitation interpolation workflow.

This script processes one selected month and generates daily gridded
precipitation fields over Morocco on a regular 0.1° grid.

The workflow combines three components:

1. Monthly precipitation background field
   - Monthly precipitation totals are calculated at each station.
   - A Thin Plate Spline (TPS) interpolation is used to generate a smooth
     monthly background precipitation field over the spatial grid.

2. Daily precipitation occurrence
   - Station observations are converted into a binary rain/no-rain indicator.
   - A second TPS interpolation is used to estimate the daily precipitation
     occurrence field.
   - Interpolated occurrence values greater than or equal to 0.5 are classified
     as wet, while lower values are classified as dry.

3. Daily GAM precipitation field
   - A Generalized Additive Model (GAM) is fitted using latitude, longitude,
     and the interpolated monthly background field as predictors.
   - Observed daily precipitation is used as the response variable.
   - The fitted GAM is then applied to the full spatial grid.

The final daily precipitation field is obtained as:

    final precipitation = GAM prediction × wet/dry mask

Completely dry days are assigned zero precipitation across the full grid.

For each processed day, the resulting precipitation field is saved as an
individual NetCDF file.

    Cleaned daily station precipitation CSV file.

Output:
    One NetCDF file per day containing the interpolated precipitation field.

How to run:
To process the complete 1979-2014 period, submit the SLURM job array
from the parent folder:

    sbatch scripts/training/xgboost/run_xg.sh

Each SLURM array task processes one year and generates the corresponding
yearly NetCDF file.


"""
#!/usr/bin/env python3

import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr

from pygam import LinearGAM, s
from scipy.interpolate import griddata

from grid_generation import generate_grid
from backgroundfield_interpolation import interpolate_background_field
from occurence_interpolation import interpolate_occurrence


# ==========================================================
# DATA LOADING
# ==========================================================

def load_station_data(file_path):
    """Load and clean station data."""

    print(f"Loading station data from {file_path}...")

    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    if "Year" not in df.columns:
        df["Year"] = df["Date"].dt.year

    if "Month" not in df.columns:
        df["Month"] = df["Date"].dt.month

    

    print("Station data loaded.")

    return df


# ==========================================================
# DAILY OUTPUT
# ==========================================================

def save_daily_to_netcdf(
    output_dir,
    date,
    precipitation,
    lats,
    lons,
):
    """Save one daily precipitation field."""

    daily_file = os.path.join(
        output_dir,
        f"{date.strftime('%Y-%m-%d')}.nc",
    )

    print(
        f"Saving results for {date.date()} "
        f"to {daily_file}..."
    )

    ds = xr.Dataset(
        data_vars={
            "interpolated_values": (
                ("lat", "lon"),
                precipitation.astype(np.float32),
            ),
        },
        coords={
            "lat": lats,
            "lon": lons,
            "time": [date],
        },
        attrs={
            "method":
                "TPS monthly background + "
                "TPS daily occurrence + "
                "GAM trend × wet/dry mask",
        },
    )

    ds.to_netcdf(daily_file)

    print(f"Saved: {daily_file}")


# ==========================================================
# GAM
# ==========================================================

def fit_gam(day_data):

    print(
        "Fitting Generalized Additive Model (GAM)..."
    )

    gam = LinearGAM(
        s(
            0,
            n_splines=13,
            lam=0.2,
        )
        + s(
            1,
            n_splines=13,
            lam=0.2,
        )
        + s(
            2,
            n_splines=10,
            lam=0.2,
        ),
        max_iter=200,
        tol=0.0001,
        fit_intercept=True,
    )

    gam.fit(
        day_data[
            [
                "Latitude",
                "Longitude",
                "BackgroundField",
            ]
        ],
        day_data["Precipitation"],
    )

    print("GAM fitted.")

    return gam


# ==========================================================
# MAIN WORKFLOW
# ==========================================================

def main(
    file_path,
    output_file,
    year,
    month,
):
    """
    Process one month
    """

    # ------------------------------------------------------
    # Constants
    # ------------------------------------------------------

    LAT_MIN, LAT_MAX = 21.0, 37.0
    LON_MIN, LON_MAX = -17.0, 0.0
    RESOLUTION = 0.1

    THRESHOLD = 0.0

    os.makedirs(
        output_file,
        exist_ok=True,
    )

    # ------------------------------------------------------
    # Load station data
    # ------------------------------------------------------

    df = load_station_data(
        file_path
    )

    stations_to_remove = [
        "LARRACHE DPE",
        "AFGHAL",
        "OUJDA HAMRI",
        "BOUARFA",
        "SIDI MOKHEFI",
        "TAGHZOUTE",
        "NOUASSER",
        "MARRAKECH1",
        "AGADIR-MASSIRA",
        "GUELMIM",
    ]

    df = df[
        ~df["Station"].isin(
            stations_to_remove
        )
    ].copy()

    # ------------------------------------------------------
    # Select one month
    # ------------------------------------------------------

    df_daily = df[
        (df["Year"] == year)
        & (df["Month"] == month)
    ].copy()

    if df_daily.empty:
        print(
            f"No data available for "
            f"{year}-{month:02d}."
        )
        return

    # ------------------------------------------------------
    # Generate grid once
    # ------------------------------------------------------

    grid_coords, lats, lons = (
        generate_grid(
            LAT_MIN,
            LAT_MAX,
            LON_MIN,
            LON_MAX,
            RESOLUTION,
        )
    )

    # ------------------------------------------------------
    # Monthly precipitation totals
    # ------------------------------------------------------

    monthly_totals = (
        df.groupby(
            [
                "Station",
                "Year",
                "Month",
            ]
        )["Precipitation"]
        .sum()
        .reset_index()
        .rename(
            columns={
                "Precipitation":
                    "MonthlyTotal"
            }
        )
    )

    # ------------------------------------------------------
    # Daily processing
    # ------------------------------------------------------

    unique_dates = np.sort(
        df_daily["Date"].unique()
    )

    for date in unique_dates:

        date = pd.Timestamp(
            date
        )

        print(
            "\n"
            + "=" * 70
        )
        print(
            f"Processing {date.date()}..."
        )

        day_data = df_daily[
            df_daily["Date"] == date
        ].copy()

        # --------------------------------------------------
        # Completely dry day
        # --------------------------------------------------

        if (
            day_data[
                "Precipitation"
            ].sum()
            == 0
        ):

            print(
                "All stations have 0 precipitation. "
                "Filling grid with zeros."
            )

            zero_matrix = np.zeros(
                (
                    len(lats),
                    len(lons),
                ),
                dtype=np.float32,
            )

            save_daily_to_netcdf(
                output_file,
                date,
                zero_matrix,
                lats,
                lons,
            )

            continue

        # --------------------------------------------------
        # Add monthly totals
        # --------------------------------------------------

        day_data = day_data.merge(
            monthly_totals,
            on=[
                "Station",
                "Year",
                "Month",
            ],
            how="left",
        )

        # --------------------------------------------------
        # Rain/no-rain indicator
        # --------------------------------------------------

        day_data[
            "RainIndicator"
        ] = (
            day_data[
                "Precipitation"
            ]
            > THRESHOLD
        ).astype(int)

        # ==================================================
        # 1. MONTHLY TPS BACKGROUND
        # ==================================================

        background_field = (
            interpolate_background_field(
                day_data[
                    [
                        "Latitude",
                        "Longitude",
                        "MonthlyTotal",
                    ]
                ],
                grid_coords,
            )
        )

        # Background field at stations
        day_data[
            "BackgroundField"
        ] = griddata(
            points=grid_coords,
            values=np.asarray(
                background_field
            ).flatten(),
            xi=day_data[
                [
                    "Latitude",
                    "Longitude",
                ]
            ].values,
            method="nearest",
        )

        # ==================================================
        # 2. DAILY TPS OCCURRENCE
        # ==================================================

        rain_mask = (
            interpolate_occurrence(
                day_data[
                    [
                        "Latitude",
                        "Longitude",
                        "RainIndicator",
                    ]
                ],
                grid_coords,
            )
        )

        # ==================================================
        # 3. DAILY GAM TREND
        # ==================================================

        gam = fit_gam(
            day_data
        )

        grid_with_background = (
            np.column_stack(
                (
                    grid_coords,
                    np.asarray(
                        background_field
                    ).reshape(-1, 1),
                )
            )
        )

        trend = gam.predict(
            grid_with_background
        )

        # ==================================================
        # 4. FINAL PRECIPITATION
        # ==================================================

        daily_precipitation = (
            trend
            * rain_mask
        ).reshape(
            (
                len(lats),
                len(lons),
            )
        )

        # ==================================================
        # 5. SAVE DAILY FILE
        # ==================================================

        save_daily_to_netcdf(
            output_file,
            date,
            daily_precipitation,
            lats,
            lons,
        )

    print(
        f"\nFinished processing "
        f"{year}-{month:02d}."
    )


# ==========================================================
# ARGUMENTS
# ==========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Process one month of deterministic "
            "E-OBS-inspired interpolation."
        )
    )

    parser.add_argument(
        "--file_path",
        required=True,
    )

    parser.add_argument(
        "--output_file",
        required=True,
        help=(
            "Directory where daily "
            "NetCDF files are saved."
        ),
    )

    parser.add_argument(
        "--year",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--month",
        type=int,
        choices=range(1, 13),
        required=True,
    )

    args = parser.parse_args()

    main(
        file_path=args.file_path,
        output_file=args.output_file,
        year=args.year,
        month=args.month,
    )
