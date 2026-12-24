"""Explore, clean, and visualize daily station precipitation observations."""

from pathlib import Path
import os

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "stations"
    / "ABH_stations_plusziz_and_abhbc.csv"
)

OUTPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "intermediate"
    / "stations"
    / "ABH_cleaned.csv"
)

SUMMARY_FILE = (
    PROJECT_DIR
    / "outputs"
    / "tables"
    / "data_quality_summary.csv"
)

FIGURE_FILE = (
    PROJECT_DIR
    / "outputs"
    / "figures"
    / "Morocco_Stations_MissingDates.png"
)
RAW_BOUNDARY_DIR = PROJECT_DIR / "data" / "raw" / "boundaries"
# Morocco shapefiles
MOROCCO_ROOT = RAW_BOUNDARY_DIR / "DA_12Region_Shapefiles"


# ==========================================================
# CONSTANTS
# ==========================================================

START_DATE = pd.Timestamp("1979-01-01")
END_DATE = pd.Timestamp("2014-12-31")

MIN_PRECIP = 0.0
MAX_PRECIP = 500.0

# Stations that should not be retained
STATIONS_TO_REMOVE = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
]


# ==========================================================
# LOAD DATA
# ==========================================================

def load_data(path):
    """Load station observations and check required columns."""

    if not path.exists():
        raise FileNotFoundError(
            f"Station file not found: {path}"
        )

    df = pd.read_csv(path)

    required = {
        "Station",
        "Date",
        "Precipitation",
        "Latitude",
        "Longitude",
    }

    missing = required.difference(df.columns)

    if missing:
        raise ValueError(
            f"Required columns are missing: {sorted(missing)}"
        )

    return df


# ==========================================================
# CLEAN DATA
# ==========================================================

def clean_data(df):
    """Apply basic quality-control checks and cleaning."""

    summary = [
        {
            "Check": "Initial rows",
            "Count": len(df),
        }
    ]

    # ------------------------------------------------------
    # Initial missing values
    # ------------------------------------------------------

    for col, count in df.isna().sum().items():

        summary.append(
            {
                "Check": f"Missing values - {col}",
                "Count": int(count),
            }
        )

    # ------------------------------------------------------
    # Remove unwanted stations
    # ------------------------------------------------------

    remove_station_mask = df["Station"].isin(
        STATIONS_TO_REMOVE
    )

    summary.append(
        {
            "Check": "Rows from excluded stations A-J",
            "Count": int(remove_station_mask.sum()),
        }
    )

    df = df.loc[~remove_station_mask].copy()

    # ------------------------------------------------------
    # Dates
    # ------------------------------------------------------

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce",
    )

    invalid_dates = int(
        df["Date"].isna().sum()
    )

    summary.append(
        {
            "Check": "Invalid/missing dates",
            "Count": invalid_dates,
        }
    )

    # ------------------------------------------------------
    # Precipitation numeric conversion
    # ------------------------------------------------------

    precip_numeric = pd.to_numeric(
        df["Precipitation"],
        errors="coerce",
    )

    non_numeric = int(
        precip_numeric.isna().sum()
        - df["Precipitation"].isna().sum()
    )

    summary.append(
        {
            "Check": "Non-numeric precipitation values",
            "Count": max(0, non_numeric),
        }
    )

    df["Precipitation"] = precip_numeric

    # ------------------------------------------------------
    # Missing essential information
    # ------------------------------------------------------

    essential = [
        "Station",
        "Date",
        "Precipitation",
        "Latitude",
        "Longitude",
    ]

    missing_essential = (
        df[essential]
        .isna()
        .any(axis=1)
    )

    summary.append(
        {
            "Check": "Rows with missing essential values",
            "Count": int(missing_essential.sum()),
        }
    )

    df = df.loc[
        ~missing_essential
    ].copy()

    # ------------------------------------------------------
    # Invalid precipitation
    # ------------------------------------------------------

    invalid_precip = ~df[
        "Precipitation"
    ].between(
        MIN_PRECIP,
        MAX_PRECIP,
        inclusive="both",
    )

    summary.append(
        {
            "Check": "Precipitation outside 0-500 mm/day",
            "Count": int(invalid_precip.sum()),
        }
    )

    # Actually remove invalid precipitation values
    df = df.loc[
        ~invalid_precip
    ].copy()

    # ------------------------------------------------------
    # Study period
    # ------------------------------------------------------

    outside_period = ~df[
        "Date"
    ].between(
        START_DATE,
        END_DATE,
        inclusive="both",
    )

    summary.append(
        {
            "Check": "Rows outside study period",
            "Count": int(outside_period.sum()),
        }
    )

    df = df.loc[
        ~outside_period
    ].copy()

    # ------------------------------------------------------
    # Duplicates
    # ------------------------------------------------------

    dup = df.duplicated(
        subset=[
            "Latitude",
            "Longitude",
            "Date",
        ],
        keep="first",
    )

    summary.append(
        {
            "Check": (
                "Duplicate Latitude-Longitude-Date observations"
            ),
            "Count": int(dup.sum()),
        }
    )

    df = df.loc[
        ~dup
    ].copy()

    # ------------------------------------------------------
    # Final statistics
    # ------------------------------------------------------

    final_rows = len(df)

    summary.extend(
        [
            {
                "Check": "Final rows",
                "Count": final_rows,
            },
            {
                "Check": "Total rows removed",
                "Count": int(
                    summary[0]["Count"]
                    - final_rows
                ),
            },
            {
                "Check": "Number of stations",
                "Count": int(
                    df["Station"].nunique()
                ),
            },
        ]
    )

    return df, pd.DataFrame(summary)


# ==========================================================
# COMPUTE MISSING DATES
# ==========================================================

def compute_missing_dates(df):
    """
    Compute percentage of missing daily observations
    for each station between 1979-01-01 and 2014-12-31.
    """

    full_dates = pd.date_range(
        start=START_DATE,
        end=END_DATE,
        freq="D",
    )

    total_days = len(full_dates)

    missing_list = []

    for station, group in df.groupby(
        "Station"
    ):

        available_dates = (
            group["Date"]
            .dropna()
            .drop_duplicates()
        )

        available_dates = available_dates[
            (
                available_dates
                >= START_DATE
            )
            &
            (
                available_dates
                <= END_DATE
            )
        ]

        n_available = (
            available_dates.nunique()
        )

        n_missing = (
            total_days
            - n_available
        )

        missing_pct = (
            n_missing
            / total_days
            * 100
        )

        missing_list.append(
            {
                "Station": station,
                "available_days": n_available,
                "missing_days": n_missing,
                "missing_pct": missing_pct,
            }
        )

    missing_df = pd.DataFrame(
        missing_list
    )

    return missing_df


# ==========================================================
# CREATE STATION MAP
# ==========================================================

def plot_station_missing_dates(
    df,
    output_file,
):
    """
    Plot station locations colored according to the
    percentage of missing dates.
    """

    print(
        "\nComputing missing dates per station..."
    )

    missing = compute_missing_dates(
        df
    )

    print(
        "\nMissing dates summary:"
    )

    print(
        missing
        .sort_values(
            "missing_pct",
            ascending=False,
        )
        .to_string(index=False)
    )

    # ------------------------------------------------------
    # Create one record per station
    # ------------------------------------------------------

    stations = (
        df[
            [
                "Station",
                "Longitude",
                "Latitude",
            ]
        ]
        .drop_duplicates(
            subset="Station"
        )
        .merge(
            missing,
            on="Station",
            how="left",
        )
    )

    stations = gpd.GeoDataFrame(
        stations,
        geometry=gpd.points_from_xy(
            stations["Longitude"],
            stations["Latitude"],
        ),
        crs="EPSG:4326",
    )

    print(
        f"\nTotal stations plotted: "
        f"{len(stations)}"
    )

    # ======================================================
    # MISSING-DATA COLORS
    # ======================================================

    missing_bins = [
        0,
        2,
        5,
        10,
        20,
        50,
        100,
    ]

    missing_labels = [
        "<2%",
        "2–5%",
        "5–10%",
        "10–20%",
        "20–50%",
        ">50%",
    ]

    missing_colors = [
        "#1a9850",
        "#91cf60",
        "#d9ef8b",
        "#fee08b",
        "beige",
        "silver",
    ]

    missing_cmap = ListedColormap(
        missing_colors
    )

    missing_norm = BoundaryNorm(
        missing_bins,
        missing_cmap.N,
    )

    # ======================================================
    # FIGURE
    # ======================================================

    fig, ax = plt.subplots(
        figsize=(8, 10),
        dpi=400,
    )

    # ======================================================
    # MOROCCO OUTER BOUNDARY
    # ======================================================

    morocco_shapes = []

    if MOROCCO_ROOT.exists():

        for root, dirs, files in os.walk(
            MOROCCO_ROOT
        ):

            for filename in files:

                if filename.lower().endswith(
                    ".shp"
                ):

                    morocco_shapes.append(
                        os.path.join(
                            root,
                            filename,
                        )
                    )

    else:

        print(
            f"\nWarning: Morocco shapefile "
            f"directory not found:\n"
            f"{MOROCCO_ROOT}"
        )

    regions = []

    for shp in morocco_shapes:

        try:

            gdf = gpd.read_file(
                shp
            )

            if gdf.crs is None:

                print(
                    f"Warning: no CRS found for "
                    f"{shp}"
                )

                continue

            if gdf.crs != stations.crs:

                gdf = gdf.to_crs(
                    stations.crs
                )

            regions.append(
                gdf
            )

        except Exception as exc:

            print(
                f"Could not read "
                f"{shp}: {exc}"
            )

    # ------------------------------------------------------
    # Merge all polygons to obtain outer boundary only
    # ------------------------------------------------------

    if regions:

        all_geometries = gpd.GeoSeries(
            pd.concat(
                [
                    gdf.geometry
                    for gdf in regions
                ],
                ignore_index=True,
            ),
            crs=stations.crs,
        )

        morocco_geometry = (
            all_geometries.union_all()
        )

        morocco = gpd.GeoDataFrame(
            geometry=[
                morocco_geometry
            ],
            crs=stations.crs,
        )

        morocco.boundary.plot(
            ax=ax,
            color="black",
            linewidth=2,
            zorder=3,
        )

    # ======================================================
    # STATIONS
    # ======================================================

    ax.scatter(
        stations["Longitude"],
        stations["Latitude"],
        s=35,
        c=stations["missing_pct"],
        cmap=missing_cmap,
        norm=missing_norm,
        edgecolors="black",
        linewidths=0.4,
        marker="o",
        zorder=7,
    )

    # ======================================================
    # LEGEND
    # ======================================================

    missing_handles = [
        Patch(
            facecolor=missing_colors[i],
            edgecolor="black",
            label=missing_labels[i],
        )
        for i
        in range(
            len(missing_labels)
        )
    ]

    ax.legend(
        handles=missing_handles,
        title="Missing dates (%)",
        loc="upper left",
        frameon=True,
        fontsize=9,
        title_fontsize=10,
    )

    # ======================================================
    # AXES
    # ======================================================

    ax.set_xlabel(
        "Longitude",
        fontsize=12,
    )

    ax.set_ylabel(
        "Latitude",
        fontsize=12,
    )

    ax.grid(
        linestyle=":",
        color="lightgray",
        alpha=0.6,
    )

    ax.set_aspect(
        "equal"
    )

    plt.tight_layout()

    # ------------------------------------------------------
    # Save figure
    # ------------------------------------------------------

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.savefig(
        output_file,
        dpi=600,
        bbox_inches="tight",
    )

    print(
        f"\nStation missing-data figure: "
        f"{output_file}"
    )

    plt.show()

    plt.close(fig)


# ==========================================================
# MAIN
# ==========================================================

def main():

    # Create output directories
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    SUMMARY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------
    # Load and clean
    # ------------------------------------------------------

    df = load_data(
        INPUT_FILE
    )

    cleaned, summary = clean_data(
        df
    )

    # ------------------------------------------------------
    # Save cleaned station data
    # ------------------------------------------------------

    cleaned.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # ------------------------------------------------------
    # Save quality-control summary
    # ------------------------------------------------------

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print(
        "\nData quality summary:"
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        f"\nCleaned data: "
        f"{OUTPUT_FILE}"
    )

    print(
        f"Quality summary: "
        f"{SUMMARY_FILE}"
    )

    # ------------------------------------------------------
    # Generate missing-date station map
    # ------------------------------------------------------

    plot_station_missing_dates(
        cleaned,
        FIGURE_FILE,
    )


# ==========================================================
# RUN
# ==========================================================

if __name__ == "__main__":
    main()
