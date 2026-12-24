# -*- coding: utf-8 -*-

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd


warnings.filterwarnings("ignore")


# ==========================================================
# PATHS
# ==========================================================

SCRIPT_PATH = Path(__file__).resolve()

PROJECT_DIR = next(
    (
        parent
        for parent in SCRIPT_PATH.parents
        if (parent / "data").exists()
        and (parent / "scripts").exists()
    ),
    None,
)

if PROJECT_DIR is None:
    raise FileNotFoundError(
        "Could not determine PROJECT_DIR from the script location. "
        "Expected a project folder containing both 'data' and 'scripts'."
    )


# ==========================================================
# INPUT DIRECTORIES
# ==========================================================

STATION_DIR = (
    PROJECT_DIR
    / "data"
    / "intermediate"
    / "stations"
)

BOUNDARY_DIR = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "boundaries"
    / "shapefiles_ClimaticRegions_Maroc"
)


# ==========================================================
# OUTPUT DIRECTORY
# ==========================================================

OUTPUT_DIR = (
    PROJECT_DIR
    /"data"
    /"raw"
    /"Foldes"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# INPUT FILES
# ==========================================================

csv_file = (
    STATION_DIR
    / "ABH_cleaned.csv"
)

north_file = (
    BOUNDARY_DIR
    / "north.shp"
)

north_east_file = (
    BOUNDARY_DIR
    / "north_east.shp"
)

east_file = (
    BOUNDARY_DIR
    / "east.shp"
)

south_file = (
    BOUNDARY_DIR
    / "south.shp"
)


# ==========================================================
# OUTPUT FILES
# ==========================================================

output_csv = (
    OUTPUT_DIR
    / "station_folds3.csv"
)

output_excel = (
    OUTPUT_DIR
    / "station_folds3.xlsx"
)


# ==========================================================
# CHECK REQUIRED INPUTS
# ==========================================================

required_files = [
    csv_file,
    north_file,
    north_east_file,
    east_file,
    south_file,
]

missing_files = [
    path
    for path in required_files
    if not path.exists()
]

if missing_files:

    missing_text = "\n".join(
        f"  - {path}"
        for path in missing_files
    )

    raise FileNotFoundError(
        "Required input files are missing:\n"
        f"{missing_text}"
    )


# ==========================================================
# RANDOM SEED
# ==========================================================

# Random but reproducible
np.random.seed(42)


# ==========================================================
# READ STATION DATA
# ==========================================================

df = pd.read_csv(
    csv_file
)


# ==========================================================
# REMOVE VALIDATION STATIONS
# ==========================================================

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


# ==========================================================
# KEEP UNIQUE STATIONS
# ==========================================================

stations = (
    df[
        [
            "Station",
            "Latitude",
            "Longitude",
        ]
    ]
    .drop_duplicates()
)


# ==========================================================
# CONVERT TO GEODATAFRAME
# ==========================================================

gdf = gpd.GeoDataFrame(
    stations,
    geometry=gpd.points_from_xy(
        stations["Longitude"],
        stations["Latitude"],
    ),
    crs="EPSG:4326",
)


# ==========================================================
# READ CLIMATIC REGIONS
# ==========================================================

north_east = gpd.read_file(
    north_east_file
).to_crs(
    epsg=4326
)

north = gpd.read_file(
    north_file
).to_crs(
    epsg=4326
)

east = gpd.read_file(
    east_file
).to_crs(
    epsg=4326
)

south = gpd.read_file(
    south_file
).to_crs(
    epsg=4326
)


# ==========================================================
# ASSIGN CLIMATIC REGION
# ==========================================================

def assign_region(row):

    pt = row.geometry

    if north.contains(pt).any():
        return "north"

    if north_east.contains(pt).any():
        return "north_east"

    if east.contains(pt).any():
        return "east"

    if south.contains(pt).any():
        return "south"

    return "unknown"


gdf["Region"] = gdf.apply(
    assign_region,
    axis=1
)


# ==========================================================
# SPECIAL STATIONS
# ==========================================================

SPECIAL_STATIONS = [
    "DAKHLA",
    "LAAYOUN",
    "TANTAN",
    "IFNI",
    "TIZNIT",
]

gdf["IsSpecial"] = (
    gdf["Station"].isin(
        SPECIAL_STATIONS
    )
)


special_df = gdf[
    gdf["IsSpecial"]
].copy()


# ==========================================================
# ASSIGN SPECIAL STATIONS TO FOLDS
# ==========================================================

# Assign special stations cyclically to 3 folds
special_df["Fold"] = (
    np.arange(
        len(special_df)
    )
    % 3
) + 1


other_df = gdf[
    ~gdf["IsSpecial"]
].copy()


# ==========================================================
# INITIALIZE FOLDS
# ==========================================================

folds = {
    1: [],
    2: [],
    3: [],
}


# ==========================================================
# ADD SPECIAL STATIONS FIRST
# ==========================================================

for _, row in special_df.iterrows():

    folds[
        row["Fold"]
    ].append(
        row["Station"]
    )


# ==========================================================
# ASSIGN OTHER STATIONS REGION-WISE
# ==========================================================

for region in other_df["Region"].unique():

    region_group = other_df[
        other_df["Region"] == region
    ]

    region_stations = (
        region_group["Station"]
        .sample(
            frac=1,
            random_state=42
        )
    )

    # Split into 3 folds
    parts = np.array_split(
        region_stations,
        3
    )

    for fold_idx, part in enumerate(
        parts,
        start=1
    ):

        folds[
            fold_idx
        ].extend(
            list(part)
        )


# ==========================================================
# BUILD FINAL FOLD DATAFRAME
# ==========================================================

fold_assignments = []

for fold_num, station_list in folds.items():

    for station in station_list:

        fold_assignments.append(
            [
                station,
                fold_num,
            ]
        )


fold_df = pd.DataFrame(
    fold_assignments,
    columns=[
        "Station",
        "Fold",
    ],
)


# ==========================================================
# MERGE FOLD INFORMATION WITH STATION INFORMATION
# ==========================================================

final_folds = gdf.merge(
    fold_df,
    on="Station"
)


# ==========================================================
# SAVE RESULTS
# ==========================================================

final_folds.to_csv(
    output_csv,
    index=False
)

final_folds.to_excel(
    output_excel,
    index=False
)


# ==========================================================
# SUMMARY
# ==========================================================

print("=" * 80)
print("STATION FOLD ASSIGNMENT COMPLETED")
print("=" * 80)

print(
    f"Input stations:\n"
    f"  {csv_file}"
)

print(
    f"\nClimatic regions:\n"
    f"  {BOUNDARY_DIR}"
)

print(
    f"\nNumber of stations: "
    f"{len(final_folds)}"
)

print(
    "\nStations per fold:"
)

print(
    final_folds[
        "Fold"
    ]
    .value_counts()
    .sort_index()
)

print(
    "\nStations per region:"
)

print(
    final_folds[
        "Region"
    ]
    .value_counts()
)

print(
    f"\nCSV saved as:\n"
    f"  {output_csv}"
)

print(
    f"\nExcel saved as:\n"
    f"  {output_excel}"
)

print("=" * 80)
