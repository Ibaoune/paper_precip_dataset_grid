# -*- coding: utf-8 -*-

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib as mpl
import cartopy.crs as ccrs

from matplotlib.gridspec import GridSpec
from shapely.geometry import Point
from shapely.ops import unary_union

# ==========================================================
# PATHS
# ==========================================================
PROJECT_DIR = Path(__file__).resolve().parents[3]
RAW_GRIDDED_DIR = PROJECT_DIR / "data" / "generated" / "interpolation_output"
REFERENCE_DIR = PROJECT_DIR / "data" / "raw" / "reference"
RAW_STATION_DIR = PROJECT_DIR / "data" / "raw" / "stations"
RAW_BOUNDARY_DIR = PROJECT_DIR / "data" / "raw" / "boundaries"
PROCESSED_STATION_DIR = PROJECT_DIR / "data" / "generated" / "stations"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "figures" / "climatology" / "seasonal_means"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

shapefile_path = RAW_BOUNDARY_DIR / "DA_12Region_Shapefiles" / "DA_REGIONS_12R.shp"
csv_file = PROJECT_DIR / "data" / "intermediate" / "stations" / "ABH_cleaned.csv"





files = {
    "a) RF": RAW_GRIDDED_DIR / "rf_final.nc",

    "b) XGBoost": RAW_GRIDDED_DIR / "xg_final.nc",

    "c) EM": RAW_GRIDDED_DIR / "eobs.nc",

    "d) Kriging": RAW_GRIDDED_DIR / "kriging.nc",

    "e) E-OBS": REFERENCE_DIR / "rr_ens_mean_0.1deg_reg_v31.0e_1979_2014_Morocco.nc",

    "f) MSWEP": REFERENCE_DIR / "mswep_1979_2020.nc",
}

required_files = [shapefile_path, csv_file, *files.values()]
missing_files = [path for path in required_files if not path.exists()]
if missing_files:
    missing_text = "\n".join(f"  - {path}" for path in missing_files)
    raise FileNotFoundError(f"Required input files are missing:\n{missing_text}")

# ==========================================================
# SETTINGS
# ==========================================================
start_date = "1979-01-01"
end_date = "2014-12-31"

extent = [-18, 0, 20, 38]

seasons = [
    "DJF",
    "MAM",
    "JJA",
    "SON"
]

# ==========================================================
# SEASON-SPECIFIC COLOR SCALES
# ==========================================================
season_color_settings = {
    "DJF": {
        "min": 0.0,
        "max": 4.0,
        "step": 0.4
    },

    "MAM": {
        "min": 0.0,
        "max": 4.0,
        "step": 0.4
    },

    "JJA": {
        "min": 0.0,
        "max": 2.0,
        "step": 0.2
    },

    "SON": {
        "min": 0.0,
        "max": 4.0,
        "step": 0.4
    }
}

TIME_CHUNK = 365

# ==========================================================
# FONT SETTINGS
# ==========================================================
FONT_SIZE = 16
TITLE_SIZE = 16
COLORBAR_SIZE = 16
SUPTITLE_SIZE = 16

mpl.rcParams.update({
    "font.size": FONT_SIZE,
    "axes.titlesize": TITLE_SIZE,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
    "figure.titlesize": SUPTITLE_SIZE
})

# ==========================================================
# LOAD MOROCCO BOUNDARY
# ==========================================================
regions_data = gpd.read_file(
    shapefile_path
)

if regions_data.crs is not None:
    if regions_data.crs.to_epsg() != 4326:
        regions_data = regions_data.to_crs(
            epsg=4326
        )

morocco_boundary = regions_data.dissolve()

morocco_polygon = unary_union(
    regions_data.geometry
)

# ==========================================================
# HELPER FUNCTIONS
# ==========================================================
def detect_coord_names(ds):
    """
    Detect longitude and latitude coordinate names.
    """

    lon_candidates = [
        "lon",
        "longitude",
        "x"
    ]

    lat_candidates = [
        "lat",
        "latitude",
        "y"
    ]

    lon_name = None
    lat_name = None

    for name in lon_candidates:
        if name in ds.coords or name in ds.variables:
            lon_name = name
            break

    for name in lat_candidates:
        if name in ds.coords or name in ds.variables:
            lat_name = name
            break

    if lon_name is None or lat_name is None:
        raise ValueError(
            "Could not detect longitude/latitude names."
        )

    return lon_name, lat_name


def detect_precip_variable(ds):
    """
    Detect precipitation variable.
    """

    preferred_variables = [
        "precipitation",
        "precip",
        "rr",
        "pr",
        "tp",
        "interpolated_values"
    ]

    for variable in preferred_variables:
        if variable in ds.data_vars:
            return variable

    for variable in ds.data_vars:
        variable_lower = variable.lower()

        if any(
            keyword in variable_lower
            for keyword in [
                "precip",
                "rain"
            ]
        ):
            return variable

    for variable in ds.data_vars:
        if (
            "time" in ds[variable].dims and
            ds[variable].ndim >= 3
        ):
            return variable

    raise ValueError(
        "Could not detect precipitation variable. "
        f"Available variables: {list(ds.data_vars)}"
    )


def standardize_dataset(ds):
    """
    Rename coordinates to lon and lat,
    normalize longitude and sort coordinates.
    """

    lon_name, lat_name = detect_coord_names(
        ds
    )

    rename_dict = {}

    if lon_name != "lon":
        rename_dict[lon_name] = "lon"

    if lat_name != "lat":
        rename_dict[lat_name] = "lat"

    if rename_dict:
        ds = ds.rename(
            rename_dict
        )

    # Convert longitude to -180 / 180
    ds = ds.assign_coords(
        lon=((ds["lon"] + 180) % 360) - 180
    )

    ds = ds.sortby("lon")
    ds = ds.sortby("lat")

    return ds


def standardize_time(ds, file_path):
    """
    Convert string/object dates to datetime64,
    sort time and remove duplicated dates.
    """

    if "time" not in ds.coords:
        raise ValueError(
            f"No time coordinate found in {file_path}"
        )

    if not np.issubdtype(
        ds["time"].dtype,
        np.datetime64
    ):
        print(
            "Converting time coordinate to datetime64..."
        )

        converted_time = pd.to_datetime(
            ds["time"].values,
            errors="coerce"
        )

        valid_time = ~pd.isna(
            converted_time
        )

        invalid_count = int(
            (~valid_time).sum()
        )

        if invalid_count > 0:
            print(
                f"Removing {invalid_count} invalid dates."
            )

            valid_indices = np.where(
                valid_time
            )[0]

            ds = ds.isel(
                time=valid_indices
            )

            converted_time = converted_time[
                valid_time
            ]

        ds = ds.assign_coords(
            time=converted_time.values
        )

    ds = ds.sortby(
        "time"
    )

    time_index = pd.DatetimeIndex(
        ds["time"].values
    )

    duplicated = time_index.duplicated(
        keep="first"
    )

    duplicate_count = int(
        duplicated.sum()
    )

    if duplicate_count > 0:
        print(
            f"Removing {duplicate_count} duplicated dates."
        )

        keep_indices = np.where(
            ~duplicated
        )[0]

        ds = ds.isel(
            time=keep_indices
        )

    return ds


def clip_dataset(ds):
    """
    Clip dataset to plotting domain.
    """

    return ds.sel(
        lon=slice(
            extent[0],
            extent[1]
        ),
        lat=slice(
            extent[2],
            extent[3]
        )
    )


def create_morocco_mask(lat, lon):
    """
    Create Morocco mask on a regular grid.
    """

    lon2d, lat2d = np.meshgrid(
        lon.values,
        lat.values
    )

    mask = np.array([
        morocco_polygon.covers(
            Point(
                lon_value,
                lat_value
            )
        )
        for lon_value, lat_value in zip(
            lon2d.ravel(),
            lat2d.ravel()
        )
    ]).reshape(
        lon2d.shape
    )

    return xr.DataArray(
        mask,
        coords={
            "lat": lat,
            "lon": lon
        },
        dims=(
            "lat",
            "lon"
        ),
        name="morocco_mask"
    )


def mask_to_morocco(da):
    """
    Mask values outside Morocco.
    """

    mask_da = create_morocco_mask(
        da["lat"],
        da["lon"]
    )

    return da.where(
        mask_da
    )


def prepare_spatial_field(da):
    """
    Ensure final dimensions are lat and lon.
    """

    da = da.squeeze(
        drop=True
    )

    extra_dims = [
        dim
        for dim in da.dims
        if dim not in [
            "lat",
            "lon"
        ]
    ]

    for dim in extra_dims:
        da = da.isel(
            {
                dim: 0
            },
            drop=True
        )

    da = da.transpose(
        "lat",
        "lon"
    )

    return da


def compute_seasonal_precip(nc_file):
    """
    Compute seasonal mean daily precipitation
    for DJF, MAM, JJA and SON.
    """

    print(f"Opening: {nc_file}")

    ds = xr.open_dataset(
        nc_file,
        chunks={
            "time": TIME_CHUNK
        }
    )

    ds = standardize_dataset(
        ds
    )

    ds = standardize_time(
        ds,
        nc_file
    )

    ds = clip_dataset(
        ds
    )

    variable = detect_precip_variable(
        ds
    )

    print(
        f"Detected variable: {variable}"
    )

    da = ds[variable]

    if "time" not in da.dims:
        ds.close()

        raise ValueError(
            f"{variable} has no time dimension."
        )

    da = da.sel(
        time=slice(
            start_date,
            end_date
        )
    )

    if da.sizes["time"] == 0:
        ds.close()

        raise ValueError(
            f"No data found between "
            f"{start_date} and {end_date}."
        )

    extra_dims = [
        dim
        for dim in da.dims
        if dim not in [
            "time",
            "lat",
            "lon"
        ]
    ]

    for dim in extra_dims:
        da = da.isel(
            {
                dim: 0
            },
            drop=True
        )

    da = da.transpose(
        "time",
        "lat",
        "lon"
    )

    seasonal_fields = {}

    for season in seasons:

        print(
            f"Computing {season}..."
        )

        season_data = da.where(
            da["time"].dt.season == season,
            drop=True
        )

        if season_data.sizes["time"] == 0:

            seasonal_mean = xr.full_like(
                da.isel(
                    time=0,
                    drop=True
                ),
                np.nan
            )

        else:

            seasonal_mean = season_data.mean(
                dim="time",
                skipna=True
            )

        seasonal_mean = prepare_spatial_field(
            seasonal_mean
        )

        seasonal_mean = seasonal_mean.compute()

        seasonal_mean = mask_to_morocco(
            seasonal_mean
        )

        seasonal_fields[season] = seasonal_mean

    ds.close()

    return seasonal_fields


def calculate_statistics(da):
    """
    Calculate spatial min, mean and max.
    """

    values = da.values

    finite_values = values[
        np.isfinite(values)
    ]

    if finite_values.size == 0:
        return (
            np.nan,
            np.nan,
            np.nan
        )

    minimum = float(
        np.nanmin(finite_values)
    )

    mean_value = float(
        np.nanmean(finite_values)
    )

    maximum = float(
        np.nanmax(finite_values)
    )

    return (
        minimum,
        mean_value,
        maximum
    )


# ==========================================================
# LOAD GRIDDED SEASONAL DATA
# ==========================================================
gridded_seasons = {}

for dataset_name, dataset_path in files.items():

    print("\n" + "=" * 80)
    print(f"Processing {dataset_name}")
    print("=" * 80)

    gridded_seasons[dataset_name] = (
        compute_seasonal_precip(
            dataset_path
        )
    )

# ==========================================================
# LOAD STATION DATA
# ==========================================================
print("\n" + "=" * 80)
print("Processing in-situ stations")
print("=" * 80)

df = pd.read_csv(
    csv_file
)

df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

df["Precipitation"] = pd.to_numeric(
    df["Precipitation"],
    errors="coerce"
)

df["Longitude"] = pd.to_numeric(
    df["Longitude"],
    errors="coerce"
)

df["Latitude"] = pd.to_numeric(
    df["Latitude"],
    errors="coerce"
)


df = df[
    (
        df["Date"] >= pd.Timestamp(
            start_date
        )
    ) &
    (
        df["Date"] <= pd.Timestamp(
            end_date
        )
    )
]

# ==========================================================
# ASSIGN SEASONS FOR PANDAS
# ==========================================================
month_to_season = {
    12: "DJF",
    1: "DJF",
    2: "DJF",

    3: "MAM",
    4: "MAM",
    5: "MAM",

    6: "JJA",
    7: "JJA",
    8: "JJA",

    9: "SON",
    10: "SON",
    11: "SON"
}

df["Season"] = (
    df["Date"]
    .dt.month
    .map(month_to_season)
)

station_seasons = {}

for season in seasons:

    season_df = df[
        df["Season"] == season
    ].copy()

    station_mean = (
        season_df.groupby(
            "Station",
            as_index=False
        )
        .agg({
            "Longitude": "first",
            "Latitude": "first",
            "Precipitation": "mean"
        })
    )

    station_points = gpd.GeoDataFrame(
        station_mean.copy(),
        geometry=gpd.points_from_xy(
            station_mean["Longitude"],
            station_mean["Latitude"]
        ),
        crs="EPSG:4326"
    )

    station_points = station_points[
        station_points.geometry.apply(
            morocco_polygon.covers
        )
    ].copy()

    station_seasons[season] = pd.DataFrame(
        station_points.drop(
            columns="geometry"
        )
    )

# ==========================================================
# CREATE ONE FIGURE FOR EACH SEASON
# ==========================================================
dataset_items = list(files.items())

# Six gridded datasets + one station panel = 7 panels
number_of_rows = 2
number_of_columns = 4
number_of_panels = number_of_rows * number_of_columns

for season in seasons:

    print("\n" + "=" * 80)
    print(f"Creating figure for {season}")
    print("=" * 80)

    # ======================================================
    # SEASON-SPECIFIC COLOR SETTINGS
    # ======================================================
    min_value = season_color_settings[season]["min"]
    max_value = season_color_settings[season]["max"]
    step_size = season_color_settings[season]["step"]

    bounds = np.arange(
        min_value,
        max_value + step_size,
        step_size
    )

    colorbar_ticks = np.arange(
        min_value,
        max_value + 0.001,
        step_size
    )



    colors = np.vstack((
     mpl.colormaps["BrBG"](np.linspace(0.00, 0.45, 128)),
     mpl.colormaps["BrBG"](np.linspace(0.55, 1.00, 128))
    ))

    cmap = mpl.colors.ListedColormap(colors)

    norm = mpl.colors.BoundaryNorm(
     boundaries=bounds,
     ncolors=cmap.N,
     extend="max"
    )
    
    
    
    
    
    
    
    
    

    # ======================================================
    # CREATE 2 x 4 FIGURE
    # ======================================================
    fig = plt.figure(
        figsize=(22, 14),
        dpi=300
    )

    gs = GridSpec(
        nrows=number_of_rows,
        ncols=number_of_columns,
        figure=fig,
        left=0.015,
        right=0.90,
        bottom=0.06,
        top=0.92,
        wspace=-0.28,
        hspace=0.02
    )



    axes = [
        fig.add_subplot(
            gs[row, column],
            projection=ccrs.PlateCarree()
        )
        for row in range(number_of_rows)
        for column in range(number_of_columns)
    ]

    image = None

    # ======================================================
    # GRIDDED DATASETS
    # ======================================================
    for index, (dataset_name, _) in enumerate(dataset_items):

        ax = axes[index]
        da = gridded_seasons[dataset_name][season]

        image = ax.imshow(
            da.values,
            extent=[
                float(da["lon"].min()),
                float(da["lon"].max()),
                float(da["lat"].min()),
                float(da["lat"].max())
            ],
            origin="lower",
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            transform=ccrs.PlateCarree(),
            zorder=1
        )

        morocco_boundary.boundary.plot(
            ax=ax,
            edgecolor="black",
            linewidth=0.9,
            zorder=3
        )

        ax.text(
            0.60,
            0.96,
            dataset_name,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=TITLE_SIZE,
            fontweight="bold"
        )

        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.set_axis_off()
        ax.set_anchor("C")

    # ======================================================
    # IN-SITU STATIONS
    # ======================================================
    station_index = len(dataset_items)
    ax = axes[station_index]
    station_data = station_seasons[season]

    scatter = ax.scatter(
        station_data["Longitude"],
        station_data["Latitude"],
        c=station_data["Precipitation"],
        cmap=cmap,
        norm=norm,
        s=70,
        edgecolor="black",
        linewidth=0.55,
        transform=ccrs.PlateCarree(),
        zorder=4
    )

    morocco_boundary.boundary.plot(
        ax=ax,
        edgecolor="black",
        linewidth=0.9,
        zorder=3
    )

    ax.text(
        0.60,
        0.96,
        "g) In-situ stations",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=TITLE_SIZE,
        fontweight="bold"
    )

    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.set_axis_off()
    ax.set_anchor("C")

    # ======================================================
    # HIDE UNUSED EIGHTH PANEL
    # ======================================================
    for index in range(len(dataset_items) + 1, number_of_panels):
        axes[index].set_visible(False)

    # ======================================================
    # COLORBAR
    # ======================================================
    colorbar_axis = fig.add_axes([
        0.905,
        0.16,
        0.015,
        0.68
    ])

    colorbar = fig.colorbar(
        image,
        cax=colorbar_axis,
        orientation="vertical",
        extend="max",
        ticks=colorbar_ticks
    )

    colorbar.set_label(
        "Mean daily precipitation (mm/day)",
        fontsize=COLORBAR_SIZE,
        fontweight="bold",
        labelpad=12
    )

    colorbar.set_ticks(colorbar_ticks)
    colorbar.set_ticklabels([f"{value:.1f}" for value in colorbar_ticks])
    colorbar.ax.tick_params(
        labelsize=COLORBAR_SIZE - 2,
        width=1.0,
        length=4
    )

    # ======================================================
    # MAIN TITLE
    # ======================================================
    fig.suptitle(
        f"{season} mean daily precipitation (1979–2014)",
        fontsize=SUPTITLE_SIZE,
        fontweight="bold",
        y=0.97
    )

    # ======================================================
    # SAVE FIGURE
    # ======================================================
    output_figure = OUTPUT_DIR / f"seasonal_mean_{season}_1979_2014.png"

    plt.savefig(
        output_figure,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0
    )

    print(f"Figure saved as: {output_figure}")
    plt.close(fig)

# ==========================================================
# FINAL MESSAGE
# ==========================================================
print("\n" + "=" * 80)
print("ALL SEASONAL FIGURES CREATED")
print("=" * 80)

for season in seasons:
    print(OUTPUT_DIR / f"seasonal_mean_{season}_1979_2014.png")
