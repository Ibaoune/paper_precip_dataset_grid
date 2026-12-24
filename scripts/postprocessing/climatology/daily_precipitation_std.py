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
FIGURE_DIR = PROJECT_DIR / "outputs" / "figures" / "climatology"
TABLE_DIR = PROJECT_DIR / "outputs" / "tables"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

shapefile_path = RAW_BOUNDARY_DIR / "DA_12Region_Shapefiles" / "DA_REGIONS_12R.shp"
csv_file = PROJECT_DIR / "data" / "intermediate" / "stations" / "ABH_cleaned.csv"

# ==========================================================
# DATASETS
# ==========================================================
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
# STUDY PERIOD AND DOMAIN
# ==========================================================
start_date = "1979-01-01"
end_date = "2014-12-31"

extent = [
    -18,   # minimum longitude
    0,     # maximum longitude
    20,    # minimum latitude
    38,    # maximum latitude
]


# ==========================================================
# STANDARD DEVIATION COLORBAR SETTINGS
# ==========================================================
# Modify these values depending on the standard-deviation
# range obtained from your datasets.
min_value = 0.0
max_value = 1.8
step_size = 0.2

"""
min_value = 0.0
max_value = 10.0
step_size = 0.5
"""
# Number of time steps loaded per Dask chunk
TIME_CHUNK = 365


# ==========================================================
# FONT SETTINGS
# ==========================================================
FONT_SIZE = 20
TITLE_SIZE = 20
SUPTITLE_SIZE = 20
COLORBAR_SIZE = 20

mpl.rcParams.update({
    "font.size": FONT_SIZE,
    "axes.titlesize": TITLE_SIZE,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
    "figure.titlesize": SUPTITLE_SIZE,
})


# ==========================================================
# READ MOROCCO SHAPEFILE
# ==========================================================
regions_data = gpd.read_file(shapefile_path)

if (
    regions_data.crs is not None
    and regions_data.crs.to_epsg() != 4326
):
    regions_data = regions_data.to_crs(epsg=4326)

# Dissolve all administrative regions into one national geometry
# so only the external Morocco boundary is plotted.
morocco_boundary = regions_data.dissolve()

# Combined polygon for masking
morocco_polygon = unary_union(
    regions_data.geometry
)



# ==========================================================
# DETECT COORDINATE NAMES
# ==========================================================
def detect_coord_names(ds):
    """
    Detect longitude and latitude coordinate names.
    """

    lon_candidates = [
        "lon",
        "longitude",
        "x",
    ]

    lat_candidates = [
        "lat",
        "latitude",
        "y",
    ]

    lon_name = next(
        (
            name
            for name in lon_candidates
            if name in ds.coords or name in ds.variables
        ),
        None,
    )

    lat_name = next(
        (
            name
            for name in lat_candidates
            if name in ds.coords or name in ds.variables
        ),
        None,
    )

    if lon_name is None or lat_name is None:
        raise ValueError(
            "Could not detect longitude/latitude names.\n"
            f"Coordinates: {list(ds.coords)}\n"
            f"Variables: {list(ds.variables)}"
        )

    return lon_name, lat_name


# ==========================================================
# DETECT PRECIPITATION VARIABLE
# ==========================================================
def detect_precip_variable(ds):
    """
    Detect the precipitation variable in a NetCDF dataset.
    """

    preferred_variables = [
        "precipitation",
        "precip",
        "rr",
        "pr",
        "tp",
        "interpolated_values",
    ]

    # First, search using preferred variable names
    for variable in preferred_variables:
        if variable in ds.data_vars:
            return variable

    # Then, search variables containing rain or precipitation
    for variable in ds.data_vars:
        variable_lower = variable.lower()

        if any(
            keyword in variable_lower
            for keyword in ["precip", "rain"]
        ):
            return variable

    # Finally, select the first three-dimensional
    # variable containing time
    for variable in ds.data_vars:
        if (
            "time" in ds[variable].dims
            and ds[variable].ndim >= 3
        ):
            return variable

    raise ValueError(
        "Could not detect precipitation variable.\n"
        f"Available variables: {list(ds.data_vars)}"
    )


# ==========================================================
# STANDARDIZE LONGITUDE AND LATITUDE
# ==========================================================
def standardize_dataset(ds):
    """
    Rename spatial coordinates to lon and lat,
    convert longitude to -180 to 180,
    and sort coordinates.
    """

    lon_name, lat_name = detect_coord_names(ds)

    rename_dict = {}

    if lon_name != "lon":
        rename_dict[lon_name] = "lon"

    if lat_name != "lat":
        rename_dict[lat_name] = "lat"

    if rename_dict:
        ds = ds.rename(rename_dict)

    # Convert longitude from 0–360 to -180–180
    ds = ds.assign_coords(
        lon=((ds["lon"] + 180) % 360) - 180
    )

    ds = ds.sortby("lon")
    ds = ds.sortby("lat")

    return ds


# ==========================================================
# STANDARDIZE TIME
# ==========================================================
def standardize_time(ds, file_path):
    """
    Convert time coordinate to datetime,
    sort dates, and remove duplicated dates.
    """

    if "time" not in ds.coords:
        raise ValueError(
            f"No time coordinate found in:\n{file_path}"
        )

    # Convert time if it is not datetime64
    if not np.issubdtype(
        ds["time"].dtype,
        np.datetime64,
    ):
        converted_time = pd.to_datetime(
            ds["time"].values,
            errors="coerce",
        )

        valid_time = ~pd.isna(converted_time)

        ds = ds.isel(
            time=np.where(valid_time)[0]
        )

        ds = ds.assign_coords(
            time=converted_time[valid_time].values
        )

    # Sort dates
    ds = ds.sortby("time")

    # Remove duplicated dates
    time_index = pd.DatetimeIndex(
        ds["time"].values
    )

    duplicated = time_index.duplicated(
        keep="first"
    )

    if duplicated.any():
        print(
            f"Removing {duplicated.sum()} duplicated dates "
            f"from {file_path}"
        )

        ds = ds.isel(
            time=np.where(~duplicated)[0]
        )

    return ds


# ==========================================================
# CLIP DATASET TO STUDY DOMAIN
# ==========================================================
def clip_dataset(ds):
    """
    Clip dataset to the selected longitude
    and latitude domain.
    """

    ds = ds.sel(
        lon=slice(
            extent[0],
            extent[1],
        ),
        lat=slice(
            extent[2],
            extent[3],
        ),
    )

    return ds


# ==========================================================
# MASK GRID TO MOROCCO
# ==========================================================
def mask_to_morocco(da):
    """
    Keep only grid cells located inside Morocco.
    """

    lon2d, lat2d = np.meshgrid(
        da["lon"].values,
        da["lat"].values,
    )

    mask = np.array([
        morocco_polygon.covers(
            Point(lon, lat)
        )
        for lon, lat in zip(
            lon2d.ravel(),
            lat2d.ravel(),
        )
    ])

    mask = mask.reshape(
        lon2d.shape
    )

    mask_da = xr.DataArray(
        mask,
        coords={
            "lat": da["lat"],
            "lon": da["lon"],
        },
        dims=(
            "lat",
            "lon",
        ),
    )

    return da.where(mask_da)


# ==========================================================
# PREPARE TWO-DIMENSIONAL FIELD
# ==========================================================
def prepare_spatial_field(da):
    """
    Remove unnecessary dimensions and return
    a lat-lon spatial field.
    """

    da = da.squeeze(
        drop=True
    )

    extra_dimensions = [
        dimension
        for dimension in da.dims
        if dimension not in ["lat", "lon"]
    ]

    for dimension in extra_dimensions:
        da = da.isel(
            {
                dimension: 0
            },
            drop=True,
        )

    da = da.transpose(
        "lat",
        "lon",
    )

    return da


# ==========================================================
# COMPUTE TEMPORAL STANDARD DEVIATION
# ==========================================================
def compute_standard_deviation(nc_file):
    """
    Compute the temporal population standard deviation
    of daily precipitation for each grid cell.
    """

    print(f"Opening: {nc_file}")

    ds = xr.open_dataset(
        nc_file,
        chunks={
            "time": TIME_CHUNK
        },
    )

    try:
        # Standardize coordinates
        ds = standardize_dataset(ds)

        # Standardize time
        ds = standardize_time(
            ds,
            nc_file,
        )

        # Clip spatial domain
        ds = clip_dataset(ds)

        # Detect precipitation variable
        variable = detect_precip_variable(ds)

        print(
            f"Detected precipitation variable: {variable}"
        )

        da = ds[variable]

        if "time" not in da.dims:
            raise ValueError(
                f"The variable '{variable}' has no time "
                f"dimension in:\n{nc_file}"
            )

        # Select study period
        da = da.sel(
            time=slice(
                start_date,
                end_date,
            )
        )

        if da.sizes.get("time", 0) == 0:
            raise ValueError(
                f"No data found between {start_date} "
                f"and {end_date} in:\n{nc_file}"
            )

        # Remove dimensions other than time, lat and lon
        extra_dimensions = [
            dimension
            for dimension in da.dims
            if dimension not in [
                "time",
                "lat",
                "lon",
            ]
        ]

        for dimension in extra_dimensions:
            print(
                f"Selecting the first index of "
                f"extra dimension: {dimension}"
            )

            da = da.isel(
                {
                    dimension: 0
                },
                drop=True,
            )

        da = da.transpose(
            "time",
            "lat",
            "lon",
        )

        # Remove infinite values
        da = da.where(
            np.isfinite(da)
        )

        # Optional precipitation quality control
        # Uncomment if required:
        #
        # da = da.where(da >= 0)
        # da = da.where(da <= 500)

        # --------------------------------------------------
        # Temporal population standard deviation
        #
        # ddof=0: population standard deviation
        # ddof=1: sample standard deviation
        # --------------------------------------------------
        
        annual_mean = da.groupby("time.year").mean(
        dim="time",
        skipna=True,)

        temporal_std = annual_mean.std(
        dim="year",
        skipna=True,
        ddof=0,)
        
        

        # Remove invalid values
        temporal_std = temporal_std.where(
            np.isfinite(temporal_std)
        )

        temporal_std = prepare_spatial_field(
            temporal_std
        )

        # Execute Dask calculation
        temporal_std = temporal_std.compute()

        # Apply Morocco mask
        temporal_std = mask_to_morocco(
            temporal_std
        )

        # Compute statistics for verification
        valid_values = temporal_std.values[
            np.isfinite(temporal_std.values)
        ]

        if valid_values.size > 0:
            minimum_std = float(
                np.nanmin(valid_values)
            )

            mean_std = float(
                np.nanmean(valid_values)
            )

            maximum_std = float(
                np.nanmax(valid_values)
            )

            print(
                f"Minimum standard deviation: "
                f"{minimum_std:.4f}"
            )

            print(
                f"Mean standard deviation: "
                f"{mean_std:.4f}"
            )

            print(
                f"Maximum standard deviation: "
                f"{maximum_std:.4f}"
            )

        temporal_std.name = "standard_deviation"

        # Keep original precipitation units when available
        original_units = da.attrs.get(
            "units",
            "mm/day",
        )

        temporal_std.attrs = {
            "long_name": (
                "Temporal standard deviation of "
                "daily precipitation"
            ),
            "definition": (
                "Population standard deviation calculated "
                "along the daily time dimension"
            ),
            "units": original_units,
            "period": (
                f"{start_date} to {end_date}"
            ),
            "ddof": 0,
        }

        return temporal_std

    finally:
        ds.close()


# ==========================================================
# PROCESS GRIDDED DATASETS
# ==========================================================
gridded_std = {}

for dataset_name, dataset_path in files.items():

    print("\n" + "=" * 80)
    print(f"Processing {dataset_name}")
    print("=" * 80)

    if not dataset_path.exists():
        print(
            f"WARNING: File not found:\n{dataset_path}"
        )
        continue

    try:
        gridded_std[dataset_name] = (
            compute_standard_deviation(
                dataset_path
            )
        )

    except Exception as error:
        print(
            f"ERROR while processing {dataset_name}:"
        )
        print(error)


if len(gridded_std) == 0:
    raise RuntimeError(
        "None of the gridded datasets were processed."
    )


# ==========================================================
# PROCESS IN-SITU STATIONS
# ==========================================================
print("\n" + "=" * 80)
print("Processing in-situ stations")
print("=" * 80)

if not csv_file.exists():
    raise FileNotFoundError(
        f"Station CSV file not found:\n{csv_file}"
    )

df = pd.read_csv(
    csv_file
)

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# ==========================================================
# CHECK REQUIRED COLUMNS
# ==========================================================
required_columns = [
    "Date",
    "Station",
    "Longitude",
    "Latitude",
    "Precipitation",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        "The following required columns are missing "
        f"from the station file:\n{missing_columns}"
    )



# ==========================================================
# SELECT STUDY PERIOD
# ==========================================================
df = df[
    (df["Date"] >= pd.Timestamp(start_date))
    & (df["Date"] <= pd.Timestamp(end_date))
].copy()



# ==========================================================
# COMPUTE STATION STANDARD DEVIATION
# ==========================================================
# ==========================================================
# COMPUTE ANNUAL MEAN FOR EACH STATION
# ==========================================================
df["Year"] = df["Date"].dt.year

station_annual_mean = (
    df.groupby(
        ["Station", "Year"],
        as_index=False,
    )
    .agg(
        Longitude=("Longitude", "first"),
        Latitude=("Latitude", "first"),
        Annual_mean_precipitation=("Precipitation", "mean"),
        Valid_days=("Precipitation", "count"),
    )
)


# ==========================================================
# COMPUTE STANDARD DEVIATION OF ANNUAL MEANS
# ==========================================================
station_std = (
    station_annual_mean.groupby(
        "Station",
        as_index=False,
    )
    .agg(
        Longitude=("Longitude", "first"),
        Latitude=("Latitude", "first"),

        Mean_annual_precipitation=(
            "Annual_mean_precipitation",
            "mean",
        ),

        Standard_deviation=(
            "Annual_mean_precipitation",
            lambda values: values.std(ddof=0),
        ),

        Number_of_years=(
            "Year",
            "nunique",
        ),

        Start_year=(
            "Year",
            "min",
        ),

        End_year=(
            "Year",
            "max",
        ),
    )
)



"""station_std = df.groupby(
    "Station",
    as_index=False,
).agg(
    Longitude=(
        "Longitude",
        "first",
    ),

    Latitude=(
        "Latitude",
        "first",
    ),

    Mean_precipitation=(
        "Precipitation",
        "mean",
    ),

    Standard_deviation=(
        "Precipitation",
        lambda values: values.std(
            ddof=0
        ),
    ),

    Valid_days=(
        "Precipitation",
        "count",
    ),

    Start_date=(
        "Date",
        "min",
    ),

    End_date=(
        "Date",
        "max",
    ),
)
"""

# ==========================================================
# REMOVE INVALID STATION RESULTS
# ==========================================================
station_std = station_std.replace(
    [
        np.inf,
        -np.inf,
    ],
    np.nan,
)

station_std = station_std.dropna(
    subset=[
        "Longitude",
        "Latitude",
        "Standard_deviation",
    ]
)


# ==========================================================
# KEEP STATIONS INSIDE MOROCCO
# ==========================================================
station_points = gpd.GeoDataFrame(
    station_std.copy(),
    geometry=gpd.points_from_xy(
        station_std["Longitude"],
        station_std["Latitude"],
    ),
    crs="EPSG:4326",
)

station_points = station_points[
    station_points.geometry.apply(
        morocco_polygon.covers
    )
].copy()

station_std = pd.DataFrame(
    station_points.drop(
        columns="geometry"
    )
)


# ==========================================================
# PRINT STATION STATISTICS
# ==========================================================
print(
    f"Number of stations retained: "
    f"{len(station_std)}"
)

if not station_std.empty:
    print(
        "Minimum station standard deviation:",
        station_std[
            "Standard_deviation"
        ].min(),
    )

    print(
        "Mean station standard deviation:",
        station_std[
            "Standard_deviation"
        ].mean(),
    )

    print(
        "Maximum station standard deviation:",
        station_std[
            "Standard_deviation"
        ].max(),
    )


# ==========================================================
# SAVE STATION STANDARD DEVIATION TABLE
# ==========================================================
station_output_csv = (
    TABLE_DIR
    / "station_daily_precipitation_std_1979_2014.csv"
)

station_std.to_csv(
    station_output_csv,
    index=False,
)

print(
    f"Station table saved as: "
    f"{station_output_csv}"
)


# ==========================================================
# PREPARE COLORMAP
# ==========================================================
bounds = np.arange(
    min_value,
    max_value + step_size,
    step_size,
)

# Reverse BrBG:
# BrBG_r gives brown to green.
#
# Use "BrBG" instead if you want green to brown.

# Original reversed BrBG colormap
base_cmap = mpl.colormaps["BrBG"]

# Remove the white/light central part
# Increase 0.58 and decrease 0.42 to remove more white
brown_part = base_cmap(np.linspace(0.00, 0.42, 128))
green_part = base_cmap(np.linspace(0.58, 1.00, 128))

new_colors = np.vstack([
    brown_part,
    green_part,
])

cmap = mpl.colors.ListedColormap(
    new_colors,
    name="BrBG_without_white",
)
norm = mpl.colors.BoundaryNorm(
    boundaries=bounds,
    ncolors=cmap.N,
    extend="max",
)


# ==========================================================
# CREATE FIGURE
# ==========================================================
fig = plt.figure(
    figsize=(
        27,
        21,
    ),
    dpi=300,
)

gs = GridSpec(
    nrows=2,
    ncols=4,
    figure=fig,
    left=0.015,
    right=0.885,
    bottom=0.07,
    top=0.89,
    wspace=-0.50,
    hspace=0.02,
)

axs = [
    fig.add_subplot(
        gs[row, column],
        projection=ccrs.PlateCarree(),
    )
    for row in range(2)
    for column in range(4)
]


# ==========================================================
# PLOT GRIDDED DATASETS
# ==========================================================
plot_items = list(
    gridded_std.items()
)

image = None

for index, (
    dataset_name,
    standard_deviation,
) in enumerate(plot_items):

    ax = axs[index]

    image = ax.imshow(
        standard_deviation.values,

        extent=[
            float(
                standard_deviation.lon.min()
            ),
            float(
                standard_deviation.lon.max()
            ),
            float(
                standard_deviation.lat.min()
            ),
            float(
                standard_deviation.lat.max()
            ),
        ],

        origin="lower",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        transform=ccrs.PlateCarree(),
        zorder=1,
    )

    # Morocco regions
    """regions_data.boundary.plot(
        ax=ax,
        edgecolor="black",
        linewidth=0.45,
        zorder=3,
    )"""

    # Morocco external boundary
    morocco_boundary.boundary.plot(
        ax=ax,
        edgecolor="black",
        linewidth=1.0,
        zorder=4,
    )

    # Standard-deviation statistics
    values = standard_deviation.values
    values = values[
        np.isfinite(values)
    ]

    if values.size > 0:
        minimum = np.nanmin(values)
        average = np.nanmean(values)
        maximum = np.nanmax(values)

    ax.text(
        0.60,
        0.97,
        dataset_name,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=TITLE_SIZE,
        fontweight="bold",
    )

    ax.set_extent(
        extent,
        crs=ccrs.PlateCarree(),
    )

    ax.set_axis_off()
    ax.set_anchor("C")


# ==========================================================
# PLOT IN-SITU STATIONS
# ==========================================================
station_ax_index = len(
    plot_items
)

ax = axs[
    station_ax_index
]

station_image = ax.scatter(
    station_std["Longitude"],
    station_std["Latitude"],

    c=station_std[
        "Standard_deviation"
    ],

    cmap=cmap,
    norm=norm,

    s=68,
    edgecolor="black",
    linewidth=0.55,

    transform=ccrs.PlateCarree(),
    zorder=5,
)


from shapely.ops import unary_union

# Merge all polygons
morocco_polygon = unary_union(regions_data.geometry)

# Plot only the exterior outline
if morocco_polygon.geom_type == "Polygon":
    x, y = morocco_polygon.exterior.xy
    ax.plot(
        x, y,
        color="black",
        linewidth=1.0,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )

elif morocco_polygon.geom_type == "MultiPolygon":
    for poly in morocco_polygon.geoms:
        x, y = poly.exterior.xy
        ax.plot(
            x, y,
            color="black",
            linewidth=1.0,
            transform=ccrs.PlateCarree(),
            zorder=4,
        )

# ==========================================================
# IN-SITU STATISTICS
# ==========================================================

ax.text(
    0.60,
    0.97,
    "g) In-situ stations",
    transform=ax.transAxes,
    ha="center",
    va="bottom",
    fontsize=TITLE_SIZE,
    fontweight="bold",
)

ax.set_extent(
    extent,
    crs=ccrs.PlateCarree(),
)

ax.set_axis_off()
ax.set_anchor("C")


# ==========================================================
# HIDE UNUSED SUBPLOTS
# ==========================================================
for index in range(
    len(plot_items) + 1,
    len(axs),
):
    axs[index].set_visible(
        False
    )


# ==========================================================
# COLORBAR
# ==========================================================
# ==========================================================
# COLORBAR
# ==========================================================
# ==========================================================
# COLORBAR
# ==========================================================
colorbar_axis = fig.add_axes([
    0.89,
    0.13,
    0.020,
    0.70,
])

# Ticks every 0.5
ticks = np.arange(
    min_value,
    max_value + step_size,
    step_size,
)

colorbar = fig.colorbar(
    image if image is not None else station_image,
    cax=colorbar_axis,
    orientation="vertical",
    extend="max",
    ticks=ticks,
    boundaries=bounds,
    spacing="uniform",
)

# Display one decimal so 0.5 and 1.5 are preserved
colorbar.ax.yaxis.set_major_locator(
    mpl.ticker.FixedLocator(ticks)
)

colorbar.ax.yaxis.set_major_formatter(
    mpl.ticker.FormatStrFormatter("%.1f")
)

colorbar.set_label(
    "Standard deviation of annual mean precipitation (mm day⁻¹)",
    fontsize=COLORBAR_SIZE,
    fontweight="bold",
    labelpad=10,
)

colorbar.ax.tick_params(
    labelsize=16,
    length=4,
    width=1,
)
# ==========================================================
# MAIN TITLE
# ==========================================================
fig.suptitle(
    ""
    "",
    fontsize=SUPTITLE_SIZE,
    fontweight="bold",
    y=0.955,
)


# ==========================================================
# SAVE FIGURE
# ==========================================================
output_figure = (
    FIGURE_DIR
    / "daily_precipitation_std_1979_2014_all_datasets.png"
)

plt.savefig(
    output_figure,
    dpi=300,
    bbox_inches="tight",
    pad_inches=0,
)

print("\n" + "=" * 80)
print(
    f"Figure saved as: {output_figure}"
)
print("=" * 80)

plt.show()
