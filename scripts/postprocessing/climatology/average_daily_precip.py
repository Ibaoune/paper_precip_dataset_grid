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
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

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

min_value = 0.0
max_value = 3.0
step_size = 0.2

# Unified font sizes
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
# LOAD MOROCCO BOUNDARY
# ==========================================================
regions_data = gpd.read_file(shapefile_path)

if regions_data.crs is not None and regions_data.crs.to_epsg() != 4326:
    regions_data = regions_data.to_crs(epsg=4326)

morocco_boundary = regions_data.dissolve()
morocco_polygon = unary_union(regions_data.geometry)

# ==========================================================
# HELPER FUNCTIONS
# ==========================================================
def detect_coord_names(ds):
    """Detect longitude and latitude coordinate names."""

    lon_candidates = ["lon", "longitude", "x"]
    lat_candidates = ["lat", "latitude", "y"]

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
        raise ValueError("Could not detect longitude/latitude names.")

    return lon_name, lat_name


def detect_precip_variable(ds):
    """Detect precipitation variable."""

    preferred_variables = [
        "precipitation",
        "precip",
        "rr",
        "pr",
        "tp",
        "interpolated_values",
    ]

    for variable in preferred_variables:
        if variable in ds.data_vars:
            return variable

    for variable in ds.data_vars:
        variable_lower = variable.lower()

        if any(
            keyword in variable_lower
            for keyword in ["precip", "rain"]
        ):
            return variable

    for variable in ds.data_vars:
        if ds[variable].ndim >= 2:
            return variable

    raise ValueError("Could not detect precipitation variable.")


def standardize_dataset(ds):
    """Standardize spatial coordinates as lon and lat."""

    lon_name, lat_name = detect_coord_names(ds)

    rename_dict = {}

    if lon_name != "lon":
        rename_dict[lon_name] = "lon"

    if lat_name != "lat":
        rename_dict[lat_name] = "lat"

    if rename_dict:
        ds = ds.rename(rename_dict)

    ds = ds.assign_coords(
        lon=((ds["lon"] + 180) % 360) - 180
    )

    ds = ds.sortby("lon")
    ds = ds.sortby("lat")

    return ds


def clip_dataset(ds):
    """Clip dataset to the selected plotting extent."""

    return ds.sel(
        lon=slice(extent[0], extent[1]),
        lat=slice(extent[2], extent[3])
    )


def mask_to_morocco(da):
    """Mask values outside Morocco."""

    lon2d, lat2d = np.meshgrid(
        da["lon"].values,
        da["lat"].values
    )

    mask = np.array([
        morocco_polygon.covers(
            Point(lon_value, lat_value)
        )
        for lon_value, lat_value
        in zip(lon2d.ravel(), lat2d.ravel())
    ]).reshape(lon2d.shape)

    mask_da = xr.DataArray(
        mask,
        coords={
            "lat": da["lat"],
            "lon": da["lon"]
        },
        dims=("lat", "lon")
    )

    return da.where(mask_da)


def compute_mean_precip(nc_file):
    """Compute mean daily precipitation for 1979–2014."""

    ds = xr.open_dataset(
        nc_file,
        chunks={"time": 365}
    )

    ds = standardize_dataset(ds)
    ds = clip_dataset(ds)

    variable = detect_precip_variable(ds)

    print(f"Detected variable: {variable}")

    da = ds[variable]

    if "time" in da.dims:
        da = da.sel(
            time=slice(start_date, end_date)
        )

        mean_da = da.mean(
            dim="time",
            skipna=True
        )
    else:
        mean_da = da

    mean_da = mean_da.squeeze(drop=True)

    extra_dims = [
        dim for dim in mean_da.dims
        if dim not in ["lat", "lon"]
    ]

    for dim in extra_dims:
        mean_da = mean_da.isel(
            {dim: 0},
            drop=True
        )

    mean_da = mean_da.transpose("lat", "lon")
    mean_da = mean_da.compute()
    mean_da = mask_to_morocco(mean_da)

    ds.close()

    return mean_da


# ==========================================================
# LOAD GRIDDED DATASETS
# ==========================================================
gridded_means = {}

for name, path in files.items():
    print("=" * 80)
    print(f"Processing {name}")
    print("=" * 80)

    gridded_means[name] = compute_mean_precip(path)

# ==========================================================
# LOAD STATION DATA
# ==========================================================
print("=" * 80)
print("Processing in-situ stations")
print("=" * 80)

df = pd.read_csv(csv_file)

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
    (df["Date"] >= pd.Timestamp(start_date)) &
    (df["Date"] <= pd.Timestamp(end_date))
]

station_means = (
    df.groupby("Station", as_index=False)
    .agg({
        "Longitude": "first",
        "Latitude": "first",
        "Precipitation": "mean"
    })
)

# Keep only stations inside Morocco
station_points = gpd.GeoDataFrame(
    station_means.copy(),
    geometry=gpd.points_from_xy(
        station_means["Longitude"],
        station_means["Latitude"]
    ),
    crs="EPSG:4326"
)

station_points = station_points[
    station_points.geometry.apply(
        morocco_polygon.covers
    )
].copy()

station_means = pd.DataFrame(
    station_points.drop(columns="geometry")
)

# ==========================================================
# COLORMAP
# ==========================================================
bounds = np.arange(
    min_value,
    max_value + step_size,
    step_size
)

cmap = mpl.colormaps["BrBG"]

norm = mpl.colors.BoundaryNorm(
    boundaries=bounds,
    ncolors=cmap.N,
    extend="max"
)

# ==========================================================
# FIGURE WITH VERY TIGHT / NEGATIVE SPACING
# ==========================================================
fig = plt.figure(
    figsize=(27, 21),
    dpi=300
)

gs = GridSpec(
    nrows=2,
    ncols=4,
    figure=fig,
    left=0.015,
    right=0.925,
    bottom=0.07,
    top=0.89,
    wspace=-0.50,
    hspace=0.02
)

axs = [
    fig.add_subplot(
        gs[row, col],
        projection=ccrs.PlateCarree()
    )
    for row in range(2)
    for col in range(4)
]

plot_items = list(gridded_means.items())

image = None

# ==========================================================
# PLOT GRIDDED DATASETS
# ==========================================================
for index, (dataset_name, da) in enumerate(plot_items):
    ax = axs[index]

    lon_min = float(da["lon"].min())
    lon_max = float(da["lon"].max())
    lat_min = float(da["lat"].min())
    lat_max = float(da["lat"].max())

    image = ax.imshow(
        da.values,
        extent=[
            lon_min,
            lon_max,
            lat_min,
            lat_max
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

    min_val = float(da.min(skipna=True))
    mean_val = float(da.mean(skipna=True))
    max_val = float(da.max(skipna=True))
    """
    ax.set_title(
        (
            f"{dataset_name}"),
        fontsize=TITLE_SIZE,
        fontweight="bold",
        pad=-5
    )"""

    # Main title
    ax.text(
       0.6,
       0.97,
       dataset_name,
       transform=ax.transAxes,
       ha="center",
       va="bottom",
       fontsize=20,
       fontweight="bold"
     )

    # Statistics
    ax.text(
       0.6,
       0.91,
       f" ",
       transform=ax.transAxes,
       ha="center",
       va="bottom",
       fontsize=12
     )

    ax.set_extent(
        extent,
        crs=ccrs.PlateCarree()
    )

    ax.set_axis_off()
    ax.set_anchor("C")

# ==========================================================
# STATION MAP
# ==========================================================
station_ax_index = len(plot_items)
ax = axs[station_ax_index]

scatter = ax.scatter(
    station_means["Longitude"],
    station_means["Latitude"],
    c=station_means["Precipitation"],
    cmap=cmap,
    norm=norm,
    s=68,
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

scatter_min = float(station_means["Precipitation"].min())
scatter_mean = float(station_means["Precipitation"].mean())
scatter_max = float(station_means["Precipitation"].max())



ax.text(
    0.6,
    0.97,          # Adjust this value
    "g) In-situ stations",
    transform=ax.transAxes,
    ha="center",
    va="bottom",
    fontsize=TITLE_SIZE,
    fontweight="bold"
)




ax.set_extent(
    extent,
    crs=ccrs.PlateCarree()
)

ax.set_axis_off()
ax.set_anchor("C")

# ==========================================================
# HIDE UNUSED AXES
# ==========================================================
number_of_used_axes = len(plot_items) + 1

for index in range(
    number_of_used_axes,
    len(axs)
):
    axs[index].set_visible(False)

# ==========================================================
# COLORBAR WITH LABELS EVERY 0.2
# ==========================================================
colorbar_axis = fig.add_axes([
    0.89,
    0.13,
    0.017,
    0.70
])

colorbar_ticks = np.arange(
    min_value,
    max_value + 0.001,
    step_size
)

colorbar = fig.colorbar(
    image,
    cax=colorbar_axis,
    orientation="vertical",
    extend="max",
    ticks=colorbar_ticks
)

colorbar.set_label(
    "Average daily precipitation (mm/day)",
    fontsize=COLORBAR_SIZE,
    fontweight="bold",
    labelpad=10
)

colorbar.set_ticks(colorbar_ticks)

colorbar.set_ticklabels([
    f"{value:.1f}"
    for value in colorbar_ticks
])

colorbar.ax.tick_params(
    labelsize=COLORBAR_SIZE,
    width=1.0,
    length=4
)

# ==========================================================
# MAIN TITLE
# ==========================================================
fig.suptitle(
    " ",
    fontsize=SUPTITLE_SIZE,
    fontweight="bold",
    y=0.955
)

# ==========================================================
# SAVE FIGURE
# ==========================================================
output_figure = (
    FIGURE_DIR
    / "average_daily_precipitation_1979_2014_all_datasets.png"
)

plt.savefig(
    output_figure,
    dpi=300,
    bbox_inches="tight",
    pad_inches=0
)

print("=" * 80)
print(f"Figure saved as: {output_figure}")
print("=" * 80)

plt.show()
