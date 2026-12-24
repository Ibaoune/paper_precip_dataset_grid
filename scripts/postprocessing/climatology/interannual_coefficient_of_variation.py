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

start_date = "1979-01-01"
end_date = "2014-12-31"
extent = [-18, 0, 20, 38]

min_value = 0.0
max_value = 100.0
step_size = 10.0
MIN_MEAN_PRECIP = 0.1
TIME_CHUNK = 365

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

regions_data = gpd.read_file(shapefile_path)
if regions_data.crs is not None and regions_data.crs.to_epsg() != 4326:
    regions_data = regions_data.to_crs(epsg=4326)

morocco_boundary = regions_data.dissolve()
morocco_polygon = unary_union(regions_data.geometry)


def detect_coord_names(ds):
    lon_candidates = ["lon", "longitude", "x"]
    lat_candidates = ["lat", "latitude", "y"]
    lon_name = next((n for n in lon_candidates if n in ds.coords or n in ds.variables), None)
    lat_name = next((n for n in lat_candidates if n in ds.coords or n in ds.variables), None)
    if lon_name is None or lat_name is None:
        raise ValueError("Could not detect longitude/latitude names.")
    return lon_name, lat_name


def detect_precip_variable(ds):
    preferred = ["precipitation", "precip", "rr", "pr", "tp", "interpolated_values"]
    for variable in preferred:
        if variable in ds.data_vars:
            return variable
    for variable in ds.data_vars:
        if any(k in variable.lower() for k in ["precip", "rain"]):
            return variable
    for variable in ds.data_vars:
        if "time" in ds[variable].dims and ds[variable].ndim >= 3:
            return variable
    raise ValueError(f"Could not detect precipitation variable: {list(ds.data_vars)}")


def standardize_dataset(ds):
    lon_name, lat_name = detect_coord_names(ds)
    rename_dict = {}
    if lon_name != "lon":
        rename_dict[lon_name] = "lon"
    if lat_name != "lat":
        rename_dict[lat_name] = "lat"
    if rename_dict:
        ds = ds.rename(rename_dict)
    ds = ds.assign_coords(lon=((ds["lon"] + 180) % 360) - 180)
    return ds.sortby("lon").sortby("lat")


def standardize_time(ds, file_path):
    if "time" not in ds.coords:
        raise ValueError(f"No time coordinate found in {file_path}")
    if not np.issubdtype(ds["time"].dtype, np.datetime64):
        converted_time = pd.to_datetime(ds["time"].values, errors="coerce")
        valid = ~pd.isna(converted_time)
        ds = ds.isel(time=np.where(valid)[0])
        ds = ds.assign_coords(time=converted_time[valid].values)
    ds = ds.sortby("time")
    idx = pd.DatetimeIndex(ds["time"].values)
    duplicated = idx.duplicated(keep="first")
    if duplicated.any():
        ds = ds.isel(time=np.where(~duplicated)[0])
    return ds


def clip_dataset(ds):
    return ds.sel(lon=slice(extent[0], extent[1]), lat=slice(extent[2], extent[3]))


def mask_to_morocco(da):
    lon2d, lat2d = np.meshgrid(da["lon"].values, da["lat"].values)
    mask = np.array([
        morocco_polygon.covers(Point(lon, lat))
        for lon, lat in zip(lon2d.ravel(), lat2d.ravel())
    ]).reshape(lon2d.shape)
    mask_da = xr.DataArray(mask, coords={"lat": da["lat"], "lon": da["lon"]}, dims=("lat", "lon"))
    return da.where(mask_da)


def prepare_spatial_field(da):
    da = da.squeeze(drop=True)
    for dim in [d for d in da.dims if d not in ["lat", "lon"]]:
        da = da.isel({dim: 0}, drop=True)
    return da.transpose("lat", "lon")


def compute_coefficient_of_variation(nc_file):
    ds = xr.open_dataset(nc_file, chunks={"time": TIME_CHUNK})
    ds = standardize_dataset(ds)
    ds = standardize_time(ds, nc_file)
    ds = clip_dataset(ds)
    variable = detect_precip_variable(ds)
    print(f"Detected variable: {variable}")
    da = ds[variable]
    if "time" not in da.dims:
        ds.close()
        raise ValueError(f"{variable} has no time dimension in {nc_file}")
    da = da.sel(time=slice(start_date, end_date))
    for dim in [d for d in da.dims if d not in ["time", "lat", "lon"]]:
        da = da.isel({dim: 0}, drop=True)
    da = da.transpose("time", "lat", "lon")
    """
    temporal_mean = da.mean("time", skipna=True)
    temporal_std = da.std("time", skipna=True, ddof=0)
    cv = temporal_std / temporal_mean * 100.0"""

    # Annual mean precipitation
    annual_mean = da.resample(time="YS").mean(dim="time",skipna=True)

    # Mean of annual means
    temporal_mean = annual_mean.mean(
        dim="time",
        skipna=True,
    )

    # Standard deviation of annual means
    temporal_std = annual_mean.std(
        dim="time",
        skipna=True,
        ddof=0,
     )

    # Coefficient of variation
    cv = temporal_std / temporal_mean * 100.0



    cv = cv.where(temporal_mean >= MIN_MEAN_PRECIP)
    cv = cv.where(np.isfinite(cv))
    cv = prepare_spatial_field(cv).compute()
    cv = mask_to_morocco(cv)
    print(cv.max())
    cv.name = "coefficient_of_variation"
    cv.attrs = {
        "long_name": "",
        "definition": "100 * temporal standard deviation / temporal mean",
        "units": "%",
        "period": f"{start_date} to {end_date}",
        "minimum_mean_precipitation_threshold_mm_day": MIN_MEAN_PRECIP,
    }
    ds.close()
    return cv


gridded_cv = {}
for name, path in files.items():
    print("=" * 80)
    print(f"Processing {name}")
    print("=" * 80)
    gridded_cv[name] = compute_coefficient_of_variation(path)

print("=" * 80)
print("Processing in-situ stations")
print("=" * 80)

df = pd.read_csv(csv_file)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
for col in ["Precipitation", "Longitude", "Latitude"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df[(df["Date"] >= pd.Timestamp(start_date)) & (df["Date"] <= pd.Timestamp(end_date))]

# Annual means
df["Year"] = df["Date"].dt.year

station_annual = (
    df.groupby(
        ["Station", "Year"],
        as_index=False,
    )
    .agg(
        Longitude=("Longitude", "first"),
        Latitude=("Latitude", "first"),
        Annual_mean=("Precipitation", "mean"),
        Valid_days=("Precipitation", "count"),
    )
)

# CV from annual means
station_cv = (
    station_annual.groupby(
        "Station",
        as_index=False,
    )
    .agg(
        Longitude=("Longitude", "first"),
        Latitude=("Latitude", "first"),
        Mean_precipitation=("Annual_mean", "mean"),
        Std_precipitation=(
            "Annual_mean",
            lambda x: x.std(ddof=0),
        ),
        Number_of_years=("Year", "nunique"),
    )
)

station_cv["Coefficient_of_variation"] = (
    station_cv["Std_precipitation"]
    / station_cv["Mean_precipitation"]
    * 100.0
)



station_cv.loc[station_cv["Mean_precipitation"] < MIN_MEAN_PRECIP, "Coefficient_of_variation"] = np.nan
station_cv = station_cv.replace([np.inf, -np.inf], np.nan).dropna(subset=["Coefficient_of_variation"])

station_points = gpd.GeoDataFrame(
    station_cv.copy(),
    geometry=gpd.points_from_xy(station_cv["Longitude"], station_cv["Latitude"]),
    crs="EPSG:4326",
)
station_points = station_points[station_points.geometry.apply(morocco_polygon.covers)].copy()
station_cv = pd.DataFrame(station_points.drop(columns="geometry"))
station_output_csv = TABLE_DIR / "station_interannual_cv_annual_mean_precipitation_1979_2014.csv"
station_cv.to_csv(station_output_csv, index=False)

bounds = np.arange(min_value, max_value + step_size, step_size)
"""cmap = mpl.colormaps["BrBG"]
norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend="max")
"""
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







fig = plt.figure(figsize=(27, 21), dpi=300)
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
    fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())
    for row in range(2)
    for col in range(4)
]

plot_items = list(gridded_cv.items())
image = None

for index, (dataset_name, da) in enumerate(plot_items):
    ax = axs[index]
    image = ax.imshow(
        da.values,
        extent=[float(da.lon.min()), float(da.lon.max()), float(da.lat.min()), float(da.lat.max())],
        origin="lower",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        transform=ccrs.PlateCarree(),
        zorder=1,
    )
    morocco_boundary.boundary.plot(ax=ax, edgecolor="black", linewidth=0.9, zorder=3)
    ax.text(0.60, 0.97, dataset_name, transform=ax.transAxes, ha="center", va="bottom", fontsize=TITLE_SIZE, fontweight="bold")
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.set_axis_off()
    ax.set_anchor("C")

ax = axs[len(plot_items)]
ax.scatter(
    station_cv["Longitude"],
    station_cv["Latitude"],
    c=station_cv["Coefficient_of_variation"],
    cmap=cmap,
    norm=norm,
    s=68,
    edgecolor="black",
    linewidth=0.55,
    transform=ccrs.PlateCarree(),
    zorder=4,
)
morocco_boundary.boundary.plot(ax=ax, edgecolor="black", linewidth=0.9, zorder=3)
ax.text(0.60, 0.97, "g) In-situ stations", transform=ax.transAxes, ha="center", va="bottom", fontsize=TITLE_SIZE, fontweight="bold")
ax.set_extent(extent, crs=ccrs.PlateCarree())
ax.set_axis_off()
ax.set_anchor("C")

for index in range(len(plot_items) + 1, len(axs)):
    axs[index].set_visible(False)

colorbar_axis = fig.add_axes([0.89, 0.13, 0.017, 0.70])
colorbar_ticks = np.arange(min_value, max_value + 0.001, step_size)
colorbar = fig.colorbar(image, cax=colorbar_axis, orientation="vertical", extend="max", ticks=colorbar_ticks)
colorbar.set_label("Coefficient of variation (%)", fontsize=COLORBAR_SIZE, fontweight="bold", labelpad=10)
colorbar.set_ticklabels([f"{value:.0f}" for value in colorbar_ticks])
colorbar.ax.tick_params(labelsize=COLORBAR_SIZE, width=1.0, length=4)

fig.suptitle(
    "Interannual coefficient of variation of annual mean daily precipitation (1979–2014)",
    fontsize=SUPTITLE_SIZE,
    fontweight="bold",
    y=0.955,
)

output_figure = FIGURE_DIR / "interannual_cv_annual_mean_precipitation_1979_2014.png"
plt.savefig(output_figure, dpi=300, bbox_inches="tight", pad_inches=0)
print("=" * 80)
print(f"Figure saved as: {output_figure}")
print("=" * 80)
plt.show()
