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

from numba import njit, prange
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
FIGURE_DIR = PROJECT_DIR / "outputs" / "figures" / "extreme_indices"
NETCDF_DIR = PROJECT_DIR / "outputs" / "netcdf" / "extreme_indices" / "cdd"
TABLE_DIR = PROJECT_DIR / "outputs" / "tables"

for output_directory in (FIGURE_DIR, NETCDF_DIR, TABLE_DIR):
    output_directory.mkdir(parents=True, exist_ok=True)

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

# ETCCDI / Climdex dry-day definition
DRY_DAY_THRESHOLD = 1.0  # RR < 1 mm/day

# A year is accepted only when at least 90% of expected
# daily values are available.
MIN_VALID_FRACTION_PER_YEAR = 0.90

# CDD color scale
min_value = 0.0
max_value = 300.0
step_size = 30.0

# Set to True only if you want to keep the annual 3-D field
SAVE_ANNUAL_CDD = True

# ==========================================================
# FONT SETTINGS
# ==========================================================
FONT_SIZE = 18
TITLE_SIZE = 18
SUPTITLE_SIZE = 20
COLORBAR_SIZE = 18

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
    lon_candidates = ["lon", "longitude", "x"]
    lat_candidates = ["lat", "latitude", "y"]

    lon_name = next(
        (name for name in lon_candidates
         if name in ds.coords or name in ds.variables),
        None
    )

    lat_name = next(
        (name for name in lat_candidates
         if name in ds.coords or name in ds.variables),
        None
    )

    if lon_name is None or lat_name is None:
        raise ValueError("Could not detect longitude/latitude names.")

    return lon_name, lat_name


def detect_precip_variable(ds):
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
        name = variable.lower()

        if any(keyword in name for keyword in ["precip", "rain"]):
            return variable

    for variable in ds.data_vars:
        if "time" in ds[variable].dims and ds[variable].ndim >= 3:
            return variable

    raise ValueError(
        "Could not detect precipitation variable. "
        f"Available variables: {list(ds.data_vars)}"
    )


def standardize_dataset(ds):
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


def standardize_time(ds, file_path):
    if "time" not in ds.coords:
        raise ValueError(f"No time coordinate found in {file_path}")

    if not np.issubdtype(ds["time"].dtype, np.datetime64):
        converted_time = pd.to_datetime(
            ds["time"].values,
            errors="coerce"
        )

        valid = ~pd.isna(converted_time)

        if (~valid).sum() > 0:
            print(f"Removing {int((~valid).sum())} invalid dates.")

            ds = ds.isel(
                time=np.where(valid)[0]
            )

            converted_time = converted_time[valid]

        ds = ds.assign_coords(
            time=converted_time.values
        )

    ds = ds.sortby("time")

    time_index = pd.DatetimeIndex(
        ds["time"].values
    )

    duplicated = time_index.duplicated(
        keep="first"
    )

    if duplicated.any():
        print(f"Removing {int(duplicated.sum())} duplicated dates.")

        ds = ds.isel(
            time=np.where(~duplicated)[0]
        )

    return ds


def clip_dataset(ds):
    return ds.sel(
        lon=slice(extent[0], extent[1]),
        lat=slice(extent[2], extent[3])
    )


def create_morocco_mask(lat, lon):
    lon2d, lat2d = np.meshgrid(
        lon.values,
        lat.values
    )

    mask = np.array([
        morocco_polygon.covers(
            Point(lon_value, lat_value)
        )
        for lon_value, lat_value in zip(
            lon2d.ravel(),
            lat2d.ravel()
        )
    ]).reshape(lon2d.shape)

    return xr.DataArray(
        mask,
        coords={
            "lat": lat,
            "lon": lon
        },
        dims=("lat", "lon"),
        name="morocco_mask"
    )


def open_precipitation(file_path):
    print(f"Opening: {file_path}")

    ds = xr.open_dataset(file_path)

    ds = standardize_dataset(ds)
    ds = standardize_time(ds, file_path)
    ds = clip_dataset(ds)

    variable = detect_precip_variable(ds)

    print(f"Detected variable: {variable}")

    da = ds[variable]

    if "time" not in da.dims:
        ds.close()

        raise ValueError(
            f"{variable} in {file_path} has no time dimension."
        )

    da = da.sel(
        time=slice(start_date, end_date)
    )

    if da.sizes["time"] == 0:
        ds.close()

        raise ValueError(
            f"No data between {start_date} and {end_date}."
        )

    extra_dims = [
        dim for dim in da.dims
        if dim not in ["time", "lat", "lon"]
    ]

    for dim in extra_dims:
        da = da.isel(
            {dim: 0},
            drop=True
        )

    da = da.transpose(
        "time",
        "lat",
        "lon"
    )

    # Load once into memory.
    # This avoids thousands of tiny lazy Dask operations.
    values = da.values.astype(np.float32)

    time_values = pd.DatetimeIndex(
        da["time"].values
    )

    lat_values = da["lat"].values
    lon_values = da["lon"].values

    ds.close()

    return values, time_values, lat_values, lon_values


# ==========================================================
# FAST NUMBA CDD CALCULATION
# ==========================================================
@njit(parallel=True, cache=True)
def calculate_cdd_numba(
    values_2d,
    years,
    year_start_indices,
    year_end_indices,
    threshold,
    minimum_valid_fraction
):
    """
    values_2d shape: (time, pixels)

    Returns:
        annual_cdd shape: (years, pixels)

    Dry spells crossing 31 December are carried forward
    and assigned to the year in which they end.
    Missing values break a dry spell.
    """

    ntime, npixels = values_2d.shape
    nyears = year_start_indices.size

    result = np.full(
        (nyears, npixels),
        np.nan,
        dtype=np.float32
    )

    # Determine annual data validity
    valid_year = np.zeros(
        (nyears, npixels),
        dtype=np.uint8
    )

    for year_index in prange(nyears):

        start = year_start_indices[year_index]
        end = year_end_indices[year_index]
        expected = end - start

        for pixel in range(npixels):

            valid_count = 0

            for time_index in range(start, end):
                if np.isfinite(values_2d[time_index, pixel]):
                    valid_count += 1

            if expected > 0:
                fraction = valid_count / expected

                if fraction >= minimum_valid_fraction:
                    valid_year[year_index, pixel] = 1
                    result[year_index, pixel] = 0.0

    # Calculate continuous dry runs over the full record
    for pixel in prange(npixels):

        current_run = 0
        run_end_year_index = -1

        for time_index in range(ntime):

            value = values_2d[time_index, pixel]

            # Find the corresponding year index
            year_value = years[time_index]
            year_index = year_value - years[0]

            if not np.isfinite(value):

                if (
                    current_run > 0 and
                    run_end_year_index >= 0 and
                    valid_year[run_end_year_index, pixel] == 1
                ):
                    if current_run > result[run_end_year_index, pixel]:
                        result[run_end_year_index, pixel] = current_run

                current_run = 0
                run_end_year_index = -1
                continue

            if value < threshold:

                current_run += 1
                run_end_year_index = year_index

            else:

                if (
                    current_run > 0 and
                    run_end_year_index >= 0 and
                    valid_year[run_end_year_index, pixel] == 1
                ):
                    if current_run > result[run_end_year_index, pixel]:
                        result[run_end_year_index, pixel] = current_run

                current_run = 0
                run_end_year_index = -1

        # Close an unfinished final dry spell
        if (
            current_run > 0 and
            run_end_year_index >= 0 and
            valid_year[run_end_year_index, pixel] == 1
        ):
            if current_run > result[run_end_year_index, pixel]:
                result[run_end_year_index, pixel] = current_run

    return result


def build_year_indices(time_index):
    years = time_index.year.to_numpy(dtype=np.int32)

    unique_years = np.arange(
        pd.Timestamp(start_date).year,
        pd.Timestamp(end_date).year + 1,
        dtype=np.int32
    )

    start_indices = np.empty(
        unique_years.size,
        dtype=np.int64
    )

    end_indices = np.empty(
        unique_years.size,
        dtype=np.int64
    )

    for index, year in enumerate(unique_years):

        positions = np.where(years == year)[0]

        if positions.size == 0:
            raise ValueError(f"No daily values found for year {year}.")

        start_indices[index] = positions[0]
        end_indices[index] = positions[-1] + 1

    return years, unique_years, start_indices, end_indices


def calculate_climdex_cdd_fast(file_path, dataset_name):
    values, time_index, lat, lon = open_precipitation(
        file_path
    )

    ntime, nlat, nlon = values.shape
    npixels = nlat * nlon

    print(
        f"Input array: {ntime} days × {nlat} lat × "
        f"{nlon} lon = {npixels} pixels"
    )

    values_2d = np.ascontiguousarray(
        values.reshape(ntime, npixels)
    )

    years, output_years, start_indices, end_indices = (
        build_year_indices(time_index)
    )

    print("Calculating CDD with Numba parallel processing...")

    annual_2d = calculate_cdd_numba(
        values_2d,
        years,
        start_indices,
        end_indices,
        DRY_DAY_THRESHOLD,
        MIN_VALID_FRACTION_PER_YEAR
    )

    annual_values = annual_2d.reshape(
        output_years.size,
        nlat,
        nlon
    )

    annual_cdd = xr.DataArray(
        annual_values,
        coords={
            "year": output_years,
            "lat": lat,
            "lon": lon
        },
        dims=("year", "lat", "lon"),
        name="CDD_annual"
    )

    morocco_mask = create_morocco_mask(
        annual_cdd["lat"],
        annual_cdd["lon"]
    )

    annual_cdd = annual_cdd.where(
        morocco_mask
    )

    cdd_climatology = annual_cdd.mean(
        dim="year",
        skipna=True
    )

    cdd_climatology.name = "CDD_climatology"

    annual_cdd.attrs = {
        "long_name": (
            "Annual maximum number of consecutive dry days"
        ),
        "units": "days",
        "definition": (
            "Maximum number of consecutive days with "
            f"daily precipitation < {DRY_DAY_THRESHOLD} mm"
        ),
        "carry_over_convention": (
            "Dry spells crossing calendar years are assigned "
            "to the year in which the spell ends"
        ),
        "minimum_valid_fraction_per_year": (
            MIN_VALID_FRACTION_PER_YEAR
        )
    }

    cdd_climatology.attrs = {
        "long_name": (
            "Mean annual maximum consecutive dry days "
            "during 1979-2014"
        ),
        "units": "days"
    }

    safe_name = (
        dataset_name
        .replace("a) ", "")
        .replace("b) ", "")
        .replace("c) ", "")
        .replace("d) ", "")
        .replace("e) ", "")
        .replace("f) ", "")
        .replace(" ", "_")
        .replace("-", "")
        .lower()
    )

    output_nc = NETCDF_DIR / f"{safe_name}_climdex_CDD_1979_2014.nc"

    if SAVE_ANNUAL_CDD:

        output_ds = xr.Dataset({
            "CDD_annual": annual_cdd.astype(np.float32),
            "CDD_climatology": (
                cdd_climatology.astype(np.float32)
            )
        })

    else:

        output_ds = xr.Dataset({
            "CDD_climatology": (
                cdd_climatology.astype(np.float32)
            )
        })

    output_ds.attrs = {
        "index": "Climdex/ETCCDI CDD",
        "analysis_period": f"{start_date} to {end_date}",
        "dry_day_definition": (
            f"Daily precipitation < {DRY_DAY_THRESHOLD} mm"
        ),
        "implementation": (
            "Numba parallel compiled calculation"
        )
    }

    encoding = {}

    for variable in output_ds.data_vars:

        encoding[variable] = {
            "dtype": "float32",
            "zlib": True,
            "complevel": 4,
            "_FillValue": np.float32(-9999.0)
        }

    output_ds.to_netcdf(
        output_nc,
        encoding=encoding
    )

    print(f"Saved NetCDF: {output_nc}")

    del values
    del values_2d
    del annual_2d
    del annual_values

    return cdd_climatology


def calculate_station_cdd_fast(group):
    group = group.sort_values("Date").copy()

    complete_dates = pd.date_range(
        start=start_date,
        end=end_date,
        freq="D"
    )

    series = (
        group.groupby("Date")["Precipitation"]
        .mean()
        .reindex(complete_dates)
    )

    values = series.to_numpy(
        dtype=np.float32
    ).reshape(-1, 1)

    years, output_years, start_indices, end_indices = (
        build_year_indices(complete_dates)
    )

    annual = calculate_cdd_numba(
        np.ascontiguousarray(values),
        years,
        start_indices,
        end_indices,
        DRY_DAY_THRESHOLD,
        MIN_VALID_FRACTION_PER_YEAR
    )

    return annual[:, 0]


# ==========================================================
# CALCULATE GRIDDED CDD
# ==========================================================
gridded_cdd = {}

for dataset_name, file_path in files.items():

    print("\n" + "=" * 80)
    print(f"Processing {dataset_name}")
    print("=" * 80)

    gridded_cdd[dataset_name] = calculate_climdex_cdd_fast(
        file_path,
        dataset_name
    )

# ==========================================================
# CALCULATE STATION CDD
# ==========================================================
print("\n" + "=" * 80)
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


station_rows = []

for station, group in df.groupby("Station"):

    annual_values = calculate_station_cdd_fast(
        group
    )

    finite = annual_values[
        np.isfinite(annual_values)
    ]

    if finite.size == 0:
        continue

    station_rows.append({
        "Station": station,
        "Longitude": group["Longitude"].dropna().iloc[0],
        "Latitude": group["Latitude"].dropna().iloc[0],
        "CDD_climatology": float(np.nanmean(finite)),
        "CDD_minimum": float(np.nanmin(finite)),
        "CDD_maximum": float(np.nanmax(finite)),
        "Valid_years": int(finite.size)
    })

station_cdd = pd.DataFrame(
    station_rows
)

if station_cdd.empty:
    raise ValueError(
        "No station has sufficient data to calculate CDD."
    )

station_points = gpd.GeoDataFrame(
    station_cdd.copy(),
    geometry=gpd.points_from_xy(
        station_cdd["Longitude"],
        station_cdd["Latitude"]
    ),
    crs="EPSG:4326"
)

station_points = station_points[
    station_points.geometry.apply(
        morocco_polygon.covers
    )
].copy()

station_cdd = pd.DataFrame(
    station_points.drop(columns="geometry")
)

station_csv = TABLE_DIR / "stations_climdex_CDD_1979_2014.csv"

station_cdd.to_csv(
    station_csv,
    index=False
)

print(f"Saved station results: {station_csv}")

# ==========================================================
# PRINT RANGES
# ==========================================================
print("\nCDD climatology ranges (days):")

for dataset_name, da in gridded_cdd.items():

    print(
        dataset_name,
        "min =", float(da.min(skipna=True)),
        "mean =", float(da.mean(skipna=True)),
        "max =", float(da.max(skipna=True))
    )

print(
    "In-situ stations:",
    "min =", station_cdd["CDD_climatology"].min(),
    "mean =", station_cdd["CDD_climatology"].mean(),
    "max =", station_cdd["CDD_climatology"].max()
)

# ==========================================================
# COLORMAP
# ==========================================================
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


cmap = mpl.colors.ListedColormap(
    mpl.colormaps["afmhot_r"](np.linspace(0.10, 1, 256))
)


norm = mpl.colors.BoundaryNorm(
    boundaries=bounds,
    ncolors=cmap.N,
    extend="max"
)

# ==========================================================
# FIGURE: 2 ROWS × 4 COLUMNS
# ==========================================================
fig = plt.figure(
    figsize=(24, 15),
    dpi=300
)

gs = GridSpec(
    nrows=2,
    ncols=4,
    figure=fig,
    left=0.015,
    right=0.90,
    bottom=0.06,
    top=0.92,
    wspace=-0.50,
    hspace=0.10
)

axs = [
    fig.add_subplot(
        gs[row, column],
        projection=ccrs.PlateCarree()
    )
    for row in range(2)
    for column in range(4)
]

plot_items = list(
    gridded_cdd.items()
)

image = None

for index, (dataset_name, da) in enumerate(plot_items):

    ax = axs[index]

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

    ax.set_extent(
        extent,
        crs=ccrs.PlateCarree()
    )

    ax.set_axis_off()
    ax.set_anchor("C")

# ==========================================================
# STATION MAP
# ==========================================================
station_index = len(plot_items)

ax = axs[station_index]

scatter = ax.scatter(
    station_cdd["Longitude"],
    station_cdd["Latitude"],
    c=station_cdd["CDD_climatology"],
    cmap=cmap,
    norm=norm,
    s=72,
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

ax.set_extent(
    extent,
    crs=ccrs.PlateCarree()
)

ax.set_axis_off()
ax.set_anchor("C")

# Hide unused eighth panel
for index in range(
    len(plot_items) + 1,
    len(axs)
):
    axs[index].set_visible(False)

# ==========================================================
# COLORBAR
# ==========================================================
colorbar_axis = fig.add_axes([
    0.87,
    0.15,
    0.016,
    0.70
])

colorbar = fig.colorbar(
    image,
    cax=colorbar_axis,
    orientation="vertical",
    extend="max",
    ticks=colorbar_ticks
)

colorbar.set_label(
    "Mean annual maximum consecutive dry days (days)",
    fontsize=COLORBAR_SIZE,
    fontweight="bold",
    labelpad=12
)

colorbar.set_ticklabels([
    f"{value:.0f}"
    for value in colorbar_ticks
])

colorbar.ax.tick_params(
    labelsize=COLORBAR_SIZE - 2,
    width=1.0,
    length=4
)

# ==========================================================
# TITLE AND SAVE
# ==========================================================
fig.suptitle(
    (
        " "
        ""
    ),
    fontsize=SUPTITLE_SIZE,
    fontweight="bold",
    y=0.975
)

output_figure = FIGURE_DIR / "climdex_CDD_climatology_1979_2014_all_datasets.png"

plt.savefig(
    output_figure,
    dpi=300,
    bbox_inches="tight",
    pad_inches=0
)

print("\n" + "=" * 80)
print(f"Figure saved: {output_figure}")
print("=" * 80)

plt.show()
