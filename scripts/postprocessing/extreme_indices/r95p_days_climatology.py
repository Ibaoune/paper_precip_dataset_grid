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
FIGURE_DIR = PROJECT_DIR / "outputs" / "figures" / "extreme_indices"
NETCDF_DIR = PROJECT_DIR / "outputs" / "netcdf" / "extreme_indices" / "r95p_days"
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

# Fixed percentile reference period
base_start = "1979-01-01"
base_end = "2014-12-31"

extent = [-18, 0, 20, 38]

# Wet-day definition
WET_DAY_THRESHOLD = 1.0  # mm/day

TIME_CHUNK = 365

# Minimum number of wet days required to calculate
# the grid-cell/station 95th percentile
MIN_WET_DAYS = 30

# Minimum valid daily coverage required for one year
MIN_VALID_FRACTION_PER_YEAR = 0.90

# R95p Days climatology color scale (days/year)
# Adjust after checking the printed maxima
min_value = 0.0
max_value = 8.0
step_size = 1.0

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
        if "time" in ds[variable].dims and ds[variable].ndim >= 3:
            return variable

    raise ValueError(
        "Could not detect precipitation variable. "
        f"Available variables: {list(ds.data_vars)}"
    )


def standardize_dataset(ds):
    """Standardize longitude and latitude coordinates."""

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
    """Convert dates to datetime64, sort, and remove duplicates."""

    if "time" not in ds.coords:
        raise ValueError(f"No time coordinate found in {file_path}")

    if not np.issubdtype(ds["time"].dtype, np.datetime64):

        print("Converting time coordinate to datetime64...")

        converted_time = pd.to_datetime(
            ds["time"].values,
            errors="coerce"
        )

        valid_time = ~pd.isna(converted_time)

        invalid_count = int((~valid_time).sum())

        if invalid_count > 0:

            print(f"Removing {invalid_count} invalid dates.")

            ds = ds.isel(
                time=np.where(valid_time)[0]
            )

            converted_time = converted_time[valid_time]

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

        print(
            f"Removing {int(duplicated.sum())} duplicated dates."
        )

        ds = ds.isel(
            time=np.where(~duplicated)[0]
        )

    return ds


def clip_dataset(ds):
    """Clip dataset to the selected spatial domain."""

    return ds.sel(
        lon=slice(extent[0], extent[1]),
        lat=slice(extent[2], extent[3])
    )


def create_morocco_mask(lat, lon):
    """Create a Boolean Morocco mask."""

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


def mask_to_morocco(da):
    """Mask values outside Morocco."""

    mask = create_morocco_mask(
        da["lat"],
        da["lon"]
    )

    return da.where(mask)


def prepare_spatial_field(da):
    """Return a two-dimensional lat-lon field."""

    da = da.squeeze(drop=True)

    extra_dims = [
        dim for dim in da.dims
        if dim not in ["lat", "lon"]
    ]

    for dim in extra_dims:
        da = da.isel(
            {dim: 0},
            drop=True
        )

    return da.transpose(
        "lat",
        "lon"
    )


def calculate_r95p_days(file_path, dataset_name):
    """
    Calculate R95p Days.

    Definition:
      1. Wet days are days with precipitation >= 1 mm/day.
      2. Calculate a fixed grid-cell 95th percentile from wet days
         during 1979-2014.
      3. For each year, count days where precipitation is strictly
         greater than that fixed 95th-percentile threshold.
      4. Calculate the 1979-2014 mean annual number of exceedance days.

    Returns
    -------
    climatology : DataArray(lat, lon)
        Mean annual R95p Days, in days/year.
    """

    print(f"Opening: {file_path}")

    ds = xr.open_dataset(
        file_path,
        chunks={"time": TIME_CHUNK}
    )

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

    # ======================================================
    # FIXED WET-DAY 95TH-PERCENTILE THRESHOLD
    # ======================================================
    base = da.sel(
        time=slice(base_start, base_end)
    )

    wet_base = base.where(
        base >= WET_DAY_THRESHOLD
    )

    wet_day_count = wet_base.notnull().sum(
        dim="time"
    )

    print(
        "Calculating the grid-cell wet-day 95th percentile..."
    )

    threshold = wet_base.quantile(
        0.95,
        dim="time",
        skipna=True
    )

    threshold = threshold.where(
        wet_day_count >= MIN_WET_DAYS
    )

    if "quantile" in threshold.coords:
        threshold = threshold.drop_vars("quantile")

    # ======================================================
    # ANNUAL NUMBER OF DAYS ABOVE THE 95TH PERCENTILE
    # ======================================================
    exceedance = (
        (da >= WET_DAY_THRESHOLD) &
        (da > threshold)
    )

    # Preserve missing values rather than converting them to False
    exceedance = exceedance.where(
        da.notnull()
    )

    valid_day_count = da.notnull().groupby(
        "time.year"
    ).sum(
        dim="time"
    )

    expected_day_count = xr.ones_like(
        da,
        dtype=np.int16
    ).groupby(
        "time.year"
    ).sum(
        dim="time"
    )

    valid_fraction = (
        valid_day_count /
        expected_day_count
    )

    print("Counting annual R95p Days...")

    annual_r95p_days = exceedance.groupby(
        "time.year"
    ).sum(
        dim="time",
        skipna=True,
        min_count=1
    )

    annual_r95p_days = annual_r95p_days.where(
        valid_fraction >= MIN_VALID_FRACTION_PER_YEAR
    )

    annual_r95p_days = annual_r95p_days.where(
        threshold.notnull()
    )

    annual_r95p_days.name = "R95p_days_annual"

    annual_r95p_days.attrs = {
        "long_name": (
            "Annual number of days exceeding the fixed "
            "wet-day 95th-percentile precipitation threshold"
        ),
        "units": "days/year",
        "wet_day_threshold": (
            f"{WET_DAY_THRESHOLD} mm/day"
        ),
        "percentile_reference_period": (
            f"{base_start} to {base_end}"
        ),
        "percentile": 95,
        "comparison_operator": "strictly greater than",
        "minimum_valid_fraction_per_year": (
            MIN_VALID_FRACTION_PER_YEAR
        )
    }

    # ======================================================
    # CLIMATOLOGICAL MEAN ANNUAL NUMBER OF R95p DAYS
    # ======================================================
    climatology = annual_r95p_days.mean(
        dim="year",
        skipna=True
    )

    climatology = prepare_spatial_field(
        climatology
    )

    climatology = climatology.compute()
    climatology = mask_to_morocco(
        climatology
    )

    climatology.name = "R95p_days_climatology"

    climatology.attrs = {
        "long_name": (
            "Mean annual number of days exceeding the "
            "wet-day 95th percentile during 1979-2014"
        ),
        "units": "days/year",
        "reference_period": (
            f"{base_start} to {base_end}"
        )
    }

    threshold = prepare_spatial_field(
        threshold
    ).compute()

    threshold = mask_to_morocco(
        threshold
    )

    annual_r95p_days = annual_r95p_days.compute()

    morocco_mask = create_morocco_mask(
        annual_r95p_days["lat"],
        annual_r95p_days["lon"]
    )

    annual_r95p_days = annual_r95p_days.where(
        morocco_mask
    )

    # ======================================================
    # SAVE NETCDF
    # ======================================================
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

    output_nc = NETCDF_DIR / f"{safe_name}_R95p_days_1979_2014.nc"

    output_ds = xr.Dataset({
        "R95p_days_annual": (
            annual_r95p_days.astype(np.float32)
        ),
        "R95p_days_climatology": (
            climatology.astype(np.float32)
        ),
        "R95p_threshold": (
            threshold.astype(np.float32)
        )
    })

    output_ds.attrs = {
        "index": "R95p Days",
        "analysis_period": (
            f"{start_date} to {end_date}"
        ),
        "percentile_reference_period": (
            f"{base_start} to {base_end}"
        ),
        "wet_day_definition": (
            f"Daily precipitation >= {WET_DAY_THRESHOLD} mm/day"
        ),
        "definition": (
            "Annual number of days with daily precipitation "
            "strictly greater than the fixed wet-day "
            "95th-percentile threshold"
        )
    }

    encoding = {
        "R95p_days_annual": {
            "dtype": "float32",
            "zlib": True,
            "complevel": 4,
            "_FillValue": np.float32(-9999.0)
        },
        "R95p_days_climatology": {
            "dtype": "float32",
            "zlib": True,
            "complevel": 4,
            "_FillValue": np.float32(-9999.0)
        },
        "R95p_threshold": {
            "dtype": "float32",
            "zlib": True,
            "complevel": 4,
            "_FillValue": np.float32(-9999.0)
        }
    }

    output_ds.to_netcdf(
        output_nc,
        encoding=encoding
    )

    print(f"Saved NetCDF: {output_nc}")

    ds.close()

    return climatology


def calculate_station_r95p_days(df):
    """
    Calculate station-level R95p Days.

    The plotted value is the mean annual number of days exceeding
    the station-specific wet-day 95th-percentile threshold.
    """

    results = []

    first_year = pd.Timestamp(start_date).year
    last_year = pd.Timestamp(end_date).year

    full_dates = pd.date_range(
        start=start_date,
        end=end_date,
        freq="D"
    )

    for station, group in df.groupby("Station"):

        group = group.sort_values("Date").copy()

        # One value per date
        group = (
            group.groupby("Date", as_index=False)
            .agg({
                "Station": "first",
                "Longitude": "first",
                "Latitude": "first",
                "Precipitation": "mean"
            })
        )

        series = (
            group.set_index("Date")["Precipitation"]
            .reindex(full_dates)
        )

        base = series.loc[
            base_start:base_end
        ]

        wet_base = base[
            base >= WET_DAY_THRESHOLD
        ]

        if wet_base.count() < MIN_WET_DAYS:
            continue

        threshold = wet_base.quantile(0.95)

        annual_values = []

        for year in range(first_year, last_year + 1):

            year_series = series[
                series.index.year == year
            ]

            expected_days = len(year_series)
            valid_days = year_series.notna().sum()

            if expected_days == 0:
                annual_values.append(np.nan)
                continue

            valid_fraction = (
                valid_days / expected_days
            )

            if valid_fraction < MIN_VALID_FRACTION_PER_YEAR:
                annual_values.append(np.nan)
                continue

            annual_count = (
                (
                    (year_series >= WET_DAY_THRESHOLD) &
                    (year_series > threshold)
                )
                .sum()
            )

            annual_values.append(
                float(annual_count)
            )

        annual_values = np.asarray(
            annual_values,
            dtype=float
        )

        finite_values = annual_values[
            np.isfinite(annual_values)
        ]

        if finite_values.size == 0:
            continue

        results.append({
            "Station": station,
            "Longitude": group["Longitude"].dropna().iloc[0],
            "Latitude": group["Latitude"].dropna().iloc[0],
            "R95p_threshold": threshold,
            "R95p_days_climatology": float(
                np.nanmean(finite_values)
            ),
            "R95p_days_minimum": float(
                np.nanmin(finite_values)
            ),
            "R95p_days_maximum": float(
                np.nanmax(finite_values)
            ),
            "Valid_years": int(
                finite_values.size
            )
        })

    return pd.DataFrame(results)


# ==========================================================
# CALCULATE GRIDDED R95p DAYS
# ==========================================================
gridded_r95p_days = {}

for dataset_name, file_path in files.items():

    print("\n" + "=" * 80)
    print(f"Processing {dataset_name}")
    print("=" * 80)

    gridded_r95p_days[dataset_name] = (
        calculate_r95p_days(
            file_path,
            dataset_name
        )
    )

# ==========================================================
# CALCULATE STATION R95p DAYS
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

station_r95p_days = calculate_station_r95p_days(
    df
)

if station_r95p_days.empty:

    raise ValueError(
        "No station has sufficient data to calculate R95p Days."
    )

station_points = gpd.GeoDataFrame(
    station_r95p_days.copy(),
    geometry=gpd.points_from_xy(
        station_r95p_days["Longitude"],
        station_r95p_days["Latitude"]
    ),
    crs="EPSG:4326"
)

station_points = station_points[
    station_points.geometry.apply(
        morocco_polygon.covers
    )
].copy()

station_r95p_days = pd.DataFrame(
    station_points.drop(columns="geometry")
)

station_csv = TABLE_DIR / "stations_R95p_days_1979_2014.csv"

station_r95p_days.to_csv(
    station_csv,
    index=False
)

print(f"Saved station results: {station_csv}")

# ==========================================================
# PRINT DATA RANGES
# ==========================================================
print("\nR95p Days climatology ranges (days/year):")

for dataset_name, da in gridded_r95p_days.items():

    print(
        dataset_name,
        "min =", float(da.min(skipna=True)),
        "mean =", float(da.mean(skipna=True)),
        "max =", float(da.max(skipna=True))
    )

print(
    "In-situ stations:",
    "min =", (
        station_r95p_days["R95p_days_climatology"].min()
    ),
    "mean =", (
        station_r95p_days["R95p_days_climatology"].mean()
    ),
    "max =", (
        station_r95p_days["R95p_days_climatology"].max()
    )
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

cmap = mpl.colormaps["YlGnBu"]

norm = mpl.colors.BoundaryNorm(
    boundaries=bounds,
    ncolors=cmap.N,
    extend="max"
)

# ==========================================================
# FIGURE: 2 ROWS x 4 COLUMNS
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
        gs[row, column],
        projection=ccrs.PlateCarree()
    )
    for row in range(2)
    for column in range(4)
]

plot_items = list(
    gridded_r95p_days.items()
)

image = None

# ==========================================================
# PLOT GRIDDED DATASETS
# ==========================================================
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
# PLOT IN-SITU STATIONS
# ==========================================================
station_index = len(plot_items)

ax = axs[station_index]

scatter = ax.scatter(
    station_r95p_days["Longitude"],
    station_r95p_days["Latitude"],
    c=station_r95p_days["R95p_days_climatology"],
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
    0.905,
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
    "Mean annual R95p Days (days/year)",
    fontsize=COLORBAR_SIZE,
    fontweight="bold",
    labelpad=12
)

colorbar.set_ticks(
    colorbar_ticks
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
# MAIN TITLE
# ==========================================================
fig.suptitle(
    (
        ""
        ""
    ),
    fontsize=SUPTITLE_SIZE,
    fontweight="bold",
    y=0.975
)

# ==========================================================
# SAVE FIGURE
# ==========================================================
output_figure = FIGURE_DIR / "R95p_days_climatology_1979_2014_all_datasets.png"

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
