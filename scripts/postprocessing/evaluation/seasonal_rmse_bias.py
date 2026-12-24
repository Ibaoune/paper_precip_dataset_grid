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
RAW_BOUNDARY_DIR = PROJECT_DIR / "data" / "raw" / "boundaries"
REGRIDDED_DIR = PROJECT_DIR / "data" / "generated" / "regridded"
FIGURE_DIR = PROJECT_DIR / "outputs" / "figures" / "evaluation" / "seasonal_rmse_bias"
NETCDF_DIR = PROJECT_DIR / "outputs" / "netcdf" / "evaluation" / "seasonal_rmse_bias"
TABLE_DIR = PROJECT_DIR / "outputs" / "tables"

for output_directory in (FIGURE_DIR, NETCDF_DIR, TABLE_DIR):
    output_directory.mkdir(parents=True, exist_ok=True)

shapefile_path = RAW_BOUNDARY_DIR / "DA_12Region_Shapefiles" / "DA_REGIONS_12R.shp"
mswep_file = REFERENCE_DIR / "mswep_1979_2020.nc"

files = {
    "a) RF": REGRIDDED_DIR / "rf_final_on_mswep.nc",

    "b) XGBoost": REGRIDDED_DIR / "xg_final_on_mswep.nc",

    "c) EM": REGRIDDED_DIR / "eobs_on_mswep.nc",

    "d) Kriging": REGRIDDED_DIR / "kriging_on_mswep.nc",

    "e) E-OBS": REGRIDDED_DIR / "rr_ens_mean_0.1deg_reg_v31.0e_1979_2014_Morocco_on_mswep_mean_masked.nc",

}

required_files = [shapefile_path, mswep_file, *files.values()]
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

TIME_CHUNK = 365

# Minimum number of common valid seasonal days required per cell
# The same threshold as in the original annual script is retained.
MIN_VALID_DAYS = 365

# Seasons and corresponding calendar months
SEASONS = {
    "DJF": [12, 1, 2],
    "MAM": [3, 4, 5],
    "JJA": [6, 7, 8],
    "SON": [9, 10, 11],
}

# Bias colorbar
bias_min = -2.0
bias_max = 2.0
bias_step = 0.2

# RMSE colorbar
rmse_min = 0.0
rmse_max = 10
rmse_step = 1

# Font sizes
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
    "figure.titlesize": SUPTITLE_SIZE,
})

# ==========================================================
# LOAD MOROCCO BOUNDARY
# ==========================================================
regions_data = gpd.read_file(shapefile_path)

if regions_data.crs is not None:
    if regions_data.crs.to_epsg() != 4326:
        regions_data = regions_data.to_crs(epsg=4326)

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
            "Could not detect longitude/latitude coordinates."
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
            for keyword in ["precip", "rain"]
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
    Standardize longitude and latitude coordinate names,
    convert longitude to -180/180, and sort coordinates.
    """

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
    """
    Convert string/object/cftime-like time coordinates
    to pandas datetime64, remove invalid dates, sort,
    and remove duplicate dates.
    """

    if "time" not in ds.coords:
        raise ValueError(
            f"No time coordinate found in {file_path}"
        )

    print(
        f"Original time dtype: {ds['time'].dtype}"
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

        valid_time = ~pd.isna(converted_time)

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

    ds = ds.sortby("time")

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

    print(
        f"Standardized time dtype: {ds['time'].dtype}"
    )

    return ds


def clip_dataset(ds):
    """
    Clip the dataset to the selected spatial domain.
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
    Create a Boolean Morocco mask on a regular grid.
    """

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
        dims=(
            "lat",
            "lon"
        ),
        name="morocco_mask"
    )


def open_precipitation(file_path):
    """
    Open and standardize a precipitation dataset.
    """

    print(f"Opening: {file_path}")

    ds = xr.open_dataset(
        file_path,
        chunks={
            "time": TIME_CHUNK
        }
    )

    ds = standardize_dataset(ds)
    ds = standardize_time(
        ds,
        file_path
    )
    ds = clip_dataset(ds)

    variable = detect_precip_variable(ds)

    print(
        f"Detected variable: {variable}"
    )

    da = ds[variable]

    if "time" not in da.dims:
        ds.close()

        raise ValueError(
            f"The variable {variable} in {file_path} "
            "does not contain a time dimension."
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
            f"No data found between {start_date} and "
            f"{end_date} in {file_path}"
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
            {dim: 0},
            drop=True
        )

    da = da.transpose(
        "time",
        "lat",
        "lon"
    )

    time_index = pd.DatetimeIndex(
        da["time"].values
    )

    duplicated = time_index.duplicated(
        keep="first"
    )

    if duplicated.any():
        da = da.isel(
            time=np.where(~duplicated)[0]
        )

    da = da.copy()

    print(
        "Selected period:",
        str(da["time"].values[0])[:10],
        "to",
        str(da["time"].values[-1])[:10]
    )

    print(
        f"Shape after standardization: {da.shape}"
    )

    ds.close()

    return da


def select_season(da, season_name):
    """
    Select all daily values belonging to one meteorological season.

    DJF contains December, January, and February.
    MAM contains March, April, and May.
    JJA contains June, July, and August.
    SON contains September, October, and November.

    The metrics are calculated using all daily values from the selected
    months over the full 1979-2014 period.
    """

    if season_name not in SEASONS:
        raise ValueError(
            f"Unknown season: {season_name}"
        )

    months = SEASONS[season_name]

    seasonal_da = da.where(
        da["time"].dt.month.isin(months),
        drop=True
    )

    if seasonal_da.sizes["time"] == 0:
        raise ValueError(
            f"No dates found for season {season_name}."
        )

    return seasonal_da


def calculate_metrics(
    dataset_da,
    reference_da
):
    """
    Calculate daily Bias and RMSE maps.

    Bias = mean(dataset - MSWEP)

    RMSE = sqrt(mean((dataset - MSWEP)^2))
    """

    if not np.issubdtype(
        dataset_da["time"].dtype,
        np.datetime64
    ):
        dataset_da = dataset_da.assign_coords(
            time=pd.to_datetime(
                dataset_da["time"].values,
                errors="coerce"
            )
        )

    if not np.issubdtype(
        reference_da["time"].dtype,
        np.datetime64
    ):
        reference_da = reference_da.assign_coords(
            time=pd.to_datetime(
                reference_da["time"].values,
                errors="coerce"
            )
        )

    dataset_aligned, reference_aligned = xr.align(
        dataset_da,
        reference_da,
        join="inner"
    )

    print(
        "Common aligned shape:",
        dataset_aligned.shape
    )

    common_time_count = dataset_aligned.sizes["time"]

    print(
        f"Number of common dates: {common_time_count}"
    )

    if common_time_count == 0:
        raise ValueError(
            "No common dates were found with MSWEP."
        )

    print(
        "Common period:",
        str(dataset_aligned["time"].values[0])[:10],
        "to",
        str(dataset_aligned["time"].values[-1])[:10]
    )

    common_valid = (
        dataset_aligned.notnull() &
        reference_aligned.notnull()
    )

    valid_count = common_valid.sum(
        dim="time"
    )

    difference = (
        dataset_aligned -
        reference_aligned
    ).where(common_valid)

    bias = difference.mean(
        dim="time",
        skipna=True
    )

    rmse = np.sqrt(
        (
            difference ** 2
        ).mean(
            dim="time",
            skipna=True
        )
    )

    bias = bias.where(
        valid_count >= MIN_VALID_DAYS
    )

    rmse = rmse.where(
        valid_count >= MIN_VALID_DAYS
    )

    bias.name = "bias"
    rmse.name = "rmse"
    valid_count.name = "valid_day_count"

    bias.attrs = {
        "long_name": (
            "Mean precipitation bias relative to MSWEP"
        ),
        "definition": (
            "Evaluated dataset minus MSWEP"
        ),
        "units": "mm/day"
    }

    rmse.attrs = {
        "long_name": (
            "Daily precipitation root mean square error "
            "relative to MSWEP"
        ),
        "units": "mm/day"
    }

    valid_count.attrs = {
        "long_name": (
            "Number of common valid daily observations"
        ),
        "units": "days"
    }

    return bias, rmse, valid_count


def spatial_statistics(da):
    """
    Calculate spatial minimum, mean, maximum,
    and valid-pixel count.
    """

    values = da.values

    finite_values = values[
        np.isfinite(values)
    ]

    if finite_values.size == 0:
        return {
            "minimum": np.nan,
            "mean": np.nan,
            "maximum": np.nan,
            "valid_pixels": 0
        }

    return {
        "minimum": float(
            np.nanmin(finite_values)
        ),
        "mean": float(
            np.nanmean(finite_values)
        ),
        "maximum": float(
            np.nanmax(finite_values)
        ),
        "valid_pixels": int(
            finite_values.size
        )
    }


def clean_dataset_name(dataset_name):
    """
    Convert dataset label into a safe filename.
    """

    safe_name = dataset_name

    for prefix in [
        "a) ",
        "b) ",
        "c) ",
        "d) ",
        "e) "
    ]:
        safe_name = safe_name.replace(
            prefix,
            ""
        )

    safe_name = (
        safe_name
        .replace(" ", "_")
        .replace("-", "")
        .lower()
    )

    return safe_name


def save_metric_dataset(
    dataset_name,
    season_name,
    bias,
    rmse,
    valid_count
):
    """
    Save seasonal Bias, RMSE, and valid-day count to NetCDF.
    """

    safe_name = clean_dataset_name(
        dataset_name
    )

    output_file = NETCDF_DIR / (
        f"{safe_name}_{season_name.lower()}_bias_rmse_vs_mswep.nc"
    )

    output_ds = xr.Dataset({
        "bias": bias.astype(
            np.float32
        ),
        "rmse": rmse.astype(
            np.float32
        ),
        "valid_day_count": valid_count.astype(
            np.int32
        )
    })

    output_ds.attrs = {
        "reference_dataset": "MSWEP",
        "season": season_name,
        "season_months": ",".join(
            str(month)
            for month in SEASONS[season_name]
        ),
        "comparison_period": (
            f"{start_date} to {end_date}"
        ),
        "bias_definition": (
            "Evaluated dataset minus MSWEP"
        ),
        "rmse_definition": (
            "Square root of mean squared daily difference"
        ),
        "minimum_valid_days": MIN_VALID_DAYS
    }

    encoding = {
        "bias": {
            "dtype": "float32",
            "zlib": True,
            "complevel": 4,
            "_FillValue": np.float32(-9999.0)
        },

        "rmse": {
            "dtype": "float32",
            "zlib": True,
            "complevel": 4,
            "_FillValue": np.float32(-9999.0)
        },

        "valid_day_count": {
            "dtype": "int32",
            "zlib": True,
            "complevel": 4,
            "_FillValue": np.int32(-9999)
        }
    }

    output_ds.to_netcdf(
        output_file,
        encoding=encoding
    )

    print(
        f"Saved: {output_file}"
    )


def plot_metric_maps(
    metric_maps,
    metric_name,
    season_name,
    output_file
):
    """
    Plot all dataset maps for one metric and one season.
    The original design parameters are preserved.
    """

    number_of_maps = len(
        metric_maps
    )

    if metric_name == "Bias":
        levels = np.arange(
            bias_min,
            bias_max + bias_step,
            bias_step
        )

        ticks = np.arange(
            bias_min,
            bias_max + 0.001,
            bias_step
        )

        cmap = mpl.colormaps["RdBu_r"]

        norm = mpl.colors.BoundaryNorm(
            boundaries=levels,
            ncolors=cmap.N,
            extend="both"
        )

        extend = "both"

        colorbar_label = (
            "Bias (mm/day)"
        )

    elif metric_name == "RMSE":
        levels = np.arange(
            rmse_min,
            rmse_max + rmse_step,
            rmse_step
        )

        ticks = np.arange(
            rmse_min,
            rmse_max + 0.001,
            rmse_step
        )

        cmap = mpl.colormaps["YlOrRd"]

        norm = mpl.colors.BoundaryNorm(
            boundaries=levels,
            ncolors=cmap.N,
            extend="max"
        )

        extend = "max"

        colorbar_label = (
            "RMSE (mm/day)"
        )

    else:
        raise ValueError(
            f"Unsupported metric: {metric_name}"
        )

    fig = plt.figure(
        figsize=(
            4 * number_of_maps,
            12
        ),
        dpi=300
    )

    gs = GridSpec(
        nrows=1,
        ncols=number_of_maps,
        figure=fig,
        left=0.015,
        right=0.98,
        bottom=0.08,
        top=0.78,
        wspace=-0.4
    )

    axes = [
        fig.add_subplot(
            gs[0, index],
            projection=ccrs.PlateCarree()
        )
        for index in range(number_of_maps)
    ]

    image = None

    for index, (
        dataset_name,
        metric_da
    ) in enumerate(
        metric_maps.items()
    ):
        ax = axes[index]

        image = ax.imshow(
            metric_da.values,
            extent=[
                float(
                    metric_da["lon"].min()
                ),
                float(
                    metric_da["lon"].max()
                ),
                float(
                    metric_da["lat"].min()
                ),
                float(
                    metric_da["lat"].max()
                )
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
            0.65,
            0.89,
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

    colorbar_axis = fig.add_axes([
        0.99,
        0.18,
        0.016,
        0.50
    ])

    colorbar = fig.colorbar(
        image,
        cax=colorbar_axis,
        orientation="vertical",
        extend=extend,
        ticks=ticks
    )

    colorbar.set_label(
        colorbar_label,
        fontsize=COLORBAR_SIZE,
        fontweight="bold",
        labelpad=10
    )

    colorbar.set_ticks(
        ticks
    )

    colorbar.set_ticklabels([
        f"{value:.1f}"
        for value in ticks
    ])

    colorbar.ax.tick_params(
        labelsize=11,
        length=4,
        width=1
    )

    # Keep the main title visually empty, as in the original script.
    # Replace "" by the line below if you later want a title:
    # f"{season_name} {metric_name} relative to MSWEP (1979-2014)"
    fig.suptitle(
        "",
        fontsize=SUPTITLE_SIZE,
        fontweight="bold",
        y=0.96
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.02
    )

    print(
        f"Figure saved: {output_file}"
    )

    plt.close(fig)


# ==========================================================
# OPEN MSWEP REFERENCE
# ==========================================================
print("\n" + "=" * 80)
print("OPENING MSWEP REFERENCE")
print("=" * 80)

mswep = open_precipitation(
    mswep_file
)

print(
    "MSWEP shape:",
    mswep.shape
)

morocco_mask = create_morocco_mask(
    mswep["lat"],
    mswep["lon"]
)

mswep = mswep.where(
    morocco_mask
)

# Prepare seasonal MSWEP subsets once
mswep_seasons = {}

for season_name in SEASONS:
    mswep_seasons[season_name] = select_season(
        mswep,
        season_name
    )

    print(
        f"{season_name} MSWEP days:",
        mswep_seasons[season_name].sizes["time"]
    )

# ==========================================================
# STORAGE FOR ALL SEASONAL RESULTS
# ==========================================================
bias_maps_by_season = {
    season_name: {}
    for season_name in SEASONS
}

rmse_maps_by_season = {
    season_name: {}
    for season_name in SEASONS
}

summary_rows = []

# ==========================================================
# PROCESS EACH DATASET
# ==========================================================
for dataset_name, file_path in files.items():

    print("\n" + "=" * 80)
    print(f"PROCESSING {dataset_name}")
    print("=" * 80)

    dataset = open_precipitation(
        file_path
    )

    dataset = dataset.where(
        morocco_mask
    )

    for season_name in SEASONS:

        print("\n" + "-" * 80)
        print(
            f"{dataset_name} - SEASON {season_name}"
        )
        print("-" * 80)

        dataset_season = select_season(
            dataset,
            season_name
        )

        reference_season = mswep_seasons[
            season_name
        ]

        bias, rmse, valid_count = calculate_metrics(
            dataset_season,
            reference_season
        )

        print(
            f"Computing {season_name} Bias map..."
        )

        bias = bias.compute()

        print(
            f"Computing {season_name} RMSE map..."
        )

        rmse = rmse.compute()

        print(
            f"Maximum {season_name} RMSE:",
            float(rmse.max(skipna=True).values)
        )

        print(
            f"Computing {season_name} valid-day count..."
        )

        valid_count = valid_count.compute()

        bias = bias.where(
            morocco_mask
        )

        rmse = rmse.where(
            morocco_mask
        )

        valid_count = valid_count.where(
            morocco_mask
        )

        bias_maps_by_season[
            season_name
        ][dataset_name] = bias

        rmse_maps_by_season[
            season_name
        ][dataset_name] = rmse

        save_metric_dataset(
            dataset_name,
            season_name,
            bias,
            rmse,
            valid_count
        )

        bias_stats = spatial_statistics(
            bias
        )

        rmse_stats = spatial_statistics(
            rmse
        )

        valid_values = valid_count.values

        finite_valid_values = valid_values[
            np.isfinite(valid_values)
        ]

        if finite_valid_values.size > 0:
            mean_valid_days = float(
                np.nanmean(
                    finite_valid_values
                )
            )

            minimum_valid_days = float(
                np.nanmin(
                    finite_valid_values
                )
            )

            maximum_valid_days = float(
                np.nanmax(
                    finite_valid_values
                )
            )
        else:
            mean_valid_days = np.nan
            minimum_valid_days = np.nan
            maximum_valid_days = np.nan

        summary_rows.append({
            "Season": season_name,

            "Dataset": dataset_name,

            "Bias_min_mm_day": (
                bias_stats["minimum"]
            ),

            "Bias_mean_mm_day": (
                bias_stats["mean"]
            ),

            "Bias_max_mm_day": (
                bias_stats["maximum"]
            ),

            "RMSE_min_mm_day": (
                rmse_stats["minimum"]
            ),

            "RMSE_mean_mm_day": (
                rmse_stats["mean"]
            ),

            "RMSE_max_mm_day": (
                rmse_stats["maximum"]
            ),

            "Valid_pixels": (
                bias_stats["valid_pixels"]
            ),

            "Minimum_common_valid_days": (
                minimum_valid_days
            ),

            "Mean_common_valid_days": (
                mean_valid_days
            ),

            "Maximum_common_valid_days": (
                maximum_valid_days
            )
        })

        del dataset_season
        del bias
        del rmse
        del valid_count

    del dataset

# ==========================================================
# SAVE SEASONAL SUMMARY CSV
# ==========================================================
summary_df = pd.DataFrame(
    summary_rows
)

summary_csv = TABLE_DIR / "seasonal_bias_rmse_summary_vs_mswep.csv"

summary_df.to_csv(
    summary_csv,
    index=False
)

print("\n" + "=" * 80)
print("SEASONAL SUMMARY")
print("=" * 80)

print(
    summary_df.to_string(
        index=False
    )
)

print(
    f"\nSummary saved: {summary_csv}"
)

# ==========================================================
# SAVE ONE BIAS MAP AND ONE RMSE MAP PER SEASON
# ==========================================================
figure_files = []

for season_name in SEASONS:

    bias_figure = FIGURE_DIR / (
        f"bias_maps_vs_mswep_{season_name.lower()}_1979_2014.png"
    )

    plot_metric_maps(
        metric_maps=bias_maps_by_season[
            season_name
        ],
        metric_name="Bias",
        season_name=season_name,
        output_file=bias_figure
    )

    figure_files.append(
        bias_figure
    )

    rmse_figure = FIGURE_DIR / (
        f"rmse_maps_vs_mswep_{season_name.lower()}_1979_2014.png"
    )

    plot_metric_maps(
        metric_maps=rmse_maps_by_season[
            season_name
        ],
        metric_name="RMSE",
        season_name=season_name,
        output_file=rmse_figure
    )

    figure_files.append(
        rmse_figure
    )

# ==========================================================
# FINAL MESSAGE
# ==========================================================
print("\n" + "=" * 80)
print("COMPLETED SUCCESSFULLY")
print("=" * 80)

print(
    f"Figure folder: {FIGURE_DIR}"
)

print(
    f"Summary CSV: {summary_csv}"
)

print("\nSeasonal figures:")

for figure_file in figure_files:
    print(
        figure_file
    )
