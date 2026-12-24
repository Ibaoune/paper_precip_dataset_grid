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

from shapely.geometry import Point
from shapely.ops import unary_union

# ==========================================================
# PATHS
# ==========================================================
PROJECT_DIR = Path(__file__).resolve().parents[3]
RAW_BOUNDARY_DIR = PROJECT_DIR / "data" / "raw" / "boundaries"
REGRIDDED_DIR = PROJECT_DIR / "data" / "generated" / "regridded"
FIGURE_DIR = PROJECT_DIR / "outputs" / "figures" / "ensemble"
NETCDF_DIR = PROJECT_DIR / "outputs" / "netcdf" / "ensemble"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
NETCDF_DIR.mkdir(parents=True, exist_ok=True)

shapefile_path = RAW_BOUNDARY_DIR / "DA_12Region_Shapefiles" / "DA_REGIONS_12R.shp"


# ==========================================================
# DATASETS INCLUDED IN THE ENSEMBLE
# ==========================================================
files = {
    "RF": REGRIDDED_DIR / "rf_final_on_mswep.nc",

    "XGBoost": REGRIDDED_DIR / "xg_final_on_mswep.nc",

    "EM": REGRIDDED_DIR / "eobs_on_mswep.nc",

    "Kriging": REGRIDDED_DIR / "kriging_on_mswep.nc",

}

required_files = [shapefile_path, *files.values()]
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
    -18,
    0,
    20,
    38,
]

TIME_CHUNK = 365

# Minimum number of valid ensemble members required at a grid cell.
# Set this to len(files) if every reported cell must contain all members.
MIN_VALID_MEMBERS = 2

# Relative uncertainty is unstable when the ensemble mean
# is zero or extremely small. Adjust this threshold according
# to the precipitation units used in your files.
MIN_ENSEMBLE_MEAN = 0.1


# ==========================================================
# COLORBAR SETTINGS
# ==========================================================
# Adjust these ranges after inspecting the printed min/max values.

MEAN_SETTINGS = {
    "min_value": 0.0,
    "max_value": 3.0,
    "step_size": 0.2,
    "cmap": "BrBG",
    "extend": "max",
    "label": "mm/day",
    "output": (
        "ensemble_mean_precipitation_"
        "1979_2014.png"
    ),
}

SPREAD_SETTINGS = {
    "min_value": 0.0,
    "max_value": 1.0,
    "step_size": 0.1,
    "cmap": "OrRd",
    "extend": "max",
    "label": (
        "mm/day"
    ),
    "output": (
        "ensemble_spread_intermodel_"
        "1979_2014.png"
    ),
}

RELATIVE_UNCERTAINTY_SETTINGS = {
    "min_value": 0.0,
    "max_value": 40.0,
    "step_size": 5.0,
    "cmap": "magma",
    "extend": "max",
    "label": "Relative uncertainty (%)",
    "output": (
        "relative_uncertainty_"
        "1979_2014.png"
    ),
}


# ==========================================================
# FONT SETTINGS
# ==========================================================
FONT_SIZE = 16
TITLE_SIZE = 16
COLORBAR_SIZE = 18

mpl.rcParams.update({
    "font.size": FONT_SIZE,
    "axes.titlesize": TITLE_SIZE,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
})


# ==========================================================
# READ MOROCCO SHAPEFILE
# ==========================================================
regions_data = gpd.read_file(
    shapefile_path
)

if (
    regions_data.crs is not None
    and regions_data.crs.to_epsg() != 4326
):
    regions_data = regions_data.to_crs(
        epsg=4326
    )

morocco_boundary = regions_data.dissolve()

morocco_polygon = unary_union(
    regions_data.geometry
)


# ==========================================================
# DETECT COORDINATE NAMES
# ==========================================================
def detect_coord_names(ds):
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
            if name in ds.coords
            or name in ds.variables
        ),
        None,
    )

    lat_name = next(
        (
            name
            for name in lat_candidates
            if name in ds.coords
            or name in ds.variables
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
            for keyword in [
                "precip",
                "rain",
            ]
        ):
            return variable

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
# STANDARDIZE DATASET
# ==========================================================
def standardize_dataset(ds):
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
    if "time" not in ds.coords:
        raise ValueError(
            f"No time coordinate found in:\n{file_path}"
        )

    if not np.issubdtype(
        ds["time"].dtype,
        np.datetime64,
    ):
        converted_time = pd.to_datetime(
            ds["time"].values,
            errors="coerce",
        )

        valid_time = ~pd.isna(
            converted_time
        )

        ds = ds.isel(
            time=np.where(valid_time)[0]
        )

        ds = ds.assign_coords(
            time=converted_time[
                valid_time
            ].values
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

    if duplicated.any():
        print(
            f"Removing {duplicated.sum()} "
            f"duplicated dates from {file_path}"
        )

        ds = ds.isel(
            time=np.where(
                ~duplicated
            )[0]
        )

    return ds


# ==========================================================
# CLIP DATASET
# ==========================================================
def clip_dataset(ds):
    return ds.sel(
        lon=slice(
            extent[0],
            extent[1],
        ),
        lat=slice(
            extent[2],
            extent[3],
        ),
    )


# ==========================================================
# PREPARE SPATIAL FIELD
# ==========================================================
def prepare_spatial_field(da):
    da = da.squeeze(
        drop=True
    )

    extra_dimensions = [
        dimension
        for dimension in da.dims
        if dimension not in [
            "lat",
            "lon",
        ]
    ]

    for dimension in extra_dimensions:
        da = da.isel(
            {
                dimension: 0
            },
            drop=True,
        )

    return da.transpose(
        "lat",
        "lon",
    )


# ==========================================================
# MASK TO MOROCCO
# ==========================================================
def mask_to_morocco(da):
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
    ]).reshape(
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

    return da.where(
        mask_da
    )


# ==========================================================
# COMPUTE TEMPORAL MEAN OF ONE DATASET
# ==========================================================
def compute_dataset_mean(nc_file):
    """
    Compute the temporal mean precipitation field of one
    dataset over the selected period.

    The inter-dataset uncertainty is calculated later across
    these temporal-mean fields, not along the time dimension.
    """

    print(f"Opening: {nc_file}")

    ds = xr.open_dataset(
        nc_file,
        chunks={
            "time": TIME_CHUNK
        },
    )

    try:
        ds = standardize_dataset(
            ds
        )

        ds = standardize_time(
            ds,
            nc_file,
        )

        ds = clip_dataset(
            ds
        )

        variable = detect_precip_variable(
            ds
        )

        print(
            f"Detected precipitation variable: "
            f"{variable}"
        )

        da = ds[
            variable
        ]

        da = da.sel(
            time=slice(
                start_date,
                end_date,
            )
        )

        if da.sizes.get(
            "time",
            0,
        ) == 0:
            raise ValueError(
                f"No data between {start_date} "
                f"and {end_date} in:\n{nc_file}"
            )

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
                "Selecting first index of extra "
                f"dimension: {dimension}"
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

        da = da.where(
            np.isfinite(da)
        )

        # Optional precipitation QC
        da = da.where(
            da >= 0
        )

        temporal_mean = da.mean(
            dim="time",
            skipna=True,
        )

        temporal_mean = prepare_spatial_field(
            temporal_mean
        )

        temporal_mean = temporal_mean.compute()

        temporal_mean = mask_to_morocco(
            temporal_mean
        )

        temporal_mean.name = (
            "temporal_mean_precipitation"
        )

        temporal_mean.attrs = {
            "long_name": (
                "Mean precipitation over the "
                "selected period"
            ),
            "units": da.attrs.get(
                "units",
                "mm/day",
            ),
            "period": (
                f"{start_date} to {end_date}"
            ),
        }

        return temporal_mean

    finally:
        ds.close()


# ==========================================================
# PROCESS DATASETS
# ==========================================================
dataset_mean_fields = {}

for dataset_name, dataset_path in files.items():

    print("\n" + "=" * 80)
    print(f"Processing {dataset_name}")
    print("=" * 80)

    if not dataset_path.exists():
        print(
            "WARNING: File not found:\n"
            f"{dataset_path}"
        )
        continue

    try:
        dataset_mean_fields[
            dataset_name
        ] = compute_dataset_mean(
            dataset_path
        )

    except Exception as error:
        print(
            f"ERROR while processing "
            f"{dataset_name}:"
        )
        print(error)


if len(dataset_mean_fields) < 2:
    raise RuntimeError(
        "At least two gridded datasets are required "
        "to calculate inter-dataset uncertainty."
    )


# ==========================================================
# CHECK THAT ALL DATASETS USE THE SAME GRID
# ==========================================================
reference_name = next(
    iter(dataset_mean_fields)
)

reference_field = dataset_mean_fields[
    reference_name
]

for dataset_name, field in dataset_mean_fields.items():

    same_lat = np.array_equal(
        reference_field["lat"].values,
        field["lat"].values,
    )

    same_lon = np.array_equal(
        reference_field["lon"].values,
        field["lon"].values,
    )

    if not same_lat or not same_lon:
        raise ValueError(
            "\nThe datasets are not on exactly the same grid.\n"
            f"Reference dataset: {reference_name}\n"
            f"Different dataset: {dataset_name}\n\n"
            "Regrid every dataset to the same target grid "
            "before calculating the ensemble mean, spread "
            "and relative uncertainty."
        )


# ==========================================================
# CREATE MEMBER DIMENSION
# ==========================================================
member_names = list(
    dataset_mean_fields.keys()
)

ensemble_stack = xr.concat(
    [
        dataset_mean_fields[name]
        for name in member_names
    ],
    dim=xr.IndexVariable(
        "member",
        member_names,
    ),
)

# Number of valid datasets available at each grid cell
valid_member_count = ensemble_stack.count(
    dim="member"
)

# Apply the configured valid-member requirement
valid_ensemble_mask = (
    valid_member_count >= MIN_VALID_MEMBERS
)


# ==========================================================
# 1. ENSEMBLE MEAN: BEST ESTIMATE
# ==========================================================
ensemble_mean = ensemble_stack.mean(
    dim="member",
    skipna=True,
)

ensemble_mean = ensemble_mean.where(
    valid_ensemble_mask
)

ensemble_mean.name = "ensemble_mean"

ensemble_mean.attrs = {
    "long_name": (
        "Multi-dataset ensemble mean precipitation"
    ),
    "definition": (
        "Arithmetic mean across the temporal-mean "
        "precipitation fields of all datasets"
    ),
    "units": reference_field.attrs.get(
        "units",
        "mm/day",
    ),
    "period": (
        f"{start_date} to {end_date}"
    ),
    "number_of_members": len(
        member_names
    ),
}


# ==========================================================
# 2. INTER-DATASET ENSEMBLE SPREAD
# ==========================================================
# ddof=0 treats the included datasets as the complete
# ensemble population. Use ddof=1 for sample standard
# deviation if that is scientifically intended.
ensemble_spread = ensemble_stack.std(
    dim="member",
    skipna=True,
    ddof=0,
)

ensemble_spread = ensemble_spread.where(
    valid_ensemble_mask
)

ensemble_spread.name = (
    "intermodel_ensemble_spread"
)

ensemble_spread.attrs = {
    "long_name": (
        "Inter-dataset ensemble spread"
    ),
    "definition": (
        "Population standard deviation across "
        "dataset temporal-mean precipitation fields"
    ),
    "units": reference_field.attrs.get(
        "units",
        "mm/day",
    ),
    "period": (
        f"{start_date} to {end_date}"
    ),
    "ddof": 0,
}


# ==========================================================
# 3. RELATIVE UNCERTAINTY
# ==========================================================
relative_uncertainty = (
    100.0
    * ensemble_spread
    / ensemble_mean
)

relative_uncertainty = relative_uncertainty.where(
    ensemble_mean >= MIN_ENSEMBLE_MEAN
)

relative_uncertainty = relative_uncertainty.where(
    np.isfinite(
        relative_uncertainty
    )
)

relative_uncertainty = relative_uncertainty.where(
    valid_ensemble_mask
)

relative_uncertainty.name = (
    "relative_uncertainty"
)

relative_uncertainty.attrs = {
    "long_name": (
        "Relative inter-dataset uncertainty"
    ),
    "definition": (
        "100 multiplied by inter-dataset ensemble "
        "spread divided by ensemble mean"
    ),
    "units": "%",
    "period": (
        f"{start_date} to {end_date}"
    ),
    "minimum_mean_threshold": (
        MIN_ENSEMBLE_MEAN
    ),
}


# ==========================================================
# PRINT FIELD STATISTICS
# ==========================================================
def print_field_statistics(
    field,
    field_name,
):
    values = field.values[
        np.isfinite(
            field.values
        )
    ]

    if values.size == 0:
        print(
            f"{field_name}: no valid values"
        )
        return

    print("\n" + "-" * 70)
    print(field_name)
    print(
        f"Minimum: {np.nanmin(values):.4f}"
    )
    print(
        f"Mean:    {np.nanmean(values):.4f}"
    )
    print(
        f"Maximum: {np.nanmax(values):.4f}"
    )


print_field_statistics(
    ensemble_mean,
    "Ensemble mean",
)

print_field_statistics(
    ensemble_spread,
    "Inter-dataset ensemble spread",
)

print_field_statistics(
    relative_uncertainty,
    "Relative uncertainty (%)",
)


# ==========================================================
# SAVE RESULTS TO NETCDF
# ==========================================================
output_dataset = xr.Dataset({
    "ensemble_mean": ensemble_mean,
    "ensemble_spread": ensemble_spread,
    "relative_uncertainty": relative_uncertainty,
    "valid_member_count": valid_member_count,
})

output_dataset.attrs = {
    "title": (
        "Multi-dataset precipitation ensemble "
        "statistics"
    ),
    "period": (
        f"{start_date} to {end_date}"
    ),
    "members": ", ".join(
        member_names
    ),
    "minimum_valid_members": MIN_VALID_MEMBERS,
}

output_netcdf = (
    NETCDF_DIR
    / "precipitation_ensemble_statistics_1979_2014.nc"
)

output_dataset.to_netcdf(
    output_netcdf
)

print(
    f"\nNetCDF saved as: {output_netcdf}"
)


# ==========================================================
# CREATE ONE FIGURE WITH THE THREE ENSEMBLE MAPS
# ==========================================================
def create_cmap_and_norm(settings):
    min_value = settings["min_value"]
    max_value = settings["max_value"]
    step_size = settings["step_size"]

    bounds = np.arange(
        min_value,
        max_value + step_size,
        step_size,
    )

    cmap = mpl.colormaps[
        settings["cmap"]
    ]

    norm = mpl.colors.BoundaryNorm(
        boundaries=bounds,
        ncolors=cmap.N,
        extend=settings["extend"],
    )

    return cmap, norm, bounds


plot_configuration = [
    {
        "field": ensemble_mean,
        "title": (
            "a) Ensemble mean precipitation"
        ),
        "settings": MEAN_SETTINGS,
    },
    {
        "field": ensemble_spread,
        "title": (
            "b) Inter-dataset ensemble spread"
            r"($\sigma_{\mathrm{intermodel}}$)"
        ),
        "settings": SPREAD_SETTINGS,
    },
    {
        "field": relative_uncertainty,
        "title": "c) Relative uncertainty (%)",
        "settings": RELATIVE_UNCERTAINTY_SETTINGS,
    },
]


fig, axs = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(18, 9),
    dpi=300,
    subplot_kw={
        "projection": ccrs.PlateCarree()
    },
    constrained_layout=False,
)

images = []
all_bounds = []

for ax, configuration in zip(
    axs,
    plot_configuration,
):
    field = configuration["field"]
    title = configuration["title"]
    settings = configuration["settings"]

    cmap, norm, bounds = create_cmap_and_norm(
        settings
    )

    image = ax.imshow(
        field.values,
        extent=[
            float(field.lon.min()),
            float(field.lon.max()),
            float(field.lat.min()),
            float(field.lat.max()),
        ],
        origin="lower",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        transform=ccrs.PlateCarree(),
        zorder=1,
    )

    morocco_boundary.boundary.plot(
        ax=ax,
        edgecolor="black",
        linewidth=1.1,
        zorder=4,
    )

    ax.set_extent(
        extent,
        crs=ccrs.PlateCarree(),
    )

    ax.set_axis_off()
    ax.set_anchor("C")
    ax.set_aspect("auto")


    ax.set_title(
        title,
        fontsize=TITLE_SIZE,
        fontweight="bold",
        pad=10,
    )

    images.append(image)
    all_bounds.append(bounds)

# ==========================================================
# ONE HORIZONTAL COLORBAR BELOW EACH PANEL
# ==========================================================
for ax, image, configuration, bounds in zip(
    axs,
    images,
    plot_configuration,
    all_bounds,
):
    settings = configuration["settings"]

    colorbar = fig.colorbar(
        image,
        ax=ax,
        orientation="horizontal",
        fraction=0.025,
        pad=0.015,
        aspect=28,
        extend=settings["extend"],
        ticks=bounds,
        boundaries=bounds,
        spacing="uniform",
    )

    colorbar.set_label(
        settings["label"],
        fontsize=COLORBAR_SIZE,
        fontweight="bold",
        labelpad=8,
    )

    colorbar.ax.tick_params(
        labelsize=12,
        length=4,
        width=1,
        rotation=45,
    )


fig.suptitle(
    (
        " "
        f""
    ),
    fontsize=22,
    fontweight="bold",
    y=0.96,
)

plt.subplots_adjust(
    left=0.02,
    right=0.98,
    bottom=0.12,
    top=0.88,
    wspace=-0.01,
)

output_figure = (
    FIGURE_DIR
    / "ensemble_mean_spread_relative_uncertainty_1979_2014.png"
)

plt.savefig(
    output_figure,
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.05,
)

print(
    f"Combined figure saved as: "
    f"{output_figure}"
)

plt.show()
