from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import rasterio
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rasterio.warp import transform


# ==========================================================
# FILES
# ==========================================================
PROJECT_DIR = Path(__file__).resolve().parents[3]
RAW_GRIDDED_DIR = PROJECT_DIR / "data" / "generated" / "interpolation_output"
REFERENCE_DIR = PROJECT_DIR / "data" / "raw" / "reference"
RAW_ELEVATION_DIR = PROJECT_DIR / "data" / "raw" / "elevation"
PROCESSED_STATION_DIR = PROJECT_DIR / "data" / "intermediate" / "stations"
FIGURE_DIR = PROJECT_DIR / "outputs" / "figures" / "evaluation"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

dem_file = RAW_ELEVATION_DIR / "elevation.tif"
station_file = PROCESSED_STATION_DIR / "ABH_cleaned_no_bad_months.csv"
output_file = FIGURE_DIR / "annual_cycle_stations_1979_2014.png"

dataset_files = {
    "ERA5": REFERENCE_DIR / "era5_1979_2014.nc",
    "RF": RAW_GRIDDED_DIR / "rf_final.nc",
    "XGBoost": RAW_GRIDDED_DIR / "xg_final.nc",
    "MSWEP": REFERENCE_DIR / "mswep_1979_2020.nc",
    "Kriging": RAW_GRIDDED_DIR / "kriging.nc",
    "EM": RAW_GRIDDED_DIR / "eobs.nc",
    "E-OBS": REFERENCE_DIR / "rr_ens_mean_0.1deg_reg_v31.0e_1979_2014_Morocco.nc",
}

required_files = [dem_file, station_file, *dataset_files.values()]
missing_files = [path for path in required_files if not path.exists()]
if missing_files:
    missing_text = "\n".join(f"  - {path}" for path in missing_files)
    raise FileNotFoundError(f"Required input files are missing:\n{missing_text}")


# ==========================================================
# EVALUATION PERIOD
# ==========================================================
START_DATE = "1979-01-01"
END_DATE = "2014-12-31"

START_YEAR = pd.Timestamp(START_DATE).year
END_YEAR = pd.Timestamp(END_DATE).year


# ==========================================================
# LOAD GRIDDED DATASETS
# ==========================================================
ds_ERA5 = xr.open_dataset(
    dataset_files["ERA5"]
)

RFSI = xr.open_dataset(dataset_files["RF"])

xgb_ds = xr.open_dataset(dataset_files["XGBoost"])

mswp = xr.open_dataset(dataset_files["MSWEP"])
print(mswp["precipitation"].max())

krige = xr.open_dataset(dataset_files["Kriging"])

e_obs = xr.open_dataset(dataset_files["EM"])

eobs_org = xr.open_dataset(dataset_files["E-OBS"])


# ==========================================================
# LOAD IN-SITU OBSERVATIONS
# ==========================================================
df = pd.read_csv(
    station_file
)

df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)


# Evaluation period
df = df[
    (df["Date"] >= START_DATE) &
    (df["Date"] <= END_DATE)
].copy()

# Remove duplicated observations
df = df.drop_duplicates(
    subset=[
        "Latitude",
        "Longitude",
        "Date"
    ],
    keep="first"
).copy()


# ==========================================================
# ADD ALTITUDE FROM ELEVATION.TIF
# ==========================================================
station_coordinates = (
    df[["Station", "Longitude", "Latitude"]]
    .drop_duplicates(subset=["Station"])
    .reset_index(drop=True)
)

with rasterio.open(
    dem_file
) as dem:

    print("DEM CRS:", dem.crs)
    print("DEM bounds:", dem.bounds)
    print("DEM resolution:", dem.res)

    station_lons = station_coordinates[
        "Longitude"
    ].to_numpy()

    station_lats = station_coordinates[
        "Latitude"
    ].to_numpy()

    # Transform station coordinates if DEM is not EPSG:4326
    if (
        dem.crs is not None and
        dem.crs.to_string() != "EPSG:4326"
    ):

        transformed_x, transformed_y = transform(
            src_crs="EPSG:4326",
            dst_crs=dem.crs,
            xs=station_lons.tolist(),
            ys=station_lats.tolist()
        )

    else:

        transformed_x = station_lons
        transformed_y = station_lats

    station_coordinates["DEM_X"] = transformed_x
    station_coordinates["DEM_Y"] = transformed_y

    sampled_values = list(
        dem.sample(
            zip(
                station_coordinates["DEM_X"],
                station_coordinates["DEM_Y"]
            ),
            indexes=1,
            masked=True
        )
    )

    altitudes = []

    for sampled_value in sampled_values:

        value = sampled_value[0]

        if np.ma.is_masked(
            value
        ):

            altitudes.append(
                np.nan
            )

        elif not np.isfinite(
            value
        ):

            altitudes.append(
                np.nan
            )

        elif (
            dem.nodata is not None and
            np.isclose(
                float(value),
                float(dem.nodata)
            )
        ):

            altitudes.append(
                np.nan
            )

        else:

            altitudes.append(
                float(value)
            )

    station_coordinates[
        "Altitude"
    ] = altitudes


station_coordinates = station_coordinates[
    [
        "Station",
        "Longitude",
        "Latitude",
        "Altitude"
    ]
].copy()


# Merge altitude with daily station observations
df = df.merge(
    station_coordinates[
        [
            "Station",
            "Altitude"
        ]
    ],
    on="Station",
    how="left"
)


# Display extracted elevations
print(
    "\nExtracted station altitudes:"
)

print(
    station_coordinates[
        [
            "Station",
            "Longitude",
            "Latitude",
            "Altitude"
        ]
    ]
    .sort_values(
        "Station"
    )
    .to_string(
        index=False
    )
)


# ==========================================================
# STATIONS OF INTEREST
# ==========================================================
stations_of_interest = [
    "LARRACHE DPE",
    "SIDI MOKHEFI",
    "AFGHAL",
    "TAGHZOUTE",
    "NOUASSER",
    "MARRAKECH1",
    "AGADIR-MASSIRA",
    "GUELMIM",
    "OUJDA HAMRI",
    "BOUARFA"
]


station_data = df[
    df["Station"].isin(
        stations_of_interest
    )
].copy()

station_data[
    "Month"
] = station_data[
    "Date"
].dt.month


# ==========================================================
# CHECK STATIONS
# ==========================================================
available_stations = set(
    station_data[
        "Station"
    ].unique()
)

missing_stations = [
    station
    for station in stations_of_interest
    if station not in available_stations
]

if missing_stations:

    print(
        "\nWarning: these stations were not found:",
        missing_stations
    )


# ==========================================================
# METRICS
# ==========================================================
def calculate_rmse(
    obs,
    sim
):
    """
    Calculate RMSE using finite paired values.
    """

    obs = np.asarray(
        obs,
        dtype=float
    )

    sim = np.asarray(
        sim,
        dtype=float
    )

    valid = (
        np.isfinite(obs) &
        np.isfinite(sim)
    )

    if valid.sum() == 0:

        return np.nan

    return np.sqrt(
        np.mean(
            (
                sim[valid] -
                obs[valid]
            ) ** 2
        )
    )


def calculate_bias(
    obs,
    sim
):
    """
    Calculate mean bias as simulation minus observation.
    """

    obs = np.asarray(
        obs,
        dtype=float
    )

    sim = np.asarray(
        sim,
        dtype=float
    )

    valid = (
        np.isfinite(obs) &
        np.isfinite(sim)
    )

    if valid.sum() == 0:

        return np.nan

    return np.mean(
        sim[valid] -
        obs[valid]
    )


# ==========================================================
# OBSERVATION UNCERTAINTY
# ==========================================================
def calculate_monthly_observation_uncertainty(
    daily_dataframe,
    confidence_factor=1.96
):
    """
    Calculate the climatological monthly mean and its
    95% confidence interval from annual monthly means.

    For every year and calendar month:
        1. Calculate mean daily precipitation.
        2. Calculate the multi-year monthly mean.
        3. Calculate the interannual standard deviation.
        4. Calculate the standard error.
        5. Calculate the 95% confidence interval.

    Parameters
    ----------
    daily_dataframe : pandas.DataFrame
        Must contain Date and Precipitation columns.

    confidence_factor : float
        1.96 gives an approximate 95% confidence interval.

    Returns
    -------
    monthly_mean : numpy.ndarray
        Climatological monthly mean, January to December.

    lower_bound : numpy.ndarray
        Lower confidence limit.

    upper_bound : numpy.ndarray
        Upper confidence limit.

    number_of_years : numpy.ndarray
        Number of available annual monthly means.
    """

    data = daily_dataframe[
        [
            "Date",
            "Precipitation"
        ]
    ].copy()

    data["Year"] = data[
        "Date"
    ].dt.year

    data["Month"] = data[
        "Date"
    ].dt.month

    annual_monthly_means = (
        data
        .groupby(
            [
                "Year",
                "Month"
            ]
        )[
            "Precipitation"
        ]
        .mean()
        .reset_index()
    )

    monthly_mean = (
        annual_monthly_means
        .groupby(
            "Month"
        )[
            "Precipitation"
        ]
        .mean()
        .reindex(
            np.arange(
                1,
                13
            )
        )
    )

    monthly_std = (
        annual_monthly_means
        .groupby(
            "Month"
        )[
            "Precipitation"
        ]
        .std(
            ddof=1
        )
        .reindex(
            np.arange(
                1,
                13
            )
        )
    )

    number_of_years = (
        annual_monthly_means
        .groupby(
            "Month"
        )[
            "Precipitation"
        ]
        .count()
        .reindex(
            np.arange(
                1,
                13
            ),
            fill_value=0
        )
    )

    standard_error = (
        monthly_std /
        np.sqrt(
            number_of_years.replace(
                0,
                np.nan
            )
        )
    )

    confidence_interval = (
        confidence_factor *
        standard_error
    )

    lower_bound = (
        monthly_mean -
        confidence_interval
    ).clip(
        lower=0
    )

    upper_bound = (
        monthly_mean +
        confidence_interval
    )

    return (
        monthly_mean.to_numpy(
            dtype=float
        ),
        lower_bound.to_numpy(
            dtype=float
        ),
        upper_bound.to_numpy(
            dtype=float
        ),
        number_of_years.to_numpy(
            dtype=float
        )
    )


# ==========================================================
# CONVERT TIME COORDINATE TO DATETIME64
# ==========================================================
def ensure_datetime_time(
    data_array,
    dataset_name="dataset"
):
    """
    Convert and reassign the xarray time coordinate as
    datetime64[ns].

    This is necessary for groupby('time.month').
    """

    if "time" not in data_array.coords:

        raise ValueError(
            f"{dataset_name} does not contain a time coordinate."
        )

    original_time = data_array[
        "time"
    ].values

    converted_time = pd.to_datetime(
        original_time,
        errors="coerce"
    )

    valid_time_mask = ~pd.isna(
        converted_time
    )

    number_invalid = np.sum(
        ~valid_time_mask
    )

    if number_invalid > 0:

        print(
            f"Warning: {number_invalid} invalid time values "
            f"were removed from {dataset_name}."
        )

        valid_indices = np.where(
            valid_time_mask
        )[0]

        data_array = data_array.isel(
            time=valid_indices
        )

        converted_time = converted_time[
            valid_time_mask
        ]

    if len(converted_time) == 0:

        return data_array.assign_coords(
            time=(
                "time",
                np.array(
                    [],
                    dtype="datetime64[ns]"
                )
            )
        )

    converted_values = np.asarray(
        converted_time,
        dtype="datetime64[ns]"
    )

    data_array = data_array.assign_coords(
        time=(
            "time",
            converted_values
        )
    )

    data_array = data_array.sortby(
        "time"
    )

    return data_array


# ==========================================================
# FILTER GRIDDED DATA BY AVAILABLE STATION DATES
# ==========================================================
def filter_by_dates(
    data_array,
    valid_dates,
    latitude,
    longitude,
    lat_name="latitude",
    lon_name="longitude",
    dataset_name="dataset"
):
    """
    Select the nearest grid point and retain only timestamps
    whose calendar dates are available in the station data.
    """

    # Select nearest grid point
    point_data = data_array.sel(
        {
            lat_name: latitude,
            lon_name: longitude
        },
        method="nearest"
    )

    # Convert and reassign time coordinate
    point_data = ensure_datetime_time(
        point_data,
        dataset_name=dataset_name
    )

    if point_data.sizes.get(
        "time",
        0
    ) == 0:

        print(
            f"Warning: {dataset_name} contains no valid dates "
            f"at lat={latitude:.4f}, lon={longitude:.4f}."
        )

        return point_data

    # Normalize station dates
    observation_dates = pd.DatetimeIndex(
        pd.to_datetime(
            valid_dates,
            errors="coerce"
        )
    )

    observation_dates = observation_dates[
        ~observation_dates.isna()
    ].normalize().unique()

    # Normalize dataset dates only for date comparison
    dataset_dates = pd.DatetimeIndex(
        point_data[
            "time"
        ].values
    ).normalize()

    time_mask = dataset_dates.isin(
        observation_dates
    )

    selected_indices = np.where(
        time_mask
    )[0]

    if selected_indices.size == 0:

        print(
            f"Warning: no common dates found for {dataset_name} "
            f"at lat={latitude:.4f}, lon={longitude:.4f}."
        )

    filtered_data = point_data.isel(
        time=selected_indices
    )

    return filtered_data


# ==========================================================
# MONTHLY CLIMATOLOGICAL MEAN
# ==========================================================
def monthly_mean(
    data_array,
    dataset_name="dataset"
):
    """
    Calculate the climatological monthly mean and return
    exactly 12 values.
    """

    if data_array.sizes.get(
        "time",
        0
    ) == 0:

        return np.full(
            12,
            np.nan,
            dtype=float
        )

    # Ensure xarray itself has a datetime time coordinate
    data_array = ensure_datetime_time(
        data_array,
        dataset_name=dataset_name
    )

    if data_array.sizes.get(
        "time",
        0
    ) == 0:

        return np.full(
            12,
            np.nan,
            dtype=float
        )

    result = (
        data_array
        .groupby(
            "time.month"
        )
        .mean(
            dim="time",
            skipna=True
        )
        .reindex(
            month=np.arange(
                1,
                13
            )
        )
    )

    values = np.asarray(
        result.values,
        dtype=float
    )

    values = np.squeeze(
        values
    )

    if values.ndim != 1:

        raise ValueError(
            f"The monthly result for {dataset_name} is not "
            f"one-dimensional. Shape obtained: {values.shape}"
        )

    if values.size != 12:

        output = np.full(
            12,
            np.nan,
            dtype=float
        )

        output[
            :min(
                12,
                values.size
            )
        ] = values[
            :min(
                12,
                values.size
            )
        ]

        return output

    return values


# ==========================================================
# FIGURE
# ==========================================================
fig, axs = plt.subplots(
    nrows=5,
    ncols=2,
    figsize=(
       16,
       25
    ),
    sharex=True,
    dpi=400
)

axs = np.asarray(
    axs
).reshape(
    5,
    2
)

months = np.arange(
    1,
    13
)

month_labels = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec"
]


# ==========================================================
# LOOP OVER STATIONS
# ==========================================================
for idx, station in enumerate(
    stations_of_interest
):

    row = idx // 2
    col = idx % 2

    ax = axs[
        row,
        col
    ]

    station_rows = station_data[
        station_data[
            "Station"
        ] == station
    ].copy()

    if station_rows.empty:

        print(
            f"Skipping {station}: no observations found."
        )

        ax.set_axis_off()

        continue

    station_info = station_rows.iloc[
        0
    ]

    station_lon = float(
        station_info[
            "Longitude"
        ]
    )

    station_lat = float(
        station_info[
            "Latitude"
        ]
    )

    if pd.notna(
        station_info[
            "Altitude"
        ]
    ):

        station_alt = float(
            station_info[
                "Altitude"
            ]
        )

    else:

        station_alt = np.nan

    print(
        f"\nProcessing {station}: "
        f"longitude={station_lon:.4f}, "
        f"latitude={station_lat:.4f}, "
        f"altitude={station_alt}"
    )


    # ======================================================
    # IN-SITU DATA
    # ======================================================
    in_situ_daily = station_rows[
        (
            station_rows[
                "Date"
            ] >= START_DATE
        ) &
        (
            station_rows[
                "Date"
            ] <= END_DATE
        )
    ][
        [
            "Date",
            "Precipitation"
        ]
    ].dropna().copy()

    if in_situ_daily.empty:

        print(
            f"Skipping {station}: no valid daily observations."
        )

        ax.set_axis_off()

        continue

    in_situ_daily[
        "Year"
    ] = in_situ_daily[
        "Date"
    ].dt.year

    in_situ_daily[
        "Month"
    ] = in_situ_daily[
        "Date"
    ].dt.month


    # ======================================================
    # PERCENTAGE OF AVAILABLE YEARS FOR EACH MONTH
    # ======================================================
    n_years = (
        END_YEAR -
        START_YEAR +
        1
    )

    available_counts = (
        in_situ_daily
        .groupby(
            "Month"
        )[
            "Year"
        ]
        .nunique()
        .reindex(
            np.arange(
                1,
                13
            ),
            fill_value=0
        )
    )

    existing_percent = (
        100.0 *
        available_counts /
        n_years
    ).to_numpy()


    # ======================================================
    # VALID OBSERVATION DATES
    # ======================================================
    valid_dates = pd.DatetimeIndex(
        in_situ_daily[
            "Date"
        ]
    ).normalize().unique()


    # ======================================================
    # FILTER GRIDDED DATASETS
    # ======================================================
    era_filtered = filter_by_dates(
        data_array=ds_ERA5[
            "tp"
        ],
        valid_dates=valid_dates,
        latitude=station_lat,
        longitude=station_lon,
        lat_name="latitude",
        lon_name="longitude",
        dataset_name="ERA5"
    )

    rf_filtered = filter_by_dates(
        data_array=RFSI[
            "precip"
        ],
        valid_dates=valid_dates,
        latitude=station_lat,
        longitude=station_lon,
        lat_name="lat",
        lon_name="lon",
        dataset_name="RF"
    )

    xgb_filtered = filter_by_dates(
        data_array=xgb_ds[
            "precip"
        ],
        valid_dates=valid_dates,
        latitude=station_lat,
        longitude=station_lon,
        lat_name="lat",
        lon_name="lon",
        dataset_name="XGBoost"
    )

    mswp_filtered = filter_by_dates(
        data_array=mswp[
            "precipitation"
        ],
        valid_dates=valid_dates,
        latitude=station_lat,
        longitude=station_lon,
        lat_name="lat",
        lon_name="lon",
        dataset_name="MSWEP"
    )

    krige_filtered = filter_by_dates(
        data_array=krige[
            "interpolated_values"
        ],
        valid_dates=valid_dates,
        latitude=station_lat,
        longitude=station_lon,
        lat_name="lat",
        lon_name="lon",
        dataset_name="Kriging"
    )

    eobs_filtered = filter_by_dates(
        data_array=e_obs[
            "precip"
        ],
        valid_dates=valid_dates,
        latitude=station_lat,
        longitude=station_lon,
        lat_name="lat",
        lon_name="lon",
        dataset_name="EM"
    )

    eobs1_filtered = filter_by_dates(
        data_array=eobs_org[
            "rr"
        ],
        valid_dates=valid_dates,
        latitude=station_lat,
        longitude=station_lon,
        lat_name="latitude",
        lon_name="longitude",
        dataset_name="E-OBS"
    )


    # ======================================================
    # CASABLANCA SPECIAL CASE
    # ======================================================
    if station == "CASABLANCA":

        lat_casa_rf = 33.6
        lon_casa_rf = -7.6

        rf_filtered = filter_by_dates(
            data_array=RFSI[
                "precip"
            ],
            valid_dates=valid_dates,
            latitude=lat_casa_rf,
            longitude=lon_casa_rf,
            lat_name="lat",
            lon_name="lon",
            dataset_name="RF Casablanca"
        )


    # ======================================================
    # MONTHLY CLIMATOLOGICAL MEANS
    # ======================================================
    monthly_precip_era = monthly_mean(
        era_filtered,
        dataset_name="ERA5"
    )

    monthly_precip_rf = monthly_mean(
        rf_filtered,
        dataset_name="RF"
    )

    monthly_precip_xgb = monthly_mean(
        xgb_filtered,
        dataset_name="XGBoost"
    )

    monthly_precip_mswp = monthly_mean(
        mswp_filtered,
        dataset_name="MSWEP"
    )

    monthly_precip_krige = monthly_mean(
        krige_filtered,
        dataset_name="Kriging"
    )

    monthly_precip_eobs = monthly_mean(
        eobs_filtered,
        dataset_name="EM"
    )

    monthly_precip_eobs1 = monthly_mean(
        eobs1_filtered,
        dataset_name="E-OBS"
    )


    # ======================================================
    # IN-SITU MONTHLY CLIMATOLOGY AND UNCERTAINTY
    # ======================================================
    (
        in_situ,
        in_situ_lower,
        in_situ_upper,
        uncertainty_year_counts
    ) = calculate_monthly_observation_uncertainty(
        daily_dataframe=in_situ_daily,
        confidence_factor=1.96
    )


    # ======================================================
    # METRICS
    # ======================================================
    rmse_era = calculate_rmse(
        in_situ,
        monthly_precip_era
    )

    bias_era = calculate_bias(
        in_situ,
        monthly_precip_era
    )

    rmse_rf = calculate_rmse(
        in_situ,
        monthly_precip_rf
    )

    bias_rf = calculate_bias(
        in_situ,
        monthly_precip_rf
    )

    rmse_xgb = calculate_rmse(
        in_situ,
        monthly_precip_xgb
    )

    bias_xgb = calculate_bias(
        in_situ,
        monthly_precip_xgb
    )

    rmse_mswp = calculate_rmse(
        in_situ,
        monthly_precip_mswp
    )

    bias_mswp = calculate_bias(
        in_situ,
        monthly_precip_mswp
    )

    rmse_krige = calculate_rmse(
        in_situ,
        monthly_precip_krige
    )

    bias_krige = calculate_bias(
        in_situ,
        monthly_precip_krige
    )

    rmse_eobs = calculate_rmse(
        in_situ,
        monthly_precip_eobs
    )

    bias_eobs = calculate_bias(
        in_situ,
        monthly_precip_eobs
    )

    rmse_eobs1 = calculate_rmse(
        in_situ,
        monthly_precip_eobs1
    )

    bias_eobs1 = calculate_bias(
        in_situ,
        monthly_precip_eobs1
    )


    # ======================================================
    # PLOT MONTHLY CYCLES
    # ======================================================
    ax.plot(
        months,
        monthly_precip_era,
        label="ERA5",
        color="dimgray",
        marker="o"
    )

    ax.plot(
        months,
        monthly_precip_rf,
        label="RF",
        color="darkred",
        marker="o"
    )

    ax.plot(
        months,
        monthly_precip_xgb,
        label="XGBoost",
        color="#ff7f0e",
        marker="o"
    )

    ax.plot(
        months,
        monthly_precip_mswp,
        label="MSWEP",
        color=(
            150 / 255,
            150 / 255,
            150 / 255
        ),
        marker="o"
    )

    ax.plot(
        months,
        monthly_precip_krige,
        label="Kriging",
        color="#2ca02c",
        marker="o"
    )

    ax.plot(
        months,
        monthly_precip_eobs,
        label="EM",
        color="#9467bd",
        marker="o"
    )

    ax.plot(
        months,
        monthly_precip_eobs1,
        label="E-OBS",
        color="#1f77b4",
        marker="o"
    )

    # ------------------------------------------------------
    # OBSERVATIONAL UNCERTAINTY BAND
    # ------------------------------------------------------
    ax.fill_between(
        months,
        in_situ_lower,
        in_situ_upper,
        color="black",
        alpha=0.15,
        linewidth=0,
        label="In-Situ 95% CI",
        zorder=1
    )

    ax.plot(
        months,
        in_situ,
        label="In-Situ",
        color="black",
        linestyle="--",
        marker="o",
        linewidth=2,
        zorder=5
    )


    # ======================================================
    # TITLE WITH ALTITUDE
    # ======================================================
    if np.isfinite(
        station_alt
    ):

        ax.set_title(
            f"{station} ({station_alt:.0f} m)",
            fontsize=12,
            fontweight="bold"
        )

    else:

        ax.set_title(
            f"{station} (altitude unavailable)",
            fontsize=11,
            fontweight="bold"
        )


    # ======================================================
    # AXIS FORMATTING
    # ======================================================
    ax.set_ylabel(
        "Precipitation (mm/day)",
        fontsize=10,
        fontweight="bold"
    )

    ax.set_xlabel(
        "Month"
    )

    ax.set_xticks(
        months
    )

    ax.set_xticklabels(
        month_labels,
        rotation=25,
        ha="right",
        rotation_mode="anchor"
    )

    ax.tick_params(
        axis="x",
        labelbottom=True
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.7
    )


    # ======================================================
    # AVAILABLE-DATA PERCENTAGES
    # ======================================================
    for month_index in range(
        12
    ):

        ax.text(
            month_index + 1,
            -0.45,
            f"{existing_percent[month_index]:.0f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            color="brown",
            fontweight="bold"
        )


    # ======================================================
    # RMSE AND BIAS TEXT
    # ======================================================
    x_positions = [
        0.02,
        0.16,
        0.29,
        0.42,
        0.56,
        0.70,
        0.85
    ]

    metric_names = [
        "RF",
        "XGBoost",
        "EM",
        "Kriging",
        "E-OBS",
        "ERA5",
        "MSWEP"
    ]

    metric_values = [
        (
            rmse_era,
            bias_era
        ),
        (
            rmse_krige,
            bias_krige
        ),
        (
            rmse_eobs,
            bias_eobs
        ),
        (
            rmse_eobs1,
            bias_eobs1
        ),
        (
            rmse_xgb,
            bias_xgb
        ),
        (
            rmse_rf,
            bias_rf
        ),
        (
            rmse_mswp,
            bias_mswp
        )
    ]

    metric_colors = [
        "darkred",
        "#ff7f0e",
        "#9467bd",
        "#2ca02c",
        "#1f77b4",
        "dimgray",
        (
            150 / 255,
            150 / 255,
            150 / 255
        )
    ]
   
    for metric_index, metric_name in enumerate(
        metric_names
    ):

        metric_rmse = metric_values[
            metric_index
        ][0]

        metric_bias = metric_values[
            metric_index
        ][1]

        ax.text(
            x_positions[
                metric_index
            ],
            -0.30,
            (
                f"{metric_name}:\n"
                f"RMSE={metric_rmse:.2f}\n"
                f"Bias={metric_bias:.2f}"
            ),
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            color=metric_colors[
                metric_index
            ],
            ha="left",
            va="top",
            clip_on=False
        )


# ==========================================================
# UNIFY Y-AXIS BY ROW
# ==========================================================
line_ymax = [
    5,
    9,
    3,
    2,
    2
]

n_rows, n_cols = axs.shape
n_stations = len(
    stations_of_interest
)

for row_index in range(
    n_rows
):

    start_index = (
        row_index *
        n_cols
    )

    end_index = min(
        (
            row_index + 1
        ) * n_cols,
        n_stations
    )

    if start_index >= n_stations:

        continue

    ymin = -0.5

    ymax = line_ymax[
        row_index
    ]

    yticks = np.arange(
        0,
        ymax + 1,
        1
    )

    number_of_axes = (
        end_index -
        start_index
    )

    for current_ax in axs[
        row_index,
        :number_of_axes
    ]:

        current_ax.set_ylim(
            ymin,
            ymax
        )

        current_ax.set_yticks(
            yticks
        )

# ==========================================================
# SPECIFIC Y-AXIS LIMITS FOR SOME STATIONS
# ==========================================================

if "TAGHZOUTE" in stations_of_interest:
    station_index = stations_of_interest.index("TAGHZOUTE")
    row = station_index // 2
    col = station_index % 2

    axs[row, col].set_ylim(-0.5, 5)
    axs[row, col].set_yticks(np.arange(0, 5.1, 0.5))




# ==========================================================
# REMOVE EMPTY AXES
# ==========================================================
for subplot_index in range(
    len(stations_of_interest),
    n_rows * n_cols
):

    row = (
        subplot_index //
        n_cols
    )

    col = (
        subplot_index %
        n_cols
    )

    axs[
        row,
        col
    ].set_axis_off()


# ==========================================================
# GLOBAL LEGEND
# ==========================================================
labels = [
    "In-Situ",
    "RF",
    "XGBoost",
    "Kriging",
    "EM",
    "E-OBS",
    "ERA5",
    "MSWEP",
    "In-Situ 95% confidence interval",
    "% of months available"
]

line_colors = [
    "black",
    "darkred",
    "#ff7f0e",
    "#2ca02c",
    "#9467bd",
    "#1f77b4",
    "dimgray",
    (
        150 / 255,
        150 / 255,
        150 / 255
    )
]

line_styles = [
    "--",
    "-",
    "-",
    "-",
    "-",
    "-",
    "-",
    "-"
]

legend_handles = [
    Line2D(
        [0],
        [0],
        color=color,
        linewidth=2,
        linestyle=linestyle,
        marker="o"
    )
    for color, linestyle in zip(
        line_colors,
        line_styles
    )
]

legend_handles.append(
    Patch(
        facecolor="black",
        edgecolor="none",
        alpha=0.15
    )
)

legend_handles.append(
    Line2D(
        [0],
        [0],
        color="brown",
        linewidth=0,
        marker=r"$\%$",
        markersize=10
    )
)


fig.legend(
    handles=legend_handles,
    labels=labels,
    loc="lower center",
    ncol=5,
    bbox_to_anchor=(
        0.5,
        0.015
    ),
    frameon=False,
    fontsize=12
)


# ==========================================================
# TITLE AND LAYOUT
# ==========================================================
fig.suptitle(
    (""
   ),
    fontsize=16,
    fontweight="bold",
    y=0.985
)

plt.tight_layout(
    rect=[
        0.02,
        0.08,
        0.98,
        0.95
    ]
)


plt.subplots_adjust(
    hspace=0.75,
    bottom=0.10
)


# ==========================================================
# SAVE FIGURE
# ==========================================================
plt.savefig(
    output_file,
    dpi=400,
    transparent=True,
    bbox_inches="tight"
)

plt.show()


# ==========================================================
# CLOSE DATASETS
# ==========================================================
ds_ERA5.close()
RFSI.close()
xgb_ds.close()
mswp.close()
krige.close()
e_obs.close()
eobs_org.close()
