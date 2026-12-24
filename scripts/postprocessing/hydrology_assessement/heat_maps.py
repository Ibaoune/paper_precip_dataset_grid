# -*- coding: utf-8 -*-

# ============================================================
# HYDROLOGICAL EVALUATION
#
# Metrics:
#   - Pearson correlation coefficient (r)
#   - Mean bias = mean(Qsim - Qobs)
#   - Nash-Sutcliffe Efficiency (NSE)
#   - Kling-Gupta Efficiency (KGE 2009)
#
# Simulated discharge columns:
#   - GR4J files: GR4J / GR4j
#   - HBV files: HBV
#
# The calculation period is selected using:
#   START_DATE
#   END_DATE
# ============================================================

from pathlib import Path
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATHS
# ============================================================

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

HYDRO_SIM_DIR = (
    PROJECT_DIR
    / "data"
    / "generated"
    / "hydrological_simulations"
)

FIGURE_DIR = (
    PROJECT_DIR
    / "outputs"
    / "figures"
    / "hydrological_validation"
)

TABLE_DIR = (
    PROJECT_DIR
    / "outputs"
    / "tables"
    / "hydrological_validation"
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

TABLE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

if not HYDRO_SIM_DIR.exists():
    raise FileNotFoundError(
        "Hydrological simulations directory does not exist:"
        f"  - {HYDRO_SIM_DIR}"
    )


# ============================================================
# 2. PERIOD TO EVALUATE
# ============================================================

# Modify these two dates to select the calculation period.
START_DATE = "2005-01-01"
END_DATE = "2014-12-31"

# Complete available period:
# START_DATE = None
# END_DATE = None

# Calibration example:
# START_DATE = "1979-01-01"
# END_DATE = "2007-12-31"

# Validation example:
# START_DATE = "2008-01-01"
# END_DATE = "2014-12-31"


# ============================================================
# 3. STATIONS
# ============================================================

stations = [
    "chibich",
    "j_lahbib",
    "oughane",
    "a_ayacha",
    "mdour",
    "boufaraha",
    "f_taba",
    "jouaber",
    "o_haboub",
]


# Stations to exclude
EXCLUDE_STATIONS = set()

# Example:
# EXCLUDE_STATIONS = {
#     "a_ayacha",
#     "mdour",
# }


# ============================================================
# 4. MODELS AND DATASETS
# ============================================================

models = [
    "GR4J",
    "HBV",
]


# Dataset keys used in directory names
datasets = [
    "RFSI",
    "XGB",
    "EOBS",
    "KRIGE",
    "EOBSorg",
    "ERA5",
    "MSWP",
]


# Dataset names displayed in figures and tables
DATASET_RENAME = {
    "RFSI": "RF",
    "XGB": "XGBoost",
    "EOBS": "EM",
    "KRIGE": "Kriging",
    "EOBSorg": "E-OBS",
    "ERA5": "ERA5",
    "MSWP": "MSWEP",
}


# ============================================================
# 5. FIGURE SETTINGS
# ============================================================

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 16,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

ANNOTATION_SIZE = 8


# ============================================================
# 6. GENERAL UTILITY FUNCTIONS
# ============================================================

def normalize_column_name(column):
    """
    Normalize a column name to facilitate automatic detection.
    """

    return (
        str(column)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("_", "")
        .replace("-", "")
        .replace(".", "")
        .replace("(", "")
        .replace(")", "")
        .replace("é", "e")
        .replace("è", "e")
        .replace("ê", "e")
        .replace("à", "a")
    )


def find_column(df, candidates):
    """
    Find a column using exact normalized matching first,
    then partial matching.
    """

    normalized_columns = {
        normalize_column_name(column): column
        for column in df.columns
    }

    # Exact normalized match
    for candidate in candidates:

        normalized_candidate = normalize_column_name(
            candidate
        )

        if normalized_candidate in normalized_columns:
            return normalized_columns[normalized_candidate]

    # Partial match
    for candidate in candidates:

        normalized_candidate = normalize_column_name(
            candidate
        )

        for normalized_column, original_column in normalized_columns.items():

            if normalized_candidate in normalized_column:
                return original_column

    return None


def prepare_valid_arrays(obs, sim):
    """
    Convert observed and simulated series to numeric arrays
    and retain only paired finite values.
    """

    obs = pd.to_numeric(
        pd.Series(obs),
        errors="coerce",
    ).to_numpy(dtype=float)

    sim = pd.to_numeric(
        pd.Series(sim),
        errors="coerce",
    ).to_numpy(dtype=float)

    valid_mask = (
        np.isfinite(obs)
        & np.isfinite(sim)
    )

    return (
        obs[valid_mask],
        sim[valid_mask],
    )


# ============================================================
# 7. METRIC FUNCTIONS
# ============================================================

def pearson_correlation(obs, sim):
    """
    Pearson correlation coefficient.

    Range:
        -1 to 1

    Ideal value:
        1
    """

    obs, sim = prepare_valid_arrays(
        obs,
        sim,
    )

    if len(obs) < 2:
        return np.nan

    if np.std(obs) == 0:
        return np.nan

    if np.std(sim) == 0:
        return np.nan

    return float(
        np.corrcoef(obs, sim)[0, 1]
    )


def mean_bias(obs, sim):
    """
    Mean bias:

        Bias = mean(Qsim - Qobs)

    Interpretation:
        Bias > 0 : overestimation
        Bias < 0 : underestimation
        Bias = 0 : no systematic bias
    """

    obs, sim = prepare_valid_arrays(
        obs,
        sim,
    )

    if len(obs) == 0:
        return np.nan

    return float(
        np.mean(sim - obs)
    )


def nash_sutcliffe_efficiency(obs, sim):
    """
    Nash-Sutcliffe Efficiency.

    Ideal value:
        1

    NSE = 0:
        Equivalent to using the observed mean.

    NSE < 0:
        Worse than using the observed mean.
    """

    obs, sim = prepare_valid_arrays(
        obs,
        sim,
    )

    if len(obs) < 2:
        return np.nan

    denominator = np.sum(
        (obs - np.mean(obs)) ** 2
    )

    if denominator == 0:
        return np.nan

    numerator = np.sum(
        (sim - obs) ** 2
    )

    return float(
        1.0 - numerator / denominator
    )


def kling_gupta_efficiency(obs, sim):
    """
    Kling-Gupta Efficiency, KGE 2009.

    KGE = 1 - sqrt(
        (r - 1)^2
        + (alpha - 1)^2
        + (beta - 1)^2
    )

    where:
        r     = Pearson correlation
        alpha = std(sim) / std(obs)
        beta  = mean(sim) / mean(obs)

    Ideal value:
        1
    """

    obs, sim = prepare_valid_arrays(
        obs,
        sim,
    )

    if len(obs) < 2:
        return np.nan

    observed_mean = np.mean(obs)
    simulated_mean = np.mean(sim)

    observed_std = np.std(
        obs,
        ddof=1,
    )

    simulated_std = np.std(
        sim,
        ddof=1,
    )

    if observed_mean == 0:
        return np.nan

    if observed_std == 0:
        return np.nan

    if simulated_std == 0:
        return np.nan

    correlation = np.corrcoef(
        obs,
        sim,
    )[0, 1]

    if not np.isfinite(correlation):
        return np.nan

    alpha = (
        simulated_std
        / observed_std
    )

    beta = (
        simulated_mean
        / observed_mean
    )

    return float(
        1.0
        - np.sqrt(
            (correlation - 1.0) ** 2
            + (alpha - 1.0) ** 2
            + (beta - 1.0) ** 2
        )
    )


# ============================================================
# 8. STANDARDIZE EXCEL COLUMNS
# ============================================================

def standardize_result_columns(
    df,
    file_path,
    model_name,
):
    """
    Detect and internally standardize:

        Date
        Qobs
        Qsim

    Simulated-flow columns:
        GR4J model -> GR4J or GR4j
        HBV model   -> HBV
    """

    df = df.copy()

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    # Date candidates
    date_candidates = [
        "Date",
        "Datetime",
        "Time",
        "Timestamp",
        "date_sim",
        "date_obs",
    ]

    # Observed discharge candidates
    observed_candidates = [
        "Qobs",
        "Q_obs",
        "Q observed",
        "Observed",
        "Observation",
        "Observed discharge",
        "Observed flow",
        "Debit observe",
        "Débit observé",
        "obs",
    ]

    # Simulated discharge candidates
    if model_name.upper() == "GR4J":

        simulated_candidates = [
            "GR4J",
            "GR4j",
            "gr4j",
        ]

    elif model_name.upper() == "HBV":

        simulated_candidates = [
            "HBV",
            "hbv",
        ]

    else:

        raise ValueError(
            f"Unknown hydrological model: {model_name}"
        )

    date_column = find_column(
        df,
        date_candidates,
    )

    observed_column = find_column(
        df,
        observed_candidates,
    )

    simulated_column = find_column(
        df,
        simulated_candidates,
    )

    # Create Date from Year, Month and Day if needed
    if date_column is None:

        year_column = find_column(
            df,
            [
                "Year",
                "Annee",
                "Année",
            ],
        )

        month_column = find_column(
            df,
            [
                "Month",
                "Mois",
            ],
        )

        day_column = find_column(
            df,
            [
                "Day",
                "Jour",
            ],
        )

        if (
            year_column is not None
            and month_column is not None
            and day_column is not None
        ):

            df["Date"] = pd.to_datetime(
                {
                    "year": pd.to_numeric(
                        df[year_column],
                        errors="coerce",
                    ),
                    "month": pd.to_numeric(
                        df[month_column],
                        errors="coerce",
                    ),
                    "day": pd.to_numeric(
                        df[day_column],
                        errors="coerce",
                    ),
                },
                errors="coerce",
            )

            date_column = "Date"

    missing_columns = []

    if date_column is None:
        missing_columns.append(
            "Date"
        )

    if observed_column is None:
        missing_columns.append(
            "observed discharge"
        )

    if simulated_column is None:
        missing_columns.append(
            f"{model_name} simulated discharge"
        )

    if missing_columns:

        raise ValueError(
            "\nColumns not detected.\n"
            f"File: {file_path}\n"
            f"Missing columns: {missing_columns}\n"
            f"Available columns: {list(df.columns)}"
        )

    # Rename internally
    df = df.rename(
        columns={
            date_column: "Date",
            observed_column: "Qobs",
            simulated_column: "Qsim",
        }
    )

    # Convert types
    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce",
        dayfirst=False,
    )

    df["Qobs"] = pd.to_numeric(
        df["Qobs"],
        errors="coerce",
    )

    df["Qsim"] = pd.to_numeric(
        df["Qsim"],
        errors="coerce",
    )

    # Keep only useful columns
    df = (
        df[
            [
                "Date",
                "Qobs",
                "Qsim",
            ]
        ]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .dropna(
            subset=["Date"]
        )
        .sort_values("Date")
        .drop_duplicates(
            subset=["Date"],
            keep="first",
        )
        .reset_index(drop=True)
    )

    # Select calculation period
    if START_DATE is not None:

        df = df[
            df["Date"] >= pd.Timestamp(START_DATE)
        ]

    if END_DATE is not None:

        df = df[
            df["Date"] <= pd.Timestamp(END_DATE)
        ]

    return df


# ============================================================
# 9. LOAD ONE EXCEL FILE
# ============================================================

def load_file(
    model_name,
    dataset_key,
    station,
):
    """
    Load:

        MODEL_DATASET_bassin/simulated_b_STATION.xlsx
    """

    directory_name = (
        f"{model_name}_{dataset_key}_bassin"
    )

    file_name = (
        f"simulated_b_{station}.xlsx"
    )

    file_path = (
        HYDRO_SIM_DIR
        / directory_name
        / file_name
    )

    if not file_path.is_file():

        print(
            "[MISSING] "
            f"{model_name:5s} | "
            f"{dataset_key:7s} | "
            f"{station:12s}"
        )

        print(
            f"          {file_path}"
        )

        return None

    try:

        df = pd.read_excel(
            file_path,
            engine="openpyxl",
        )

        df = standardize_result_columns(
            df=df,
            file_path=file_path,
            model_name=model_name,
        )

        print(
            "[LOADED] "
            f"{model_name:5s} | "
            f"{dataset_key:7s} | "
            f"{station:12s} | "
            f"{len(df):6d} rows"
        )

        return df

    except Exception as error:

        print(
            "[ERROR] "
            f"{model_name:5s} | "
            f"{dataset_key:7s} | "
            f"{station:12s}"
        )

        print(
            f"        {error}"
        )

        return None


# ============================================================
# 10. CALCULATE ALL METRICS
# ============================================================

metrics_table = []

for station in stations:

    if station in EXCLUDE_STATIONS:

        print(
            f"[EXCLUDED] {station}"
        )

        continue

    for model_name in models:

        for dataset_key in datasets:

            df = load_file(
                model_name=model_name,
                dataset_key=dataset_key,
                station=station,
            )

            if df is None or df.empty:
                continue

            valid = (
                df[
                    [
                        "Qobs",
                        "Qsim",
                    ]
                ]
                .replace(
                    [np.inf, -np.inf],
                    np.nan,
                )
                .dropna()
            )

            if len(valid) < 2:

                print(
                    "[INSUFFICIENT DATA] "
                    f"{model_name:5s} | "
                    f"{dataset_key:7s} | "
                    f"{station:12s}"
                )

                continue

            obs = valid["Qobs"].to_numpy(
                dtype=float
            )

            sim = valid["Qsim"].to_numpy(
                dtype=float
            )

            correlation_value = pearson_correlation(
                obs,
                sim,
            )

            bias_value = mean_bias(
                obs,
                sim,
            )

            nse_value = nash_sutcliffe_efficiency(
                obs,
                sim,
            )

            kge_value = kling_gupta_efficiency(
                obs,
                sim,
            )

            dataset_display_name = DATASET_RENAME.get(
                dataset_key,
                dataset_key,
            )

            metrics_table.append(
                {
                    "Station": station,
                    "Model": model_name,
                    "Dataset": dataset_display_name,
                    "Dataset_key": dataset_key,
                    "Start_date": df["Date"].min(),
                    "End_date": df["Date"].max(),
                    "N": len(valid),
                    "Correlation": correlation_value,
                    "Mean_bias": bias_value,
                    "NSE": nse_value,
                    "KGE": kge_value,
                }
            )


# ============================================================
# 11. COMPLETE METRICS DATAFRAME
# ============================================================

metrics_df = pd.DataFrame(
    metrics_table
)

if metrics_df.empty:

    raise RuntimeError(
        "\nNo metric was calculated.\n"
        "Check HYDRO_SIM_DIR, the selected period and column names.\n"
        f"HYDRO_SIM_DIR = {HYDRO_SIM_DIR}\n"
        f"START_DATE = {START_DATE}\n"
        f"END_DATE = {END_DATE}"
    )


active_stations = [
    station
    for station in stations
    if station not in EXCLUDE_STATIONS
]

displayed_datasets = [
    DATASET_RENAME.get(
        dataset,
        dataset,
    )
    for dataset in datasets
]


metrics_df["Station"] = pd.Categorical(
    metrics_df["Station"],
    categories=active_stations,
    ordered=True,
)

metrics_df["Model"] = pd.Categorical(
    metrics_df["Model"],
    categories=models,
    ordered=True,
)

metrics_df["Dataset"] = pd.Categorical(
    metrics_df["Dataset"],
    categories=displayed_datasets,
    ordered=True,
)

metrics_df = (
    metrics_df
    .sort_values(
        [
            "Station",
            "Model",
            "Dataset",
        ]
    )
    .reset_index(drop=True)
)


# ============================================================
# 12. SEPARATE METRIC TABLES
# ============================================================

correlation_df = metrics_df[
    [
        "Station",
        "Model",
        "Dataset",
        "Start_date",
        "End_date",
        "N",
        "Correlation",
    ]
].copy()


bias_df = metrics_df[
    [
        "Station",
        "Model",
        "Dataset",
        "Start_date",
        "End_date",
        "N",
        "Mean_bias",
    ]
].copy()


nse_df = metrics_df[
    [
        "Station",
        "Model",
        "Dataset",
        "Start_date",
        "End_date",
        "N",
        "NSE",
    ]
].copy()


kge_df = metrics_df[
    [
        "Station",
        "Model",
        "Dataset",
        "Start_date",
        "End_date",
        "N",
        "KGE",
    ]
].copy()


# ============================================================
# 13. PIVOT TABLE FUNCTION
# ============================================================

def create_pivot_table(
    dataframe,
    metric,
):
    """
    Rows:
        Stations

    Columns:
        GR4J datasets followed by HBV datasets
    """

    pivot = dataframe.pivot_table(
        index="Station",
        columns=[
            "Model",
            "Dataset",
        ],
        values=metric,
        aggfunc="mean",
        observed=False,
    )

    ordered_columns = pd.MultiIndex.from_product(
        [
            models,
            displayed_datasets,
        ],
        names=[
            "Model",
            "Dataset",
        ],
    )

    pivot = pivot.reindex(
        index=active_stations,
        columns=ordered_columns,
    )

    return pivot


correlation_pivot = create_pivot_table(
    correlation_df,
    "Correlation",
)

bias_pivot = create_pivot_table(
    bias_df,
    "Mean_bias",
)

nse_pivot = create_pivot_table(
    nse_df,
    "NSE",
)

kge_pivot = create_pivot_table(
    kge_df,
    "KGE",
)


# ============================================================
# 14. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 100)

print(
    f"EVALUATION PERIOD: "
    f"{START_DATE if START_DATE is not None else 'first available date'} "
    f"to "
    f"{END_DATE if END_DATE is not None else 'last available date'}"
)

print("=" * 100)


print("\n===== PEARSON CORRELATION =====")

print(
    correlation_pivot
    .round(3)
    .to_string()
)


print("\n===== MEAN BIAS: QSIM - QOBS =====")

print(
    bias_pivot
    .round(3)
    .to_string()
)


print("\n===== NASH-SUTCLIFFE EFFICIENCY =====")

print(
    nse_pivot
    .round(3)
    .to_string()
)


print("\n===== KLING-GUPTA EFFICIENCY =====")

print(
    kge_pivot
    .round(3)
    .to_string()
)


# ============================================================
# 15. HEATMAP FUNCTION
# ============================================================

def make_heatmap(
    dataframe,
    metric,
    title,
    colorbar_label,
    filename,
    cmap="RdYlGn",
    vmin=None,
    vmax=None,
    center=None,
    symmetric=False,
    extend="neither",
):
    """
    Create and save one heatmap.

    When symmetric=True, the color range is forced to:

        -max(abs(values)) to +max(abs(values))

    This is useful for mean bias.
    """

    tmp = dataframe.copy()

    tmp["ModelDataset"] = (
        tmp["Model"].astype(str)
        + "_"
        + tmp["Dataset"].astype(str)
    )

    wide = tmp.pivot_table(
        index="Station",
        columns="ModelDataset",
        values=metric,
        aggfunc="mean",
        observed=False,
    )

    column_order = (
        [
            f"GR4J_{dataset}"
            for dataset in displayed_datasets
        ]
        +
        [
            f"HBV_{dataset}"
            for dataset in displayed_datasets
        ]
    )

    wide = wide.reindex(
        index=active_stations,
        columns=column_order,
    )

    data = wide.to_numpy(
        dtype=float
    )

    finite_data = data[
        np.isfinite(data)
    ]

    if finite_data.size == 0:

        print(
            f"No finite values available for {metric}."
        )

        return

    # Symmetric limits around zero
    if symmetric:

        absolute_limit = float(
            np.nanmax(
                np.abs(finite_data)
            )
        )

        if absolute_limit == 0:
            absolute_limit = 1e-12

        vmin = -absolute_limit
        vmax = absolute_limit
        center = 0.0

    figure_width = max(
        14,
        0.75 * wide.shape[1] + 4,
    )

    figure_height = max(
        6,
        0.55 * wide.shape[0] + 2.5,
    )

    fig, ax = plt.subplots(
        figsize=(
            figure_width,
            figure_height,
        )
    )

    # Color normalization
    if center is not None:

        local_vmin = (
            float(np.nanmin(finite_data))
            if vmin is None
            else float(vmin)
        )

        local_vmax = (
            float(np.nanmax(finite_data))
            if vmax is None
            else float(vmax)
        )

        if local_vmin >= center:
            local_vmin = center - 1e-6

        if local_vmax <= center:
            local_vmax = center + 1e-6

        norm = mcolors.TwoSlopeNorm(
            vmin=local_vmin,
            vcenter=center,
            vmax=local_vmax,
        )

        image = ax.imshow(
            data,
            aspect="auto",
            cmap=cmap,
            norm=norm,
        )

    else:

        image = ax.imshow(
            data,
            aspect="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )

    # Axes
    ax.set_xticks(
        np.arange(wide.shape[1])
    )

    ax.set_yticks(
        np.arange(wide.shape[0])
    )

    ax.set_xticklabels(
        wide.columns,
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )

    ax.set_yticklabels(
        wide.index,
    )

    ax.set_xlabel(
        "Hydrological model and precipitation dataset"
    )

    ax.set_ylabel(
        "ABH station"
    )

    period_text = (
        f"{START_DATE if START_DATE is not None else 'first available date'}"
        f" – "
        f"{END_DATE if END_DATE is not None else 'last available date'}"
    )

    ax.set_title(
        f"{title}\nPeriod: {period_text}",
        fontweight="bold",
        pad=15,
    )

    # Separate GR4J and HBV
    number_of_datasets = len(
        displayed_datasets
    )

    ax.axvline(
        number_of_datasets - 0.5,
        linewidth=2,
        color="black",
    )

    # Cell borders
    ax.set_xticks(
        np.arange(
            -0.5,
            wide.shape[1],
            1,
        ),
        minor=True,
    )

    ax.set_yticks(
        np.arange(
            -0.5,
            wide.shape[0],
            1,
        ),
        minor=True,
    )

    ax.grid(
        which="minor",
        color="white",
        linestyle="-",
        linewidth=1,
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        left=False,
    )

    # Values inside cells
    for row_index in range(
        wide.shape[0]
    ):

        for column_index in range(
            wide.shape[1]
        ):

            value = data[
                row_index,
                column_index,
            ]

            if not np.isfinite(value):
                continue

            rgba = image.cmap(
                image.norm(value)
            )

            luminance = (
                0.299 * rgba[0]
                + 0.587 * rgba[1]
                + 0.114 * rgba[2]
            )

            text_color = (
                "black"
                if luminance > 0.60
                else "white"
            )

            ax.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=ANNOTATION_SIZE,
                color=text_color,
                fontweight="bold",
            )

    # Colorbar
    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.030,
        pad=0.025,
        extend=extend,
    )

    colorbar.set_label(
        colorbar_label,
        fontweight="bold",
    )
    if metric == "Correlation":
        colorbar.set_ticks(
            np.arange(0.4, 1.01, 0.1)
        )
    plt.tight_layout()

    output_path = (
        FIGURE_DIR
        / filename
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()

    print(
        f"Figure saved: {output_path}"
    )


# ============================================================
# 16. CREATE HEATMAPS
# ============================================================

# ------------------------------------------------------------
# CORRELATION
# Palette: RdBu
# Range: -1 to 1
# Center: 0
# ------------------------------------------------------------

make_heatmap(
    dataframe=correlation_df,
    metric="Correlation",
    title="Pearson correlation coefficient",
    colorbar_label="Pearson correlation coefficient (r)",
    filename="heatmap_correlation.png",
    cmap="RdBu_r",
    vmin=0.4,
    vmax=1,
    center=None,
    symmetric=False,
)


# ------------------------------------------------------------
# MEAN BIAS
# Palette: BrBG
# Symmetric limits centered around zero
# ------------------------------------------------------------

make_heatmap(
    dataframe=bias_df,
    metric="Mean_bias",
    title="Mean bias",
    colorbar_label="Mean bias (m³/s)",
    filename="heatmap_mean_bias.png",
    cmap="BrBG",
    vmin=-1,
    vmax=1,
    center=0,
    symmetric=False,#True,
    extend="both",
)


# ------------------------------------------------------------
# NSE
# Palette kept as RdYlGn
# ------------------------------------------------------------

finite_nse = nse_df["NSE"].to_numpy(
    dtype=float
)

finite_nse = finite_nse[
    np.isfinite(finite_nse)
]

if finite_nse.size > 0:

    nse_min = min(
        float(np.nanmin(finite_nse)),
        0.0,
    )

else:

    nse_min = -1.0


make_heatmap(
    dataframe=nse_df,
    metric="NSE",
    title="Nash-Sutcliffe Efficiency",
    colorbar_label="NSE",
    filename="heatmap_NSE.png",
    cmap="RdYlGn",
    vmin=-1,
    vmax=1,
    center=0,
    symmetric=False,
    extend="both",
)


# ------------------------------------------------------------
# KGE
# Palette kept as RdYlGn
# ------------------------------------------------------------

finite_kge = kge_df["KGE"].to_numpy(
    dtype=float
)

finite_kge = finite_kge[
    np.isfinite(finite_kge)
]

if finite_kge.size > 0:

    kge_min = min(
        float(np.nanmin(finite_kge)),
        0.0,
    )

else:

    kge_min = -1.0


make_heatmap(
    dataframe=kge_df,
    metric="KGE",
    title="Kling-Gupta Efficiency",
    colorbar_label="KGE",
    filename="heatmap_KGE.png",
    cmap="RdYlGn",
    vmin=-1,
    vmax=1,
    center=0,
    symmetric=False,
    extend="both",
)


# ============================================================
# 17. SAVE CSV TABLES
# ============================================================

metrics_df.to_csv(
    TABLE_DIR / "all_metrics_long.csv",
    index=False,
)


correlation_pivot.to_csv(
    TABLE_DIR / "correlation_pivot.csv"
)


bias_pivot.to_csv(
    TABLE_DIR / "mean_bias_pivot.csv"
)


nse_pivot.to_csv(
    TABLE_DIR / "NSE_pivot.csv"
)


kge_pivot.to_csv(
    TABLE_DIR / "KGE_pivot.csv"
)


# ============================================================
# 18. SAVE ONE EXCEL WORKBOOK
# ============================================================

excel_output_path = (
    TABLE_DIR
    / "hydrological_evaluation_metrics.xlsx"
)

with pd.ExcelWriter(
    excel_output_path,
    engine="openpyxl",
) as writer:

    metrics_df.to_excel(
        writer,
        sheet_name="All_metrics",
        index=False,
    )

    correlation_pivot.to_excel(
        writer,
        sheet_name="Correlation",
    )

    bias_pivot.to_excel(
        writer,
        sheet_name="Mean_bias",
    )

    nse_pivot.to_excel(
        writer,
        sheet_name="NSE",
    )

    kge_pivot.to_excel(
        writer,
        sheet_name="KGE",
    )


# ============================================================
# 19. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 100)
print("EVALUATION COMPLETED")
print("=" * 100)

print(
    f"Requested period: "
    f"{START_DATE if START_DATE is not None else 'complete period'} "
    f"to "
    f"{END_DATE if END_DATE is not None else 'complete period'}"
)

print(
    f"\nFigure directory:\n"
    f"{FIGURE_DIR}"
)

print(
    f"\nTable directory:\n"
    f"{TABLE_DIR}"
)

print("\nFigures:")
print("  - heatmap_correlation.png")
print("  - heatmap_mean_bias.png")
print("  - heatmap_NSE.png")
print("  - heatmap_KGE.png")

print("\nTables:")
print("  - all_metrics_long.csv")
print("  - correlation_pivot.csv")
print("  - mean_bias_pivot.csv")
print("  - NSE_pivot.csv")
print("  - KGE_pivot.csv")
print("  - hydrological_evaluation_metrics.xlsx")
