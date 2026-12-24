import ast
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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
    / "annual_relative_bias"
)

TABLE_DIR = (
    PROJECT_DIR
    / "outputs"
    / "tables"
    / "hydrological_validation"
    / "annual_relative_bias"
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
        "Hydrological simulations directory does not exist:\n"
        f"  - {HYDRO_SIM_DIR}"
    )


# ============================================================
# 2. STATIONS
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

stations = [
    station
    for station in stations
    if station not in EXCLUDE_STATIONS
]


# ============================================================
# 3. MODELS
# ============================================================

models = [
    "GR4J",
    "HBV",
]


# ============================================================
# 4. DATASETS, LABELS AND COLORS
# ============================================================

dataset_info = {
    "RFSI": (
        "RF",
        "darkred",
    ),
    "XGB": (
        "XGBoost",
        "#ff7f0e",
    ),
    "EOBS": (
        "EM",
        "#9467bd",
    ),
    "KRIGE": (
        "Kriging",
        "#2ca02c",
    ),

    "EOBSorg": (
        "E-OBS",
        "#1f77b4",
    ),
    "ERA5": (
        "ERA5",
        "dimgray",
    ),
    "MSWP": (
        "MSWEP",
        (150 / 255, 150 / 255, 150 / 255),
    ),
}

datasets = list(dataset_info.keys())


# ============================================================
# 5. PERIOD
# ============================================================

START_DATE = "2005-01-01"
END_DATE = "2014-12-31"

# Complete available period:
# START_DATE = None
# END_DATE = None


# ============================================================
# 6. OPTIONS
# ============================================================

# Minimum proportion of paired daily values required to retain
# one year. A value of 0.80 allows at most 20% missing days.
MIN_ANNUAL_COVERAGE = 0.80

# Avoid division by zero when annual Qobs is approximately zero.
EPS = 1e-6

# Show or hide boxplot outliers.
SHOW_FLIERS = False

# Save figures.
SAVE_FIGURES = True

# Show figures interactively.
SHOW_FIGURES = True


# ============================================================
# 7. FIGURE SETTINGS
# ============================================================

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


# ============================================================
# 8. UTILITY FUNCTIONS
# ============================================================

def parse_color(color):
    """
    Convert a color represented as a string tuple when needed.
    """

    if isinstance(color, tuple):
        return color

    if (
        isinstance(color, str)
        and color.strip().startswith("(")
    ):
        return ast.literal_eval(color)

    return color


def normalize_column_name(column):
    """
    Normalize column names to facilitate their detection.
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
    )


def find_column(dataframe, candidates):
    """
    Find a column using normalized column names.
    """

    normalized_columns = {
        normalize_column_name(column): column
        for column in dataframe.columns
    }

    for candidate in candidates:

        normalized_candidate = normalize_column_name(
            candidate
        )

        if normalized_candidate in normalized_columns:
            return normalized_columns[normalized_candidate]

    return None


def expected_days_in_selected_period(year):
    """
    Return the expected number of days for a year, accounting
    for START_DATE and END_DATE.
    """

    period_start = pd.Timestamp(
        year=year,
        month=1,
        day=1,
    )

    period_end = pd.Timestamp(
        year=year,
        month=12,
        day=31,
    )

    if START_DATE is not None:

        period_start = max(
            period_start,
            pd.Timestamp(START_DATE),
        )

    if END_DATE is not None:

        period_end = min(
            period_end,
            pd.Timestamp(END_DATE),
        )

    if period_start > period_end:
        return 0

    return (
        period_end - period_start
    ).days + 1


# ============================================================
# 9. LOAD ONE SIMULATION FILE
# ============================================================

def load_simulation_file(
    station,
    model_name,
    dataset_key,
):
    """
    Load one file:

    MODEL_DATASET_bassin/simulated_b_STATION.xlsx
    """

    file_path = (
        HYDRO_SIM_DIR
        / f"{model_name}_{dataset_key}_bassin"
        / f"simulated_b_{station}.xlsx"
    )

    if not file_path.exists():

        print(
            f"[MISSING] {model_name:5s} | "
            f"{dataset_key:7s} | {station:12s}"
        )

        return None

    try:

        dataframe = pd.read_excel(
            file_path,
            engine="openpyxl",
        )

    except Exception as error:

        print(
            f"[ERROR] {model_name:5s} | "
            f"{dataset_key:7s} | {station:12s}"
        )

        print(f"        {error}")

        return None

    date_column = find_column(
        dataframe,
        [
            "Date",
            "Datetime",
            "Time",
        ],
    )

    observed_column = find_column(
        dataframe,
        [
            "Qobs",
            "Observed",
            "Observation",
        ],
    )

    if model_name == "GR4J":

        simulated_column = find_column(
            dataframe,
            [
                "GR4J",
                "GR4j",
                "Qsim",
                "Simulated",
            ],
        )

    else:

        simulated_column = find_column(
            dataframe,
            [
                "HBV",
                "Qsim",
                "Simulated",
            ],
        )

    missing_columns = []

    if date_column is None:
        missing_columns.append("Date")

    if observed_column is None:
        missing_columns.append("Qobs")

    if simulated_column is None:
        missing_columns.append(model_name)

    if missing_columns:

        print(
            f"[COLUMNS MISSING] {file_path}\n"
            f"Missing: {missing_columns}\n"
            f"Available: {list(dataframe.columns)}"
        )

        return None

    dataframe = dataframe.rename(
        columns={
            date_column: "Date",
            observed_column: "Qobs",
            simulated_column: "Qsim",
        }
    )

    dataframe["Date"] = pd.to_datetime(
        dataframe["Date"],
        errors="coerce",
    )

    dataframe["Qobs"] = pd.to_numeric(
        dataframe["Qobs"],
        errors="coerce",
    )

    dataframe["Qsim"] = pd.to_numeric(
        dataframe["Qsim"],
        errors="coerce",
    )

    dataframe = (
        dataframe[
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
        .dropna(subset=["Date"])
        .sort_values("Date")
        .drop_duplicates(
            subset=["Date"],
            keep="first",
        )
        .reset_index(drop=True)
    )

    if START_DATE is not None:

        dataframe = dataframe[
            dataframe["Date"] >= pd.Timestamp(START_DATE)
        ]

    if END_DATE is not None:

        dataframe = dataframe[
            dataframe["Date"] <= pd.Timestamp(END_DATE)
        ]

    return dataframe


# ============================================================
# 10. ANNUAL RELATIVE BIAS
# ============================================================

def aligned_annual_relative_bias(dataframe):
    """
    Align Qobs and Qsim day by day before annual aggregation.

    Steps:
    1. Keep dates for which Qobs and Qsim are both available.
    2. Aggregate the paired daily values by year.
    3. Exclude years with insufficient daily coverage.
    4. Calculate annual relative bias in percent.

    Relative bias (%) =
        100 × (annual Qsim - annual Qobs) / annual Qobs
    """

    if dataframe is None or dataframe.empty:
        return None

    # Exact day-by-day alignment
    paired_data = (
        dataframe[
            [
                "Date",
                "Qobs",
                "Qsim",
            ]
        ]
        .dropna(
            subset=[
                "Qobs",
                "Qsim",
            ]
        )
        .copy()
    )

    if paired_data.empty:
        return None

    paired_data["Year"] = (
        paired_data["Date"].dt.year
    )

    annual = (
        paired_data
        .groupby(
            "Year",
            as_index=False,
        )
        .agg(
            Qobs_annual=("Qobs", "mean"),
            Qsim_annual=("Qsim", "mean"),
            N_valid_days=("Date", "count"),
        )
    )

    annual["Expected_days"] = (
        annual["Year"]
        .apply(expected_days_in_selected_period)
    )

    annual["Coverage"] = (
        annual["N_valid_days"]
        / annual["Expected_days"]
    )

    annual = annual[
        (
            annual["Coverage"]
            >= MIN_ANNUAL_COVERAGE
        )
        & (
            np.abs(annual["Qobs_annual"])
            >= EPS
        )
    ].copy()

    if annual.empty:
        return None

    annual["Relative_bias_percent"] = (
       (
            annual["Qsim_annual"]
            - annual["Qobs_annual"]
        )
        / annual["Qobs_annual"]
    )

    relative_bias = (
        annual["Relative_bias_percent"]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .dropna()
        .to_numpy(dtype=float)
    )

    if relative_bias.size == 0:
        return None

    return relative_bias


# ============================================================
# 11. CALCULATE AND PLOT
# ============================================================

annual_results = []

for model_name in models:

    fig, ax = plt.subplots(
        figsize=(14, 7),
        dpi=300,
    )

    box_positions = []
    box_data = []
    box_colors = []

    station_positions = np.arange(
        len(stations),
        dtype=float,
    )

    dataset_offsets = np.linspace(
        -0.30,
        0.30,
        len(datasets),
    )

    for station_index, station in enumerate(stations):

        for dataset_index, dataset_key in enumerate(
            datasets
        ):

            dataframe = load_simulation_file(
                station=station,
                model_name=model_name,
                dataset_key=dataset_key,
            )

            relative_bias = aligned_annual_relative_bias(
                dataframe
            )

            if relative_bias is None:
                continue

            dataset_label = dataset_info[
                dataset_key
            ][0]

            dataset_color = parse_color(
                dataset_info[dataset_key][1]
            )

            box_data.append(relative_bias)

            box_positions.append(
                station_positions[station_index]
                + dataset_offsets[dataset_index]
            )

            box_colors.append(dataset_color)

            for value in relative_bias:

                annual_results.append({
                    "Model": model_name,
                    "Station": station,
                    "Dataset_key": dataset_key,
                    "Dataset": dataset_label,
                    "Relative_bias_percent": value,
                })

    if len(box_data) == 0:

        ax.set_title(
            f"Annual relative bias – {model_name} "
            "(no available data)"
        )

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.4,
        )

        plt.tight_layout()

        if SHOW_FIGURES:
            plt.show()

        plt.close(fig)
        continue

    boxplot = ax.boxplot(
        box_data,
        positions=box_positions,
        widths=0.075,
        patch_artist=True,
        showfliers=SHOW_FLIERS,
        manage_ticks=False,
        medianprops={
            "color": "black",
            "linewidth": 1.2,
        },
        whiskerprops={
            "color": "black",
            "linewidth": 0.8,
        },
        capprops={
            "color": "black",
            "linewidth": 0.8,
        },
        boxprops={
            "edgecolor": "black",
            "linewidth": 0.8,
        },
        flierprops={
            "marker": "o",
            "markersize": 3,
            "markeredgecolor": "black",
            "alpha": 0.6,
        },
    )

    for patch, color in zip(
        boxplot["boxes"],
        box_colors,
    ):

        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_xticks(station_positions)

    ax.set_xticklabels(
        stations,
        rotation=45,
        ha="right",
    )

    legend_handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=parse_color(
                dataset_info[dataset_key][1]
            ),
            edgecolor="black",
            alpha=0.75,
        )
        for dataset_key in datasets
    ]

    legend_labels = [
        dataset_info[dataset_key][0]
        for dataset_key in datasets
    ]

    legend=ax.legend(
        legend_handles,
        legend_labels,
        title="Datasets",
        loc="upper center",
        bbox_to_anchor=(0.9, 0.970),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="black",
        framealpha=1.0,
    )
    legend.get_frame().set_linewidth(1.0)
    # In-Situ reference: bias = 0%
    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1.2,
    )

    ax.set_title(
        f"Annual relative bias – {model_name}",
        fontweight="bold",
    )

    ax.set_xlabel(
        "Station",
        fontweight="bold",
    )

    ax.set_ylabel(
        "Annual relative bias",
        fontweight="bold",
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.4,
    )

    plt.tight_layout()

    output_file = (
        FIGURE_DIR
        / f"annual_relative_bias_{model_name}.png"
    )

    if SAVE_FIGURES:

        fig.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"[SAVED] {output_file}")

    if SHOW_FIGURES:
        plt.show()

    plt.close(fig)


# ============================================================
# 12. SAVE VALUES
# ============================================================

annual_results_df = pd.DataFrame(
    annual_results
)

annual_results_df.to_csv(
    TABLE_DIR / "annual_relative_bias_values.csv",
    index=False,
)

annual_results_df.to_excel(
    TABLE_DIR / "annual_relative_bias_values.xlsx",
    index=False,
)

print("\nProcessing completed.")
print(f"Figures saved in: {FIGURE_DIR}")
print(f"Tables saved in: {TABLE_DIR}")
