from pathlib import Path
import os
import glob
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D


# =====================================================
# PATHS
# =====================================================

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

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

if not HYDRO_SIM_DIR.exists():
    raise FileNotFoundError(
        "Hydrological simulations directory does not exist:\n"
        f"  - {HYDRO_SIM_DIR}"
    )


# =====================================================
# EVALUATION PERIOD
#
# Use None for the full available period:
#
# START_DATE = None
# END_DATE = None
# =====================================================
START_DATE = "2005-01-01"
END_DATE = "2014-12-31"


# =====================================================
# TARGET-DIAGRAM SETTINGS
# =====================================================

# False:
# Bias and centered RMSE remain in runoff units.
#
# True:
# Bias and centered RMSE are divided by the observed
# standard deviation.
NORMALIZED_TARGET = False

TARGET_MARGIN = 1.25

HBV_MARKER_SIZE = 65
GR4J_MARKER_SIZE = 90

MARKER_EDGE_WIDTH = 0.7

NUMBER_OF_COLUMNS = 3

RMSE_CIRCLE_COLOR = "gray"
RMSE_CIRCLE_LINEWIDTH = 0.9
RMSE_CIRCLE_ALPHA = 0.75
RMSE_CIRCLE_LINESTYLE = "--"

SHOW_RMSE_LABELS = True

RMSE_LABEL_SIZE = 6.5


# =====================================================
# STATION ORDER
# =====================================================
BASIN_ORDER = [
    # Row 1
    "a_ayacha",
    "chibich",
    "j_lahbib",

    # Row 2
    "boufaraha",
    "mdour",
    "oughane",

    # Row 3
    "jouaber",
    "o_haboub",
    "f_taba",
]


# =====================================================
# STATION-SPECIFIC AXIS SETTINGS
#
# Each station has:
# - its own x-axis range
# - its own x-axis tick interval
# - its own y-axis range
# - its own y-axis tick interval
# - its own RMSE-circle interval
#
# The RMSE circle interval can be different from the
# y-axis tick interval to avoid too many dashed curves.
# =====================================================
STATION_AXIS_SETTINGS = {
    "a_ayacha": {
        "xlim": (-1.5, 1.5),
        "xstep": 0.2,
        "ylim": (7.0, 9.0),
        "ystep": 0.5,
        "rmse_step": 0.5,
    },

    "chibich": {
        "xlim": (-1.5, 1.5),
        "xstep": 0.2,
        "ylim": (5.0, 8.0),
        "ystep": 0.5,
        "rmse_step": 0.5,
    },

    "j_lahbib": {
        "xlim": (-1.0, 1.0),
        "xstep": 0.5,
        "ylim": (2.0, 6.0),
        "ystep": 0.5,
        "rmse_step": 0.5,
    },

    "boufaraha": {
        "xlim": (-1.0, 1.0),
        "xstep": 0.2,
        "ylim": (2.0, 5.0),
        "ystep": 0.5,
        "rmse_step": 0.5,
    },

    "mdour": {
        "xlim": (-2.0, 2.0),
        "xstep": 0.2,
        "ylim": (2.0, 5.0),
        "ystep": 0.2,
        "rmse_step": 0.5,
    },

    "oughane": {
        "xlim": (-0.5, 0.5),
        "xstep": 0.2,
        "ylim": (2.0, 5.0),
        "ystep": 0.5,
        "rmse_step": 0.5,
    },

    "jouaber": {
        "xlim": (-1.0, 1.0),
        "xstep": 0.2,
        "ylim": (2.0, 3.0),
        "ystep": 0.2,
        "rmse_step": 0.25,
    },

    "o_haboub": {
        "xlim": (-0.5, 0.5),
        "xstep": 0.2,
        "ylim": (0.4, 1.0),
        "ystep": 0.2,
        "rmse_step": 0.2,
    },

    "f_taba": {
        "xlim": (-0.2, 0.2),
        "xstep": 0.2,
        "ylim": (0.2, 0.7),
        "ystep": 0.2,
        "rmse_step": 0.1,
    },
}


# =====================================================
# HYDROLOGICAL MODEL MARKERS
#
# HBV   = circle
# GR4J  = upward triangle
# =====================================================
model_markers = {
    "HBV": "o",
    "GR4J": "^",
}

model_marker_sizes = {
    "HBV": HBV_MARKER_SIZE,
    "GR4J": GR4J_MARKER_SIZE,
}

model_order = [
    "HBV",
    "GR4J",
]


# =====================================================
# PRECIPITATION DATASET COLORS
# =====================================================
dataset_colors = {
    "RF": "darkred",
    "XGBOOST": "#ff7f0e",
    "Kriging": "#2ca02c",
    "EM": "#9467bd",
    "E-OBS": "#1f77b4",
    "ERA5": "dimgray",
    "MSWEP": (
        150 / 255,
        150 / 255,
        150 / 255,
    ),
}

desired_dataset_order = [
    "RF",
    "XGBOOST",
    "Kriging",
    "EM",
    "E-OBS",
    "ERA5",
    "MSWEP",
]

name_mapping = {
    "RFSI": "RF",
    "RF": "RF",

    "XGB": "XGBOOST",
    "XGBOOST": "XGBOOST",

    "KRIGE": "Kriging",
    "Kriging": "Kriging",

    "EOBS": "EM",
    "EM": "EM",

    "EOBSorg": "E-OBS",
    "E-OBS": "E-OBS",

    "ERA5": "ERA5",

    "MSWP": "MSWEP",
    "MSWEP": "MSWEP",
}


# =====================================================
# FILTER THE SELECTED PERIOD
# =====================================================
def filter_period(
    df,
    start_date=None,
    end_date=None,
):
    """
    Filter the aligned time series according to the
    selected start and end dates.
    """

    df = df.copy()

    if start_date is not None:

        df = df[
            df["Date"]
            >= pd.Timestamp(start_date)
        ]

    if end_date is not None:

        df = df[
            df["Date"]
            <= pd.Timestamp(end_date)
        ]

    return df


# =====================================================
# ALIGN OBSERVED AND SIMULATED RUNOFF
# =====================================================
def align_qobs_qsim(
    df,
    model,
):
    """
    Align Qobs and simulated runoff using the Date
    column.
    """

    df = df.copy()

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce",
    )

    df["Qobs"] = pd.to_numeric(
        df["Qobs"],
        errors="coerce",
    )

    df[model] = pd.to_numeric(
        df[model],
        errors="coerce",
    )

    obs_df = (
        df[
            [
                "Date",
                "Qobs",
            ]
        ]
        .dropna(
            subset=[
                "Date",
                "Qobs",
            ]
        )
        .drop_duplicates(
            subset="Date"
        )
    )

    sim_df = (
        df[
            [
                "Date",
                model,
            ]
        ]
        .rename(
            columns={
                model: "Qsim",
            }
        )
        .dropna(
            subset=[
                "Date",
                "Qsim",
            ]
        )
        .drop_duplicates(
            subset="Date"
        )
    )

    aligned = (
        pd.merge(
            obs_df,
            sim_df,
            on="Date",
            how="inner",
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )

    return aligned


# =====================================================
# TARGET-DIAGRAM STATISTICS
# =====================================================
def target_stats(
    obs,
    sim,
    normalized=False,
):
    """
    Calculate:

    Bias = mean(simulation - observation)

    CRMSE = centered root mean square error

    RMSE = total root mean square error
    """

    obs = np.asarray(
        obs,
        dtype=float,
    )

    sim = np.asarray(
        sim,
        dtype=float,
    )

    valid = (
        np.isfinite(obs)
        & np.isfinite(sim)
    )

    obs = obs[valid]
    sim = sim[valid]

    if len(obs) < 2:

        return (
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        )

    observed_std = np.std(
        obs,
        ddof=1,
    )

    # Mean bias
    bias = np.mean(
        sim - obs
    )

    # Remove the temporal means
    obs_anomaly = (
        obs - np.mean(obs)
    )

    sim_anomaly = (
        sim - np.mean(sim)
    )

    # Centered RMSE
    crmse = np.sqrt(
        np.mean(
            (
                sim_anomaly
                - obs_anomaly
            ) ** 2
        )
    )

    # Total RMSE
    rmse = np.sqrt(
        np.mean(
            (
                sim - obs
            ) ** 2
        )
    )

    if normalized:

        if (
            not np.isfinite(observed_std)
            or observed_std == 0
        ):

            return (
                np.nan,
                np.nan,
                np.nan,
                observed_std,
            )

        bias = (
            bias
            / observed_std
        )

        crmse = (
            crmse
            / observed_std
        )

        rmse = (
            rmse
            / observed_std
        )

    return (
        bias,
        crmse,
        rmse,
        observed_std,
    )


# =====================================================
# PARSE THE SIMULATION LABEL
# =====================================================
def parse_simulation_label(label):
    """
    Extract model and precipitation dataset from labels
    such as:

    HBV_RF
    GR4J_RF
    HBV_ERA5
    GR4J_MSWEP
    """

    for model_name in model_order:

        prefix = (
            model_name
            + "_"
        )

        if label.startswith(prefix):

            dataset_name = label[
                len(prefix):
            ]

            return (
                model_name,
                dataset_name,
            )

    return (
        None,
        None,
    )


# =====================================================
# AUTOMATIC LIMIT FOR A STATION
# =====================================================
def get_basin_target_limit(
    sims,
    normalized=False,
    margin=1.25,
):
    """
    Calculate an automatic diagram limit using all HBV
    and GR4J results available for one station.
    """

    values_for_limit = []

    for label, values in sims.items():

        bias, crmse, rmse, observed_std = target_stats(
            obs=values["obs"],
            sim=values["sim"],
            normalized=normalized,
        )

        if np.isfinite(bias):

            values_for_limit.append(
                abs(bias)
            )

        if np.isfinite(crmse):

            values_for_limit.append(
                abs(crmse)
            )

        if np.isfinite(rmse):

            values_for_limit.append(
                abs(rmse)
            )

    if len(values_for_limit) == 0:

        return 1.0

    limit = (
        max(values_for_limit)
        * margin
    )

    if (
        not np.isfinite(limit)
        or limit <= 0
    ):

        limit = 1.0

    return limit


# =====================================================
# GENERATE AXIS TICKS SAFELY
# =====================================================
def generate_ticks(
    limits,
    step,
):
    """
    Generate tick values while avoiding floating-point
    endpoint problems.
    """

    if (
        limits is None
        or step is None
        or step <= 0
    ):

        return None

    start_value = float(
        limits[0]
    )

    end_value = float(
        limits[1]
    )

    number_of_steps = int(
        np.floor(
            (
                end_value
                - start_value
            )
            / step
            + 1e-9
        )
    )

    ticks = (
        start_value
        + np.arange(
            number_of_steps + 1
        )
        * step
    )

    if not np.isclose(
        ticks[-1],
        end_value,
    ):

        ticks = np.append(
            ticks,
            end_value,
        )

    return ticks


# =====================================================
# FORMAT AXIS TICK LABELS
# =====================================================
def format_tick_labels(values):
    """
    Format ticks cleanly:

    1.0  -> 1
    0.5  -> 0.5
    0.25 -> 0.25
    """

    labels = []

    for value in values:

        if np.isclose(
            value,
            round(value),
        ):

            labels.append(
                f"{int(round(value))}"
            )

        else:

            labels.append(
                f"{value:.2f}"
                .rstrip("0")
                .rstrip(".")
            )

    return labels


# =====================================================
# GENERATE VISIBLE RMSE CIRCLE RADII
# =====================================================
def generate_visible_rmse_radii(
    x_limits,
    y_limits,
    rmse_step,
):
    """
    Generate RMSE-circle radii that intersect the
    currently visible subplot.

    Each RMSE circle is centered at the perfect model:

        Bias = 0
        CRMSE = 0

    The full circle equation is:

        RMSE² = Bias² + CRMSE²

    Since the displayed y-axis may begin above zero,
    only the visible upper sections are drawn.
    """

    if (
        x_limits is None
        or y_limits is None
    ):

        return np.array([])

    if (
        rmse_step is None
        or rmse_step <= 0
    ):

        return np.array([])

    x_min = float(
        x_limits[0]
    )

    x_max = float(
        x_limits[1]
    )

    y_min = float(
        y_limits[0]
    )

    y_max = float(
        y_limits[1]
    )

    # A circle must have a radius at least equal to
    # y_min to intersect the visible y-axis range.
    first_radius = (
        np.ceil(
            y_min
            / rmse_step
            - 1e-10
        )
        * rmse_step
    )

    # Maximum distance between the origin and any
    # visible upper corner of the subplot.
    max_abs_x = max(
        abs(x_min),
        abs(x_max),
    )

    maximum_radius = np.sqrt(
        max_abs_x ** 2
        + y_max ** 2
    )

    radii = np.arange(
        first_radius,
        maximum_radius
        + rmse_step * 0.5,
        rmse_step,
    )

    return radii


# =====================================================
# DRAW VISIBLE RMSE CIRCLES
# =====================================================
def draw_visible_rmse_circles(
    ax,
    x_limits,
    y_limits,
    rmse_step,
):
    """
    Draw only the visible sections of the RMSE circles.

    This method works even when the subplot does not
    include the origin (0, 0).
    """

    if (
        x_limits is None
        or y_limits is None
    ):

        return

    x_min = float(
        x_limits[0]
    )

    x_max = float(
        x_limits[1]
    )

    y_min = float(
        y_limits[0]
    )

    y_max = float(
        y_limits[1]
    )

    radii = generate_visible_rmse_radii(
        x_limits=x_limits,
        y_limits=y_limits,
        rmse_step=rmse_step,
    )

    if len(radii) == 0:

        return

    # Dense coordinates produce smooth curves.
    x_circle = np.linspace(
        x_min,
        x_max,
        3000,
    )

    for radius in radii:

        y_circle = np.full(
            x_circle.shape,
            np.nan,
            dtype=float,
        )

        inside_circle = (
            np.abs(x_circle)
            <= radius
        )

        y_circle[
            inside_circle
        ] = np.sqrt(
            np.maximum(
                radius ** 2
                - x_circle[
                    inside_circle
                ] ** 2,
                0.0,
            )
        )

        visible_part = (
            np.isfinite(y_circle)
            & (y_circle >= y_min)
            & (y_circle <= y_max)
        )

        if not np.any(
            visible_part
        ):

            continue

        y_visible = np.where(
            visible_part,
            y_circle,
            np.nan,
        )

        ax.plot(
            x_circle,
            y_visible,
            color=RMSE_CIRCLE_COLOR,
            linestyle=RMSE_CIRCLE_LINESTYLE,
            linewidth=RMSE_CIRCLE_LINEWIDTH,
            alpha=RMSE_CIRCLE_ALPHA,
            zorder=2,
        )

        if not SHOW_RMSE_LABELS:

            continue

        # Select only the right half of the visible arc.
        positive_visible_indices = np.where(
            visible_part
            & (x_circle >= 0)
        )[0]

        if len(
            positive_visible_indices
        ) == 0:

            continue

        # Place the label slightly to the right of the
        # middle of the visible arc.
        relative_position = 0.65

        label_position = int(
            relative_position
            * (
                len(
                    positive_visible_indices
                )
                - 1
            )
        )

        label_index = (
            positive_visible_indices[
                label_position
            ]
        )

        label_x = x_circle[
            label_index
        ]

        label_y = y_circle[
            label_index
        ]

        ax.text(
            label_x,
            label_y,
            f"{radius:g}",
            fontsize=RMSE_LABEL_SIZE,
            color="dimgray",
            ha="left",
            va="bottom",
            rotation=25,
            zorder=3,
        )


# =====================================================
# DRAW ONE TARGET DIAGRAM
# =====================================================
def draw_target_diagram(
    ax,
    sims,
    normalized=False,
    x_limits=None,
    x_ticks=None,
    y_limits=None,
    y_ticks=None,
    rmse_step=None,
):
    """
    Draw one Target diagram containing both models.

    HBV:
        circle

    GR4J:
        upward triangle

    Marker color:
        precipitation dataset
    """

    automatic_limit = get_basin_target_limit(
        sims=sims,
        normalized=normalized,
        margin=TARGET_MARGIN,
    )

    if x_limits is None:

        x_limits = (
            -automatic_limit,
            automatic_limit,
        )

    if y_limits is None:

        y_limits = (
            0,
            automatic_limit,
        )

    # Set limits before drawing the RMSE curves.
    ax.set_xlim(
        x_limits
    )

    ax.set_ylim(
        y_limits
    )

    # -----------------------------------------------
    # Grid
    # -----------------------------------------------
    ax.grid(
        True,
        linestyle=":",
        linewidth=0.6,
        alpha=0.55,
        zorder=0,
    )

    # -----------------------------------------------
    # Visible RMSE-circle sections
    # -----------------------------------------------
    draw_visible_rmse_circles(
        ax=ax,
        x_limits=x_limits,
        y_limits=y_limits,
        rmse_step=rmse_step,
    )

    # -----------------------------------------------
    # Zero-reference lines
    #
    # The horizontal line y=0 is outside most of the
    # station-specific panels, but it is kept for panels
    # whose y-axis includes zero.
    # -----------------------------------------------
    ax.axvline(
        x=0,
        color="black",
        linewidth=0.9,
        zorder=4,
    )

    if (
        y_limits[0] <= 0
        <= y_limits[1]
    ):

        ax.axhline(
            y=0,
            color="black",
            linewidth=0.9,
            zorder=4,
        )

    # -----------------------------------------------
    # Perfect reference point
    #
    # Plot it only when the origin is visible.
    # -----------------------------------------------
    origin_is_visible = (
        x_limits[0] <= 0 <= x_limits[1]
        and y_limits[0] <= 0 <= y_limits[1]
    )

    if origin_is_visible:

        ax.scatter(
            0,
            0,
            marker="X",
            s=90,
            color="black",
            edgecolor="white",
            linewidth=0.5,
            zorder=8,
            clip_on=True,
        )

    plotted_datasets = set()
    plotted_models = set()

    # -----------------------------------------------
    # Plot HBV and GR4J results
    # -----------------------------------------------
    for label, values in sims.items():

        model_name, dataset_name = (
            parse_simulation_label(
                label
            )
        )

        if (
            model_name is None
            or dataset_name is None
        ):

            continue

        bias, crmse, rmse, observed_std = target_stats(
            obs=values["obs"],
            sim=values["sim"],
            normalized=normalized,
        )

        if (
            not np.isfinite(bias)
            or not np.isfinite(crmse)
        ):

            continue

        marker = model_markers[
            model_name
        ]

        marker_size = model_marker_sizes[
            model_name
        ]

        color = dataset_colors.get(
            dataset_name,
            "black",
        )

        ax.scatter(
            bias,
            crmse,
            s=marker_size,
            marker=marker,
            facecolor=color,
            edgecolor="black",
            linewidth=MARKER_EDGE_WIDTH,
            alpha=0.95,
            zorder=6,
            clip_on=True,
        )

        plotted_datasets.add(
            dataset_name
        )

        plotted_models.add(
            model_name
        )

    # -----------------------------------------------
    # X-axis ticks
    # -----------------------------------------------
    if x_ticks is not None:

        ax.set_xticks(
            x_ticks
        )

        ax.set_xticklabels(
            format_tick_labels(
                x_ticks
            ),
            rotation=30,
            ha="right",
            rotation_mode="anchor",
        )

    # -----------------------------------------------
    # Y-axis ticks
    # -----------------------------------------------
    if y_ticks is not None:

        ax.set_yticks(
            y_ticks
        )

        ax.set_yticklabels(
            format_tick_labels(
                y_ticks
            )
        )

    # Different stations use different axis ranges,
    # so the automatic aspect ratio is more readable.
    ax.set_aspect(
        "auto"
    )

    # -----------------------------------------------
    # Axis labels
    # -----------------------------------------------
    if normalized:

        ax.set_xlabel(
            "Normalized Bias",
            fontsize=10,
            fontweight="bold",
        )

        ax.set_ylabel(
            "Normalized Centered RMSE",
            fontsize=10,
            fontweight="bold",
        )

    else:

        ax.set_xlabel(
            "Bias",
            fontsize=10,
            fontweight="bold",
        )

        ax.set_ylabel(
            "Centered RMSE",
            fontsize=10,
            fontweight="bold",
        )

    ax.tick_params(
        axis="both",
        labelsize=8,
    )

    return (
        plotted_datasets,
        plotted_models,
    )


# =====================================================
# LOAD ALL HBV AND GR4J EXCEL FILES
# =====================================================
simulations = {}

folders = sorted(
    HYDRO_SIM_DIR.glob("*_bassin")
)

for folder_path in folders:

    folder = folder_path.name

    model = folder.split(
        "_"
    )[0]

    if model not in model_order:

        print(
            f"Skipping unknown model folder: {folder}"
        )

        continue

    dataset_raw = (
        folder
        .replace(
            f"{model}_",
            "",
        )
        .replace(
            "_bassin",
            "",
        )
    )

    dataset_name = name_mapping.get(
        dataset_raw,
        dataset_raw,
    )

    files = sorted(
        folder_path.glob("*.xlsx")
    )

    print(
        f"Processing {folder}: "
        f"{len(files)} Excel files"
    )

    for file in files:

        try:

            df = pd.read_excel(
                file
            )

            if (
                "Date" not in df.columns
                or "Qobs" not in df.columns
            ):

                print(
                    f"Missing Date or Qobs in: {file}"
                )

                continue

            if model not in df.columns:

                print(
                    f"Missing simulated column "
                    f"'{model}' in: {file}"
                )

                continue

            aligned = align_qobs_qsim(
                df=df,
                model=model,
            )

            aligned = filter_period(
                df=aligned,
                start_date=START_DATE,
                end_date=END_DATE,
            )

            if len(aligned) < 2:

                print(
                    "Not enough aligned values in "
                    f"the selected period for: {file}"
                )

                continue

            basin = (
                file.stem
                .replace(
                    "simulated_b_",
                    "",
                )
            )

            if basin not in simulations:

                simulations[basin] = {}

            simulation_label = (
                f"{model}_{dataset_name}"
            )

            simulations[basin][
                simulation_label
            ] = {
                "obs": aligned[
                    "Qobs"
                ].to_numpy(),

                "sim": aligned[
                    "Qsim"
                ].to_numpy(),
            }

        except Exception as error:

            print(
                f"Error while reading {file}: "
                f"{error}"
            )


# =====================================================
# ORDER THE STATIONS
# =====================================================
def get_ordered_basins(
    simulations,
    requested_order,
):
    """
    Keep only the requested nine stations and place
    them in the specified order.
    """

    available_basins = list(
        simulations.keys()
    )

    ordered = [
        basin
        for basin in requested_order
        if basin in available_basins
    ]

    missing_requested = [
        basin
        for basin in requested_order
        if basin not in available_basins
    ]

    if len(missing_requested) > 0:

        print(
            "Requested stations not found:",
            missing_requested,
        )

    return ordered


# =====================================================
# PERIOD TEXT AND OUTPUT FILENAME TAG
# =====================================================
def get_period_information(
    start_date,
    end_date,
):
    if (
        start_date is not None
        and end_date is not None
    ):

        period_tag = (
            f"{start_date}_{end_date}"
            .replace(
                "-",
                "",
            )
        )

        period_text = (
            f"{start_date} to {end_date}"
        )

    elif start_date is not None:

        period_tag = (
            f"from_{start_date}"
            .replace(
                "-",
                "",
            )
        )

        period_text = (
            f"From {start_date}"
        )

    elif end_date is not None:

        period_tag = (
            f"until_{end_date}"
            .replace(
                "-",
                "",
            )
        )

        period_text = (
            f"Until {end_date}"
        )

    else:

        period_tag = "full_period"
        period_text = "Full period"

    return (
        period_tag,
        period_text,
    )


# =====================================================
# PLOT HBV AND GR4J IN ONE FIGURE
# =====================================================
def plot_both_models(
    simulations,
):
    """
    Create one 3 x 3 figure containing both HBV and
    GR4J for every station.
    """

    if len(simulations) == 0:

        print(
            "No simulation data were found."
        )

        return

    basins = get_ordered_basins(
        simulations=simulations,
        requested_order=BASIN_ORDER,
    )

    if len(basins) == 0:

        print(
            "None of the requested stations were found."
        )

        return

    number_of_basins = len(
        basins
    )

    columns = NUMBER_OF_COLUMNS

    rows = math.ceil(
        number_of_basins
        / columns
    )

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(
            5.2 * columns,
            3.8 * rows,
        ),
        squeeze=False,
    )

    axes = axes.flatten()

    all_plotted_datasets = set()
    all_plotted_models = set()

    # -----------------------------------------------
    # Draw every station
    # -----------------------------------------------
    for index, basin in enumerate(
        basins
    ):

        ax = axes[index]

        station_settings = (
            STATION_AXIS_SETTINGS.get(
                basin,
                {},
            )
        )

        station_x_limits = (
            station_settings.get(
                "xlim"
            )
        )

        station_y_limits = (
            station_settings.get(
                "ylim"
            )
        )

        station_x_step = (
            station_settings.get(
                "xstep"
            )
        )

        station_y_step = (
            station_settings.get(
                "ystep"
            )
        )

        station_rmse_step = (
            station_settings.get(
                "rmse_step",
                station_y_step,
            )
        )

        station_x_ticks = generate_ticks(
            limits=station_x_limits,
            step=station_x_step,
        )

        station_y_ticks = generate_ticks(
            limits=station_y_limits,
            step=station_y_step,
        )

        plotted_datasets, plotted_models = (
            draw_target_diagram(
                ax=ax,
                sims=simulations[basin],
                normalized=NORMALIZED_TARGET,
                x_limits=station_x_limits,
                x_ticks=station_x_ticks,
                y_limits=station_y_limits,
                y_ticks=station_y_ticks,
                rmse_step=station_rmse_step,
            )
        )

        all_plotted_datasets.update(
            plotted_datasets
        )

        all_plotted_models.update(
            plotted_models
        )

        ax.set_title(
            basin,
            fontsize=11,
            fontweight="bold",
            pad=4,
        )

    # -----------------------------------------------
    # Remove unused subplots
    # -----------------------------------------------
    for index in range(
        number_of_basins,
        len(axes),
    ):

        fig.delaxes(
            axes[index]
        )

    # =================================================
    # DATASET COLOR LEGEND
    # =================================================
    dataset_legend_handles = []
    dataset_legend_labels = []

    for dataset_name in desired_dataset_order:

        if dataset_name not in all_plotted_datasets:

            continue

        handle = Line2D(
            [0],
            [0],
            linestyle="None",
            marker="o",
            markersize=7,
            markerfacecolor=dataset_colors[
                dataset_name
            ],
            markeredgecolor="black",
            markeredgewidth=0.6,
            label=dataset_name,
        )

        dataset_legend_handles.append(
            handle
        )

        dataset_legend_labels.append(
            dataset_name
        )

    # =================================================
    # HYDROLOGICAL MODEL LEGEND
    # =================================================
    model_legend_handles = []
    model_legend_labels = []

    for model_name in model_order:

        if model_name not in all_plotted_models:

            continue

        if model_name == "HBV":

            legend_marker_size = 8

        else:

            legend_marker_size = 9

        handle = Line2D(
            [0],
            [0],
            linestyle="None",
            marker=model_markers[
                model_name
            ],
            markersize=legend_marker_size,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=0.9,
            label=model_name,
        )

        model_legend_handles.append(
            handle
        )

        model_legend_labels.append(
            model_name
        )

    # The perfect-model reference is included in the
    # legend even when the origin is outside the visible
    # station-specific y-axis ranges.
    reference_handle = Line2D(
        [0],
        [0],
        linestyle="None",
        marker="X",
        markersize=8,
        markerfacecolor="black",
        markeredgecolor="black",
        label="Reference",
    )

    model_legend_handles.append(
        reference_handle
    )

    model_legend_labels.append(
        "Reference"
    )

    # =================================================
    # ADD DATASET LEGEND
    # =================================================
    if len(dataset_legend_handles) > 0:

        dataset_legend = fig.legend(
            dataset_legend_handles,
            dataset_legend_labels,
            loc="upper center",
            bbox_to_anchor=(
                0.5,
                0.925,
            ),
            ncol=len(
                dataset_legend_handles
            ),
            fontsize=11,
            frameon=False,
            columnspacing=1.25,
            handletextpad=0.4,
            title="Precipitation datasets",
            title_fontsize=11,
        )

        fig.add_artist(
            dataset_legend
        )

    # =================================================
    # ADD HYDROLOGICAL MODEL LEGEND
    # =================================================
    if len(model_legend_handles) > 0:

        fig.legend(
            model_legend_handles,
            model_legend_labels,
            loc="upper center",
            bbox_to_anchor=(
                0.5,
                0.865,
            ),
            ncol=len(
                model_legend_handles
            ),
            fontsize=11,
            frameon=False,
            columnspacing=1.8,
            handletextpad=0.5,
            title="Hydrological models",
            title_fontsize=11,
        )

    # =================================================
    # PERIOD INFORMATION
    # =================================================
    period_tag, period_text = get_period_information(
        start_date=START_DATE,
        end_date=END_DATE,
    )

    if NORMALIZED_TARGET:

        diagram_title = (
            "Normalized Target Diagram"
        )

        normalization_tag = (
            "normalized"
        )

    else:

        diagram_title = (
            "Target Diagram"
        )

        normalization_tag = (
            "original_units"
        )

    # =================================================
    # FIGURE TITLE
    # =================================================
    fig.suptitle(
        f"{diagram_title} of Simulated Runoff – "
        f"HBV and GR4J\n"
        f"Period: {period_text}",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )

    # =================================================
    # FIGURE LAYOUT
    # =================================================
    plt.subplots_adjust(
        left=0.06,
        right=0.98,
        bottom=0.06,
        top=0.79,
        wspace=0.22,
        hspace=0.35,
    )

    # =================================================
    # SAVE THE FIGURE
    # =================================================
    output_name = (
        f"target_diagram_runoff_"
        f"HBV_GR4J_"
        f"{period_tag}_"
        f"{normalization_tag}.png"
    )

    output_figure = (
        FIGURE_DIR
        / output_name
    )

    fig.savefig(
        output_figure,
        dpi=700,
        bbox_inches="tight",
    )

    plt.show()

    print(
        f"Saved: {output_figure}"
    )


# =====================================================
# RUN
# =====================================================
plot_both_models(
    simulations=simulations,
)
