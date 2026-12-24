#!/usr/bin/env python3
"""Daily precipitation interpolation using two-stage universal kriging.

Method:
1) universal kriging of precipitation amounts with linear drift (1, x, y);
2) universal kriging of a wet/dry indicator;
3) amount × wet/dry mask.

If the kriging procedure cannot be completed reliably for a given day,
Inverse Distance Weighting (IDW) is used as a fallback.

How to run:
To process the complete 1979-2014 period, submit the SLURM job array
from the parent folder:

    sbatch scripts/training/kriging/run_kg.sh

Each SLURM array task processes one year and generates the corresponding
yearly NetCDF file.

"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from scipy.linalg import solve
from scipy.optimize import curve_fit
from scipy.spatial.distance import cdist


# ==========================================================
# CONSTANTS
# ==========================================================

LAT_MIN, LAT_MAX = 21.0, 37.0
LON_MIN, LON_MAX = -17.0, 0.0

RESOLUTION = 0.1

# Variogram
N_BINS = 10
MIN_PAIRS_PER_BIN = 2

# Wet/dry classification threshold
WET_THRESHOLD = 0.5

# Minimum observations required for kriging
MIN_STATIONS_KRIGING = 5

# Minimum number of wet stations required
# before indicator kriging is attempted
MIN_RAINY_STATIONS_BINARY = 2

# Maximum allowed condition number
CONDITION_LIMIT = 1.0e12

# IDW fallback power
IDW_POWER = 2.0


DEFAULT_STATIONS_TO_REMOVE = [
    "LARRACHE DPE",
    "AFGHAL",
    "OUJDA HAMRI",
    "BOUARFA",
    "SIDI MOKHEFI",
    "TAGHZOUTE",
    "NOUASSER",
    "MARRAKECH1",
    "AGADIR-MASSIRA",
    "GUELMIM",
]


# ==========================================================
# LOAD STATION DATA
# ==========================================================

def load_station_data(
    file_path: str | Path,
    stations_to_remove: list[str],
) -> pd.DataFrame:
    """Load and prepare station precipitation data."""

    logging.info(
        "Loading station data from %s",
        file_path,
    )

    df = pd.read_csv(
        file_path
    )

    df["Date"] = pd.to_datetime(
        df["Date"]
    )


    # ------------------------------------------------------
    # Remove validation stations
    # unless --keep_validation_stations is used
    # ------------------------------------------------------

    if stations_to_remove:

        df = df[
            ~df["Station"].isin(
                stations_to_remove
            )
        ]

    logging.info(
        "Station data loaded: %d observations",
        len(df),
    )

    logging.info(
        "Number of stations: %d",
        df["Station"].nunique(),
    )

    return df


# ==========================================================
# GRID
# ==========================================================

def generate_grid() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Generate the interpolation grid."""

    logging.info(
        "Generating interpolation grid"
    )

    lats = np.arange(
        LAT_MIN,
        LAT_MAX + RESOLUTION,
        RESOLUTION,
    )

    lons = np.arange(
        LON_MIN,
        LON_MAX + RESOLUTION,
        RESOLUTION,
    )

    grid = (
        np.array(
            np.meshgrid(
                lats,
                lons,
            )
        )
        .T
        .reshape(
            -1,
            2,
        )
    )

    logging.info(
        "Grid generated: %d points",
        len(grid),
    )

    logging.info(
        "Latitude points: %d",
        len(lats),
    )

    logging.info(
        "Longitude points: %d",
        len(lons),
    )

    return (
        grid,
        lats,
        lons,
    )


# ==========================================================
# IDW
# ==========================================================

def idw_interpolation(
    unknown_coords: np.ndarray,
    known_coords: np.ndarray,
    known_values: np.ndarray,
    power: float = IDW_POWER,
) -> np.ndarray:
    """Inverse Distance Weighting interpolation.

    Weight:

        w_i = 1 / d_i**power

    """

    if len(known_coords) == 0:

        raise ValueError(
            "No stations available for IDW interpolation."
        )

    if len(known_coords) != len(known_values):

        raise ValueError(
            "Number of station coordinates and values "
            "does not match."
        )

    distances = cdist(
        unknown_coords,
        known_coords,
    )

    predictions = np.zeros(
        len(unknown_coords),
        dtype=float,
    )

    for i in range(
        len(unknown_coords)
    ):

        d = distances[i]

        # --------------------------------------------------
        # Exact station position
        # --------------------------------------------------

        exact = (
            d <= 1.0e-12
        )

        if np.any(exact):

            predictions[i] = (
                known_values[
                    np.where(exact)[0][0]
                ]
            )

            continue

        # --------------------------------------------------
        # IDW weights
        # --------------------------------------------------

        weights = (
            1.0
            / (
                d ** power
            )
        )

        weight_sum = np.sum(
            weights
        )

        if (
            not np.isfinite(weight_sum)
            or weight_sum <= 0
        ):

            predictions[i] = np.nan

        else:

            predictions[i] = (
                np.sum(
                    weights
                    * known_values
                )
                / weight_sum
            )

    return predictions


# ==========================================================
# IDW FALLBACK
# ==========================================================

def perform_idw_fallback(
    grid: np.ndarray,
    day: pd.DataFrame,
    lats: np.ndarray,
    lons: np.ndarray,
    reason: str,
) -> np.ndarray:
    """Generate a daily field with IDW after kriging failure."""

    logging.warning(
        "Using IDW fallback. Reason: %s",
        reason,
    )

    fallback_data = day.dropna(
        subset=[
            "Latitude",
            "Longitude",
            "Precipitation",
        ]
    ).copy()

    if fallback_data.empty:

        raise ValueError(
            "IDW fallback failed: "
            "no valid stations available."
        )

    known_coords = fallback_data[
        [
            "Latitude",
            "Longitude",
        ]
    ].values

    known_values = fallback_data[
        "Precipitation"
    ].values

    logging.info(
        "IDW stations available: %d",
        len(known_coords),
    )

    logging.info(
        "IDW power: %.1f",
        IDW_POWER,
    )

    predictions = idw_interpolation(
        grid,
        known_coords,
        known_values,
        power=IDW_POWER,
    )

    if not np.all(
        np.isfinite(
            predictions
        )
    ):

        raise ValueError(
            "IDW prediction contains NaN or Inf."
        )

    # Precipitation cannot be negative
    predictions = np.maximum(
        predictions,
        0,
    )

    result = predictions.reshape(
        (
            len(lats),
            len(lons),
        )
    )

    logging.info(
        "IDW fallback successful. "
        "Output range: %.3f - %.3f",
        np.nanmin(result),
        np.nanmax(result),
    )

    return result


# ==========================================================
# VARIOGRAM MODEL
# ==========================================================

def exponential_model(
    h: np.ndarray,
    nugget: float,
    range_: float,
    sill: float,
) -> np.ndarray:
    """Exponential variogram model."""

    return (
        nugget
        + (
            sill
            - nugget
        )
        * (
            1
            - np.exp(
                -h
                / range_
            )
        )
    )


# ==========================================================
# DRIFT
# ==========================================================

def basis_functions(
    coords: np.ndarray,
) -> np.ndarray:
    """Linear spatial trend: constant + x + y."""

    x = coords[:, 0]
    y = coords[:, 1]

    return np.vstack(
        (
            np.ones_like(x),
            x,
            y,
        )
    ).T


# ==========================================================
# EXPERIMENTAL VARIOGRAM
# ==========================================================

def experimental_variogram(
    coords: np.ndarray,
    values: np.ndarray,
    num_bins: int = N_BINS,
    min_pairs: int = MIN_PAIRS_PER_BIN,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    """Calculate the experimental variogram."""

    if len(coords) < 2:

        raise ValueError(
            "Fewer than two stations available."
        )

    # ------------------------------------------------------
    # Distance matrix
    # ------------------------------------------------------

    distances_matrix = cdist(
        coords,
        coords,
    )

    # ------------------------------------------------------
    # Pairwise squared differences
    # ------------------------------------------------------

    differences_matrix = cdist(
        values[:, None],
        values[:, None],
        lambda u, v: (
            u - v
        ) ** 2,
    )

    upper = np.triu_indices_from(
        distances_matrix,
        k=1,
    )

    distances = (
        distances_matrix[
            upper
        ]
    )

    differences = (
        differences_matrix[
            upper
        ]
        / 2.0
    )

    if len(distances) == 0:

        raise ValueError(
            "No station pairs available."
        )

    if np.allclose(
        values,
        values[0],
    ):

        raise ValueError(
            "All station values are identical."
        )

    # ------------------------------------------------------
    # Distance bins
    # ------------------------------------------------------

    bins = np.linspace(
        0,
        np.max(
            distances
        ),
        num_bins + 1,
    )

    bin_centers = []
    gamma = []

    for i in range(
        len(bins) - 1
    ):

        mask = (
            (
                distances
                >= bins[i]
            )
            &
            (
                distances
                < bins[i + 1]
            )
        )

        count = int(
            np.sum(
                mask
            )
        )

        # Keep only bins with enough pairs
        if count >= min_pairs:

            bin_centers.append(
                (
                    bins[i]
                    + bins[i + 1]
                )
                / 2.0
            )

            gamma.append(
                np.mean(
                    differences[
                        mask
                    ]
                )
            )

    bin_centers = np.asarray(
        bin_centers
    )

    gamma = np.asarray(
        gamma
    )

    # At least 3 variogram points are needed
    if len(bin_centers) < 3:

        raise ValueError(
            "Too few valid variogram bins: "
            f"{len(bin_centers)}"
        )

    if not np.all(
        np.isfinite(
            bin_centers
        )
    ):

        raise ValueError(
            "Non-finite variogram distances."
        )

    if not np.all(
        np.isfinite(
            gamma
        )
    ):

        raise ValueError(
            "Non-finite variogram values."
        )

    if np.allclose(
        gamma,
        0,
    ):

        raise ValueError(
            "Experimental variogram "
            "is approximately zero."
        )

    return (
        bin_centers,
        gamma,
    )


# ==========================================================
# FIT VARIOGRAM
# ==========================================================

def fit_variogram_model(
    distances: np.ndarray,
    gamma: np.ndarray,
    model: str = "exponential",
) -> tuple[
    float,
    float,
    float,
]:
    """Fit the exponential model to an experimental variogram."""

    if len(distances) < 3:

        raise ValueError(
            "Too few points for variogram fitting."
        )

    if len(gamma) < 3:

        raise ValueError(
            "Too few gamma values for variogram fitting."
        )

    if not np.all(
        np.isfinite(
            distances
        )
    ):

        raise ValueError(
            "Non-finite distances."
        )

    if not np.all(
        np.isfinite(
            gamma
        )
    ):

        raise ValueError(
            "Non-finite variogram values."
        )

    if np.allclose(
        gamma,
        0,
    ):

        raise ValueError(
            "Experimental variogram is approximately zero."
        )

    params, _ = curve_fit(
        exponential_model,
        distances,
        gamma,
        bounds=(
            [
                0,
                1.0e-10,
                1.0e-10,
            ],
            [
                np.inf,
                np.max(
                    distances
                ),
                np.inf,
            ],
        ),
        max_nfev=10000,
    )

    nugget, range_, sill = params

    if not np.all(
        np.isfinite(
            params
        )
    ):

        raise ValueError(
            "Non-finite fitted variogram parameters."
        )

    if range_ <= 0:

        raise ValueError(
            "Fitted variogram range <= 0."
        )

    if sill <= 0:

        raise ValueError(
            "Fitted variogram sill <= 0."
        )

    logging.info(
        "Variogram parameters: "
        "nugget=%.6f range=%.6f sill=%.6f",
        nugget,
        range_,
        sill,
    )

    return (
        float(nugget),
        float(range_),
        float(sill),
    )


# ==========================================================
# KRIGING SYSTEM
# ==========================================================

def kriging_system(
    coords: np.ndarray,
    values: np.ndarray,
    variogram_model,
    nugget: float,
    range_: float,
    sill: float,
):
    """Solve the Universal Kriging system."""

    n = coords.shape[0]

    # ------------------------------------------------------
    # Minimum station requirement
    # ------------------------------------------------------

    if n < MIN_STATIONS_KRIGING:

        raise ValueError(
            f"Only {n} stations available; "
            f"minimum required is "
            f"{MIN_STATIONS_KRIGING}."
        )

    # ------------------------------------------------------
    # Pairwise distances
    # ------------------------------------------------------

    H = cdist(
        coords,
        coords,
    )

    # ------------------------------------------------------
    # Variogram matrix
    # ------------------------------------------------------

    Gamma = variogram_model(
        H,
        nugget,
        range_,
        sill,
    )

    # ------------------------------------------------------
    # Linear spatial drift
    # ------------------------------------------------------

    F = basis_functions(
        coords
    )

    # ------------------------------------------------------
    # Check drift rank
    # ------------------------------------------------------

    rank_F = np.linalg.matrix_rank(
        F
    )

    if rank_F < F.shape[1]:

        raise ValueError(
            "Basis matrix F is rank deficient: "
            f"rank={rank_F}, "
            f"required={F.shape[1]}."
        )

    # ------------------------------------------------------
    # Augmented Universal Kriging matrix
    # ------------------------------------------------------

    A = np.block(
        [
            [
                Gamma,
                F,
            ],
            [
                F.T,
                np.zeros(
                    (
                        F.shape[1],
                        F.shape[1],
                    )
                ),
            ],
        ]
    )

    # ------------------------------------------------------
    # Right-hand side
    # ------------------------------------------------------

    b = np.concatenate(
        [
            values,
            np.zeros(
                F.shape[1]
            ),
        ]
    )

    # ------------------------------------------------------
    # Check finite matrix values
    # ------------------------------------------------------

    if not np.all(
        np.isfinite(
            A
        )
    ):

        raise ValueError(
            "Kriging matrix contains NaN or Inf."
        )

    # ------------------------------------------------------
    # Condition number
    # ------------------------------------------------------

    condition_number = np.linalg.cond(
        A
    )

    if not np.isfinite(
        condition_number
    ):

        raise ValueError(
            "Kriging condition number "
            "is not finite."
        )

    if (
        condition_number
        > CONDITION_LIMIT
    ):

        raise ValueError(
            "Ill-conditioned kriging matrix: "
            f"condition number = "
            f"{condition_number:.3e}"
        )

    logging.info(
        "Kriging condition number: %.3e",
        condition_number,
    )

    # ------------------------------------------------------
    # Solve
    # ------------------------------------------------------

    weights = solve(
        A,
        b,
    )

    if not np.all(
        np.isfinite(
            weights
        )
    ):

        raise ValueError(
            "Kriging weights contain NaN or Inf."
        )

    return (
        weights[:n],
        weights[n:],
    )


# ==========================================================
# KRIGING PREDICTION
# ==========================================================

def predict(
    unknown_coords: np.ndarray,
    known_coords: np.ndarray,
    known_values: np.ndarray,
    weights,
    variogram_model,
    nugget: float,
    range_: float,
    sill: float,
) -> np.ndarray:
    """Predict precipitation amount at grid locations."""

    dist = cdist(
        unknown_coords,
        known_coords,
    )

    Gamma_star = variogram_model(
        dist,
        nugget,
        range_,
        sill,
    )

    F_star = basis_functions(
        unknown_coords
    )

    predictions = (
        Gamma_star
        @ weights[0]
        +
        F_star
        @ weights[1]
    )

    if not np.all(
        np.isfinite(
            predictions
        )
    ):

        raise ValueError(
            "Precipitation predictions "
            "contain NaN or Inf."
        )

    return predictions


# ==========================================================
# INDICATOR KRIGING
# ==========================================================

def predict_indicator(
    unknown_coords: np.ndarray,
    known_coords: np.ndarray,
    known_values: np.ndarray,
    weights,
    variogram_model,
    nugget: float,
    range_: float,
    sill: float,
    threshold: float = WET_THRESHOLD,
) -> np.ndarray:
    """Predict wet/dry indicator using Universal Kriging."""

    dist = cdist(
        unknown_coords,
        known_coords,
    )

    Gamma_star = variogram_model(
        dist,
        nugget,
        range_,
        sill,
    )

    F_star = basis_functions(
        unknown_coords
    )

    probabilities = (
        Gamma_star
        @ weights[0]
        +
        F_star
        @ weights[1]
    )

    if not np.all(
        np.isfinite(
            probabilities
        )
    ):

        raise ValueError(
            "Indicator predictions "
            "contain NaN or Inf."
        )

    binary_predictions = np.where(
        probabilities >= threshold,
        1,
        0,
    )

    return binary_predictions


# ==========================================================
# INTERPOLATE ONE DAY
# ==========================================================

def interpolate_day(
    day: pd.DataFrame,
    grid: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    wet_threshold: float,
) -> np.ndarray:
    """Interpolate precipitation for one day."""

    # ------------------------------------------------------
    # Keep only valid values
    # ------------------------------------------------------

    day = day.dropna(
        subset=[
            "Latitude",
            "Longitude",
            "Precipitation",
        ]
    ).copy()

    n_stations = len(
        day
    )

    if n_stations == 0:

        raise ValueError(
            "No valid station observations."
        )

    n_rainy = int(
        np.sum(
            day[
                "Precipitation"
            ].values > 0
        )
    )

    n_dry = int(
        np.sum(
            day[
                "Precipitation"
            ].values == 0
        )
    )

    logging.info(
        "Stations: %d | rainy: %d | dry: %d",
        n_stations,
        n_rainy,
        n_dry,
    )

    # ------------------------------------------------------
    # Completely dry day
    # ------------------------------------------------------

    if (
        day[
            "Precipitation"
        ].sum()
        == 0
    ):

        logging.info(
            "All stations dry: "
            "filling grid with zeros."
        )

        return np.zeros(
            (
                len(lats),
                len(lons),
            )
        )

    # ------------------------------------------------------
    # Minimum number of stations
    # ------------------------------------------------------

    if (
        n_stations
        < MIN_STATIONS_KRIGING
    ):

        reason = (
            f"Only {n_stations} stations; "
            f"minimum required = "
            f"{MIN_STATIONS_KRIGING}"
        )

        return perform_idw_fallback(
            grid,
            day,
            lats,
            lons,
            reason,
        )

    # ------------------------------------------------------
    # Station coordinates and precipitation
    # ------------------------------------------------------

    known_coords = day[
        [
            "Latitude",
            "Longitude",
        ]
    ].values

    known_values = day[
        "Precipitation"
    ].values

    known_binary_values = (
        known_values > 0
    ).astype(
        float
    )

    # ======================================================
    # 1. PRECIPITATION AMOUNT
    # ======================================================

    try:

        distances, gamma = (
            experimental_variogram(
                known_coords,
                known_values,
            )
        )

        (
            nugget,
            range_,
            sill,
        ) = fit_variogram_model(
            distances,
            gamma,
            model="exponential",
        )

        logging.info(
            "Amount variogram: "
            "nugget=%.6f range=%.6f sill=%.6f",
            nugget,
            range_,
            sill,
        )

        weights_precipitation = (
            kriging_system(
                known_coords,
                known_values,
                exponential_model,
                nugget,
                range_,
                sill,
            )
        )

        interpolated_precipitation = (
            predict(
                grid,
                known_coords,
                known_values,
                weights_precipitation,
                exponential_model,
                nugget,
                range_,
                sill,
            )
        )

    except Exception as exc:

        return perform_idw_fallback(
            grid,
            day,
            lats,
            lons,
            (
                "Precipitation amount kriging "
                f"failed: {exc}"
            ),
        )

    # ======================================================
    # 2. WET / DRY INDICATOR
    # ======================================================

    # ------------------------------------------------------
    # Enough rainy stations?
    # ------------------------------------------------------

    if (
        n_rainy
        < MIN_RAINY_STATIONS_BINARY
    ):

        reason = (
            f"Only {n_rainy} rainy stations; "
            f"minimum required = "
            f"{MIN_RAINY_STATIONS_BINARY}"
        )

        return perform_idw_fallback(
            grid,
            day,
            lats,
            lons,
            reason,
        )

    # ------------------------------------------------------
    # Need both wet and dry classes
    # ------------------------------------------------------

    if (
        np.unique(
            known_binary_values
        ).size
        < 2
    ):

        return perform_idw_fallback(
            grid,
            day,
            lats,
            lons,
            (
                "Binary occurrence values "
                "contain only one class."
            ),
        )

    try:

        (
            distances_binary,
            gamma_binary,
        ) = experimental_variogram(
            known_coords,
            known_binary_values,
        )

        (
            nugget_binary,
            range_binary,
            sill_binary,
        ) = fit_variogram_model(
            distances_binary,
            gamma_binary,
            model="exponential",
        )

        logging.info(
            "Indicator variogram: "
            "nugget=%.6f range=%.6f sill=%.6f",
            nugget_binary,
            range_binary,
            sill_binary,
        )

        weights_binary = (
            kriging_system(
                known_coords,
                known_binary_values,
                exponential_model,
                nugget_binary,
                range_binary,
                sill_binary,
            )
        )

        interpolated_binary = (
            predict_indicator(
                grid,
                known_coords,
                known_binary_values,
                weights_binary,
                exponential_model,
                nugget_binary,
                range_binary,
                sill_binary,
                threshold=wet_threshold,
            )
        )

    except Exception as exc:

        return perform_idw_fallback(
            grid,
            day,
            lats,
            lons,
            (
                "Binary occurrence kriging "
                f"failed: {exc}"
            ),
        )

    # ======================================================
    # 3. COMBINE AMOUNT × WET/DRY MASK
    # ======================================================

    daily_precipitation = (
        interpolated_precipitation
        * interpolated_binary
    )

    # ------------------------------------------------------
    # Final validity check
    # ------------------------------------------------------

    if not np.all(
        np.isfinite(
            daily_precipitation
        )
    ):

        return perform_idw_fallback(
            grid,
            day,
            lats,
            lons,
            (
                "Final precipitation field "
                "contains NaN or Inf."
            ),
        )

    # ------------------------------------------------------
    # Precipitation cannot be negative
    # ------------------------------------------------------

    daily_precipitation = np.maximum(
        daily_precipitation,
        0,
    )

    logging.info(
        "Daily Universal Kriging "
        "completed successfully."
    )

    return daily_precipitation.reshape(
        (
            len(lats),
            len(lons),
        )
    )


# ==========================================================
# RUN COMPLETE PERIOD
# ==========================================================

def run(
    station_file: str,
    start_date: str,
    end_date: str,
    output_file: str,
    stations_to_remove: list[str],
    wet_threshold: float,
) -> None:
    """Run daily interpolation for the requested period."""

    # ------------------------------------------------------
    # Check threshold
    # ------------------------------------------------------

    if not (
        0.0
        <= wet_threshold
        <= 1.0
    ):

        raise ValueError(
            "wet_threshold must be "
            "between 0 and 1."
        )

    # ------------------------------------------------------
    # Load stations
    # ------------------------------------------------------

    stations = load_station_data(
        station_file,
        stations_to_remove,
    )

    # ------------------------------------------------------
    # Dates
    # ------------------------------------------------------

    start = pd.Timestamp(
        start_date
    )

    end = pd.Timestamp(
        end_date
    )

    if end < start:

        raise ValueError(
            "end_date must be greater "
            "than or equal to start_date."
        )

    # ------------------------------------------------------
    # Grid
    # ------------------------------------------------------

    grid, lats, lons = (
        generate_grid()
    )

    dates = pd.date_range(
        start=start,
        end=end,
        freq="D",
    )

    # ------------------------------------------------------
    # Group observations by day
    # ------------------------------------------------------

    grouped = {
        pd.Timestamp(date):
        group

        for date, group
        in stations.groupby(
            "Date",
            sort=False,
        )
    }

    all_dates = []

    all_interpolated_values = []

    # ------------------------------------------------------
    # Daily interpolation
    # ------------------------------------------------------

    for date in dates:

        logging.info(
            "=" * 70
        )

        logging.info(
            "Processing %s",
            date.date(),
        )

        day = grouped.get(
            date
        )

        # --------------------------------------------------
        # Keep original behavior:
        # dates with no station records are skipped
        # --------------------------------------------------

        if day is None:

            logging.warning(
                "No data available for %s. "
                "Skipping.",
                date.date(),
            )

            continue

        try:

            daily_prediction = (
                interpolate_day(
                    day,
                    grid,
                    lats,
                    lons,
                    wet_threshold,
                )
            )

        except Exception as exc:

            logging.error(
                "Interpolation completely failed "
                "for %s: %s",
                date.date(),
                exc,
            )

            # Keep missing/failed date out of NetCDF,
            # consistent with skipped dates.
            continue

        all_dates.append(
            date
        )

        all_interpolated_values.append(
            daily_prediction
        )

    # ------------------------------------------------------
    # Check output
    # ------------------------------------------------------

    if len(
        all_interpolated_values
    ) == 0:

        raise RuntimeError(
            "No daily interpolation was completed. "
            "NetCDF output cannot be created."
        )

    # ------------------------------------------------------
    # Convert to array
    # ------------------------------------------------------

    all_interpolated_values = (
        np.asarray(
            all_interpolated_values
        )
    )

    # ------------------------------------------------------
    # Create NetCDF
    # ------------------------------------------------------

    ds = xr.Dataset(

        data_vars={

            "interpolated_values": (

                (
                    "time",
                    "lat",
                    "lon",
                ),

                all_interpolated_values,

                {
                    "long_name":
                    "daily precipitation from "
                    "universal and indicator kriging",

                    "units":
                    "mm day-1",
                },

            )

        },

        coords={

            "time":
            pd.to_datetime(
                all_dates
            ),

            "lat":
            lats,

            "lon":
            lons,

        },

        attrs={

            "title":
            "Daily precipitation by "
            "two-stage universal kriging",

            "method":
            "linear-drift universal kriging "
            "and wet/dry indicator kriging "
            "with IDW fallback",

            "wet_probability_threshold":
            wet_threshold,

            "variogram_bins":
            N_BINS,

            "minimum_pairs_per_bin":
            MIN_PAIRS_PER_BIN,

            "minimum_stations_kriging":
            MIN_STATIONS_KRIGING,

            "minimum_rainy_stations_binary":
            MIN_RAINY_STATIONS_BINARY,

            "condition_number_limit":
            CONDITION_LIMIT,

            "idw_fallback_power":
            IDW_POWER,

        },

    )

    # ------------------------------------------------------
    # Coordinate metadata
    # ------------------------------------------------------

    ds["lat"].attrs = {

        "standard_name":
        "latitude",

        "units":
        "degrees_north",

    }

    ds["lon"].attrs = {

        "standard_name":
        "longitude",

        "units":
        "degrees_east",

    }

    # ------------------------------------------------------
    # Save
    # ------------------------------------------------------

    output = Path(
        output_file
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    ds.to_netcdf(
        output
    )

    logging.info(
        "Output saved: %s",
        output,
    )

    logging.info(
        "Number of saved days: %d",
        len(all_dates),
    )

    logging.info(
        "Output dimensions: "
        "time=%d lat=%d lon=%d",
        len(all_dates),
        len(lats),
        len(lons),
    )


# ==========================================================
# ARGUMENTS
# ==========================================================

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Daily universal kriging "
            "with wet/dry indicator kriging "
            "and IDW fallback."
        )
    )

    # ------------------------------------------------------
    # Project directory
    # ------------------------------------------------------

    PROJECT_DIR = (
        Path(__file__)
        .resolve()
        .parents[3]
    )

    # ------------------------------------------------------
    # Station file
    # ------------------------------------------------------

    parser.add_argument(

        "--station_file",

        default=(
            PROJECT_DIR
            / "data"
            / "intermediate"
            / "stations"
            / "ABH_cleaned.csv"
        ),

    )

    # ------------------------------------------------------
    # Dates
    # ------------------------------------------------------

    parser.add_argument(

        "--start_date",

        required=True,

        help="YYYY-MM-DD",

    )

    parser.add_argument(

        "--end_date",

        required=True,

        help="YYYY-MM-DD",

    )

    # ------------------------------------------------------
    # Output
    # ------------------------------------------------------

    parser.add_argument(

        "--output_file",

        required=True,

        help="Output NetCDF file",

    )

    # ------------------------------------------------------
    # Wet/dry threshold
    # ------------------------------------------------------

    parser.add_argument(

        "--wet_threshold",

        type=float,

        default=WET_THRESHOLD,

    )

    # ------------------------------------------------------
    # Validation stations
    # ------------------------------------------------------

    parser.add_argument(

        "--keep_validation_stations",

        action="store_true",

        help=(
            "Do not remove the ten "
            "validation stations."
        ),

    )

    return parser.parse_args()


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    logging.basicConfig(

        level=logging.INFO,

        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(message)s"
        ),

    )

    args = parse_args()

    removed = (
        []
        if args.keep_validation_stations
        else DEFAULT_STATIONS_TO_REMOVE
    )

    run(

        station_file=(
            args.station_file
        ),

        start_date=(
            args.start_date
        ),

        end_date=(
            args.end_date
        ),

        output_file=(
            args.output_file
        ),

        stations_to_remove=(
            removed
        ),

        wet_threshold=(
            args.wet_threshold
        ),

    )
