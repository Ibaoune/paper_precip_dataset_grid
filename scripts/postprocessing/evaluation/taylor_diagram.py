from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import mpl_toolkits.axisartist.floating_axes as FA
import mpl_toolkits.axisartist.grid_finder as GF
from matplotlib.projections import PolarAxes
import math

from mpl_toolkits.axisartist.grid_finder import (
    FixedLocator,
    DictFormatter
)

from mpl_toolkits.axisartist.floating_axes import (
    GridHelperCurveLinear
)
# a function to mask the dataset



# ==========================================================
# LOAD GRIDDED DATASETS
# ==========================================================
PROJECT_DIR = Path(__file__).resolve().parents[3]
RAW_GRIDDED_DIR = PROJECT_DIR / "data" / "generated" / "interpolation_output"
REFERENCE_DIR = PROJECT_DIR / "data" / "raw" / "reference"
PROCESSED_STATION_DIR = PROJECT_DIR / "data" / "intermediate" / "stations"
FIGURE_DIR = PROJECT_DIR / "outputs" / "figures" / "evaluation"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

station_file = PROCESSED_STATION_DIR / "ABH_cleaned_no_bad_months.csv"
dataset_files = {
    "ERA5": REFERENCE_DIR / "era5_1979_2014.nc",
    "RF": RAW_GRIDDED_DIR / "rf_final.nc",
    "XGBoost": RAW_GRIDDED_DIR / "xg_final.nc",
    "MSWEP": REFERENCE_DIR / "mswep_1979_2020.nc",
    "Kriging": RAW_GRIDDED_DIR / "kriging.nc",
    "EM": RAW_GRIDDED_DIR / "eobs.nc",
    "E-OBS": REFERENCE_DIR / "rr_ens_mean_0.1deg_reg_v31.0e_1979_2014_Morocco.nc",
}

required_files = [station_file, *dataset_files.values()]
missing_files = [path for path in required_files if not path.exists()]
if missing_files:
    missing_text = "\n".join(f"  - {path}" for path in missing_files)
    raise FileNotFoundError(f"Required input files are missing:\n{missing_text}")

ds_ERA5 = xr.open_dataset(dataset_files["ERA5"])
RFSI = xr.open_dataset(dataset_files["RF"])
xgb_ds = xr.open_dataset(dataset_files["XGBoost"])
mswp = xr.open_dataset(dataset_files["MSWEP"])
krige = xr.open_dataset(dataset_files["Kriging"])
e_obs = xr.open_dataset(dataset_files["EM"])
eobs_org = xr.open_dataset(dataset_files["E-OBS"])




class TaylorDiagram:

    def __init__(self, refstd, fig=None, rect=111,
                 std_range=(0, 10), corr_ticks=None, n_std_ticks=6):

        self.refstd = refstd

        if fig is None:
            fig = plt.figure(figsize=(6, 6))

        if corr_ticks is None:
            corr_ticks = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1]

        # Polar transform
        tr = PolarAxes.PolarTransform(apply_theta_transforms=False)

        # Correlation ticks -> angles
        tlocs = np.arccos(corr_ticks)
        gl1 = FixedLocator(tlocs)
        tf1 = DictFormatter(dict(zip(tlocs, map(str, corr_ticks))))

        # Std ticks: 0 -> 10 step 2 (et cohérent avec std_range)
        std_ticks = np.arange(std_range[0], std_range[1] + 0.1, 2)
        gl2 = FixedLocator(std_ticks)

        # Grid helper
        ghelper = GridHelperCurveLinear(
            tr,
            extremes=(0, np.pi/2, std_range[0], std_range[1]),
            grid_locator1=gl1,
            tick_formatter1=tf1,
            grid_locator2=gl2
        )



        
        # Floating axes
        ax = FA.FloatingSubplot(fig, *rect, grid_helper=ghelper)
        fig.add_subplot(ax)

        # -------- Labels Std (gauche/droite) --------
        ax.axis["left"].label.set_text("Standard Deviation")
        ax.axis["right"].label.set_text("Standard Deviation")
        ax.axis["right"].toggle(ticklabels=True, label=True)
        ax.axis["right"].label.set_pad(14)

        ax.axis["left"].toggle(ticklabels=True, label=True)
        ax.axis["right"].toggle(ticklabels=True)

        # >>> On désactive l'axe TOP (Correlation) géré par axisartist <<<
        ax.axis["top"].toggle(ticklabels=False, label=False)

        # Hide bottom
        ax.axis["bottom"].set_visible(False)

        # Axis directions
        ax.axis["left"].set_axis_direction("bottom")
        ax.axis["right"].set_axis_direction("top")

        # Ticks outside
        for side in ["left", "right"]:
            ax.axis[side].major_ticks.set_tick_out(True)
            ax.axis[side].major_ticks.set_ticksize(6)
            ax.axis[side].major_ticklabels.set_pad(10)

        ax.axis["left"].label.set_pad(14)
        ax.grid(True, linestyle="--", alpha=0.4)

        # Polar axis for plotting data
        self.ax = ax
        self.ax_polar = ax.get_aux_axes(tr)

        # Force radius limits (std) exactly to std_range (ex: 0-10)
        self.ax_polar.set_ylim(std_range[0], std_range[1])

        # -----------------------------
        # Custom CORRELATION axis (horizontal texts)
        # -----------------------------
        r_text = std_range[1] * 1.03  # un petit peu au-dessus du max std
        for c in corr_ticks:
            th = np.arccos(c)
            self.ax_polar.text(
                th, r_text, f"{c:g}",
                ha="center", va="bottom", rotation=-10, fontsize=9
            )




        
        # "Correlation" label (au milieu de l'arc)
        self.ax_polar.text(
            np.pi/4, std_range[1] * 1.12, "Correlation",
            ha="center", va="bottom", rotation=-40, fontsize=10
        )

        # Reference point
        self.ax_polar.plot(0, refstd, 'k*', ms=12, label="Reference")

        # Std circles
        theta = np.linspace(0, np.pi/2, 300)
        for s in std_ticks:
            self.ax_polar.plot(theta, np.full_like(theta, s),
                               color='black', linestyle='--', lw=0.8)

        
        # Correlation lines
        for c in corr_ticks:
            th = np.arccos(c)
            self.ax_polar.plot([th, th], std_range, color='darkred', lw=0.8)

        # RMSD contours
        rs, ts = np.meshgrid(
            np.linspace(std_range[0], std_range[1], 200),
            np.linspace(0, np.pi/2, 200)
        )
        rms = np.sqrt(refstd**2 + rs**2 - 2*refstd*rs*np.cos(ts))

        contours = self.ax_polar.contour(
            ts, rs, rms, 5,
            colors='blue', linestyles=':', linewidths=0.8
        )
        self.ax_polar.clabel(contours, inline=True, fontsize=7)

    def add_sample(self, std, corr, **kwargs):
        theta = np.arccos(corr)
        h = self.ax_polar.plot(theta, std, **kwargs)[0]
        return h
# -------------------------------
# Taylor stats helper
# -------------------------------
def taylor_stats(obs, sim):
    # obs → observed values (reference data)
    # sim → simulated/model values

    obs = np.asarray(obs)
    # Convert observations to NumPy array (ensures math works even if input was list, pandas series, etc.)

    sim = np.asarray(sim)
    # Convert simulations to NumPy array

    std = np.std(sim, ddof=1)
    # Compute STANDARD DEVIATION of the model
    # ddof=1 → sample standard deviation (used in Taylor diagrams)

    corr = np.corrcoef(obs, sim)[0,1]
    # Compute Pearson correlation between observations and simulations
    # np.corrcoef returns a 2x2 matrix:
    # [[1, corr],
    #  [corr, 1]]
    # We extract the off-diagonal value → correlation

    return std, corr
    # Return the two quantities needed for Taylor diagram:
    # radius = std, angle = arccos(corr)
# -------------------------------
# Taylor plot function
# -------------------------------
def taylor_plot(observations, simulations, axis_locs=None,
                fig=None, std_range=(0,2), colors=None,
                markers=None, markersize=8, titles=None, legend=True):

    # observations → dict or array of observed data
    # simulations → dict of model outputs
    # axis_locs → subplot positions for multiple diagrams
    # fig → matplotlib figure
    # std_range → std axis limits
    # colors, markers → style of models
    # markersize → size of model markers
    # titles → subplot titles
    # legend → show legend or not

    if fig is None:
        fig = plt.figure(figsize=(18,14))  # Create big figure if not provided

    # If multiple stations/regions are provided as dictionary
    if isinstance(observations, dict):
        keys = list(observations.keys())  # e.g., station names
    else:
        keys = ['']  # single diagram case

    handles, labels = [], []  # for legend

    # Loop over each station / subplot
    for i, key in enumerate(keys):

        obs = observations[key]  # observed data
        refstd = np.std(obs, ddof=1)  # reference standard deviation

        # Decide subplot location
        rect = axis_locs[key] if axis_locs else 111

        # Create Taylor diagram for this subplot
        td = TaylorDiagram(refstd, fig=fig, rect=rect, std_range=std_range)

        sims = simulations[key]  # dictionary of models for this station

        # Loop over models
        for j, (name, sim) in enumerate(sims.items()):

            std, corr = taylor_stats(obs, sim)  # compute stats

            color = colors[j] if colors else None  # assign color if given
            marker = markers[j] if markers else 'o'  # default marker

            # Plot model point on diagram
            h = td.add_sample(std, corr, label=name, color=color, marker=marker, ms=markersize)

            # Only collect legend entries once (first subplot)
            if i==0:
                handles.append(h)
                labels.append(name)

        # Add title to subplot if provided
        if titles:
            td.ax.set_title(titles[i], fontsize=10, y=1.01) 

    # Global legend at top
    if legend:
        fig.legend(handles, labels, loc='upper center', ncol=len(labels), fontsize=10)

    return fig  # return figure object

# ===============================
# LOAD YOUR DATA
# Load and clean the CSV
df = pd.read_csv(station_file)
df["Date"] = pd.to_datetime(df["Date"])
filtered_df = df[(df["Date"] >= "1979-01-01") & (df["Date"] <= "2014-12-31")]



stations_of_interest2 =["LARRACHE DPE", "SIDI MOKHEFI", "AFGHAL",  "TAGHZOUTE", "NOUASSER", "MARRAKECH1", "AGADIR-MASSIRA", "GUELMIM","OUJDA HAMRI", "BOUARFA"]

# Dictionaries to store final data for Taylor diagram
observations = {}   # Will contain observed precipitation per station
simulations = {}    # Will contain model outputs per station

# Loop through each station of interest
for station in stations_of_interest2:

    # Select rows belonging to this station
    station_df = filtered_df[filtered_df['Station'] == station].copy()

    # Remove rows with missing coordinates or precipitation
    station_df = station_df.dropna(subset=["Latitude", "Longitude", "Precipitation"])

    # Skip station if no valid data remains
    if len(station_df) == 0:
        continue

    # Get station latitude and longitude (same for all rows)
    lat = station_df.iloc[0]["Latitude"]
    lon = station_df.iloc[0]["Longitude"]

    # -------------------------------------------------
    # Extract simulated time series from gridded datasets
    # Select nearest grid cell to station + time slice
    # Convert xarray DataArray → pandas Series
    # -------------------------------------------------
    rf_series   = RFSI['precip'].sel(time=slice("1979-01-01","2014-12-31")).sel(lat=lat, lon=lon, method='nearest').to_series()
    xgb_series  = xgb_ds['precip'].sel(time=slice("1979-01-01","2014-12-31")).sel(lat=lat, lon=lon, method='nearest').to_series()
    krige_series = krige['interpolated_values'].sel(lat=lat, lon=lon, method='nearest').to_series()
    eobs_series  = e_obs['precip'].sel(lat=lat, lon=lon, method='nearest').to_series()
    era5_series  = ds_ERA5['tp'].sel(latitude=lat, longitude=lon, method='nearest').to_series()
    mswp_series  = mswp['precipitation'].sel(lat=lat, lon=lon, method='nearest').to_series()
    eobs1_series = eobs_org['rr'].sel(latitude=lat, longitude=lon, method='nearest').to_series()

    # -------------------------------------------------
    # Ensure all series have datetime index
    # -------------------------------------------------
    for s in [rf_series, xgb_series, krige_series, eobs_series, era5_series, mswp_series, eobs1_series]:
        s.index = pd.to_datetime(s.index)

    # -------------------------------------------------
    # Observed station series
    # Set Date as index and align with model time axis
    # -------------------------------------------------
    obs_series = station_df.set_index("Date")["Precipitation"].reindex(rf_series.index).fillna(np.nan)

    # -------------------------------------------------
    # Merge observations + all simulations into one DataFrame
    # Reindex ensures same timestamps
    # dropna() keeps only dates where ALL datasets have data
    # -------------------------------------------------
    df_merged = pd.DataFrame({
        "In-situ": obs_series.values,
        "RF": rf_series.reindex(obs_series.index).values,
        "XGBoost": xgb_series.reindex(obs_series.index).values,
        "EM": eobs_series.reindex(obs_series.index).values,
        "Kriging": krige_series.reindex(obs_series.index).values,
        "E-OBS": eobs1_series.reindex(obs_series.index).values,
        "ERA5": era5_series.reindex(obs_series.index).values,
        "MSWEP": mswp_series.reindex(obs_series.index).values,
    }).dropna()

    # -------------------------------------------------
    # Store results as NumPy arrays (required for Taylor diagram)
    # -------------------------------------------------
    observations[station] = df_merged["In-situ"].values

    simulations[station] = {
        col: df_merged[col].values
        for col in df_merged.columns if col != "In-situ"
    }

# ===============================
# CREATE AXIS LOCS FOR MULTIPLE TAYLOR DIAGRAM SUBPLOTS
# ===============================

n = len(observations)              # Total number of stations to plot
cols = 3                            # Number of columns in the subplot grid
rows = math.ceil(n / cols)          # Compute number of rows needed

# Map each station to its subplot position (nrows, ncols, index)
axis_locs = {st: (rows, cols, i+1) for i, st in enumerate(observations.keys())}

# -------------------------------------------------
# Compute maximum standard deviation for scaling
# -------------------------------------------------
all_std = [np.std(v) for v in observations.values()]  # std of each station
std_max = max(all_std) * 1.5                           # scale slightly higher

# ===============================
# DEFINE COLORS AND MARKERS FOR DATASETS
# ===============================

# ===============================
# DEFINE COLORS AND MARKERS PER DATASET NAME
# ===============================
dataset_colors = {
    'RF': 'darkred',
    'XGBoost': '#ff7f0e',
    'Kriging': '#2ca02c',   # <-- Kriging is now green
    'EM': '#9467bd',
    'E-OBS': '#1f77b4',
    'ERA5': 'dimgray',
    'MSWEP': (150/255, 150/255, 150/255)
}

dataset_markers = {
    'RF': 'o',
    'XGBoost': 'o',
    'Kriging': 'o',  # optional: marker for Kriging
    'EM': 'o',
    'E-OBS': 'o',
    'ERA5': 'o',
    'MSWEP': 'o'
}

# ===============================
# PLOT TAYLOR DIAGRAM
# ===============================
fig = taylor_plot(
    observations,
    simulations,
    axis_locs=axis_locs,
    std_range=(0,10),
    colors=[dataset_colors[k] for k in simulations[list(simulations.keys())[0]].keys()],  # mapped by name
    markers=[dataset_markers[k] for k in simulations[list(simulations.keys())[0]].keys()],
    markersize=8,
    titles=list(observations.keys()),
    legend=True
)

# Remove or comment this:
# plt.tight_layout(rect=[0, 0, 1, 0.96])

# Use this instead:
fig.subplots_adjust(
    left=0.04,
    right=0.96,
    bottom=0.04,
    top=0.92,
    wspace=-0.6,   # horizontal space between diagrams
    hspace=0.4    # vertical space between diagrams
)


fig.savefig(
    FIGURE_DIR / "taylor_diagram_precipitation.png",
    dpi=300,
    bbox_inches="tight"
)



plt.show()
