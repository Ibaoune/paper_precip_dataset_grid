from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xarray as xr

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
print(mswp["precipitation"].max())
krige = xr.open_dataset(dataset_files["Kriging"])
e_obs = xr.open_dataset(dataset_files["EM"])
eobs_org = xr.open_dataset(dataset_files["E-OBS"])

df = pd.read_csv(station_file)
df["Date"] = pd.to_datetime(df["Date"])
df = df[(df["Date"] >= "1979-01-01") & (df["Date"] <= "2014-12-31")]


stations_of_interest =["LARRACHE DPE", "SIDI MOKHEFI", "AFGHAL",  "TAGHZOUTE", "NOUASSER", "MARRAKECH1", "AGADIR-MASSIRA", "GUELMIM","OUJDA HAMRI", "BOUARFA"]


station_data = df[df["Station"].isin(stations_of_interest)]

# ================================
# CONFIG
# ================================

datasets = {

    "RF": "precip",
    "XGBoost": "precip",
    "EM": "precip",
    "Kriging":"interpolated_values",
    "E-OBS": "rr",
    "ERA5": "tp",
    "MSWEP": "precipitation",
}

colors = {
    "ERA5": "dimgray",
    "MSWEP": (150/255,150/255,150/255),
    "RF": "darkred",
    "XGBoost": "#ff7f0e",
    "Kriging":"#2ca02c",
    "EM": "#9467bd",
    "E-OBS": "#1f77b4"
}


#percentiles = np.linspace(1, 99, 99)
percentiles = np.linspace(0, 100, 100)
# ================================
# FIGURE
# ================================

fig, axs = plt.subplots(4, 3, figsize=(14, 20), dpi=300)
axs = axs.flatten()

# ================================
# LOOP STATIONS
# ================================

for idx, station in enumerate(stations_of_interest):

    ax = axs[idx]

    info = station_data[station_data["Station"] == station].iloc[0]
    lon, lat = info["Longitude"], info["Latitude"]

    if station == "AGADIR-MASSIRA":
        start_year = 1992
    elif station == "BOUARFA":
        start_year = 1981
    else:
        start_year = 1979

    start_date = f"{start_year}-01-01"
    end_date = "2014-12-31"

    # ================================
    # OBS DAILY
    # ================================

    obs_daily = station_data[
        (station_data["Station"] == station) &
        (station_data["Date"] >= start_date) &
        (station_data["Date"] <= end_date)
    ][["Date", "Precipitation"]].set_index("Date").sort_index()

    # ================================
    # LOOP DATASETS
    # ================================

    for name in datasets.keys():

        # ================================
        # LOAD SIM DAILY
        # ================================

        if name == "ERA5":
            sim_daily = ds_ERA5[datasets[name]].sel(
                time=slice(start_date, end_date)
            ).sel(longitude=lon, latitude=lat, method="nearest").to_series()

        elif name == "MSWEP":
            sim_daily = mswp[datasets[name]].sel(
                time=slice(start_date, end_date)
            ).sel(lon=lon, lat=lat, method="nearest").to_series()

        elif name == "RF":
            sim_daily = RFSI[datasets[name]].sel(
                time=slice(start_date, end_date)
            ).sel(lon=lon, lat=lat, method="nearest").to_series()

        elif name == "XGBoost":
            sim_daily = xgb_ds[datasets[name]].sel(
                time=slice(start_date, end_date)
            ).sel(lon=lon, lat=lat, method="nearest").to_series()
        elif name == "Kriging":
            sim_daily = krige[datasets[name]].sel(
                time=slice(start_date, end_date)
            ).sel(lon=lon, lat=lat, method="nearest").to_series()

        elif name == "E-OBS":
            sim_daily = eobs_org[datasets[name]].sel(
                time=slice(start_date, end_date)
            ).sel(longitude=lon, latitude=lat, method="nearest").to_series()

        elif name == "EM":
            sim_daily = e_obs[datasets[name]].sel(
                time=slice(start_date, end_date)
            ).sel(lon=lon, lat=lat, method="nearest").to_series()

        sim_daily.index = pd.to_datetime(sim_daily.index)

        # ================================
        # ALIGN DAILY DATES
        # ================================

        common_dates = obs_daily.index.intersection(sim_daily.index)

        if len(common_dates) < 365:   # au moins 1 an de données
            continue

        obs_aligned = obs_daily.loc[common_dates]["Precipitation"]
        sim_aligned = sim_daily.loc[common_dates]

        # ================================
        # ANNUAL MEANS AFTER ALIGNMENT
        # ================================

        obs_year = obs_aligned.groupby(obs_aligned.index.year).mean()
        sim_year = sim_aligned.groupby(sim_aligned.index.year).mean()

        common_years = obs_year.index.intersection(sim_year.index)

        if len(common_years) < 5:
            continue

        obs_clean = obs_year.loc[common_years].values
        sim_clean = sim_year.loc[common_years].values

        # ================================
        # QUANTILES
        # ================================

        obs_q = np.percentile(obs_clean, percentiles)
        sim_q = np.percentile(sim_clean, percentiles)

        # ================================
        # PLOT
        # ================================

        ax.scatter(
            obs_q, sim_q,
            s=40, marker="+",
            color=colors[name],
            label=name
        )

    # 1:1 line
    # --------------------------------
    # Axis limits by row
    # --------------------------------
    row = idx // 3
    
    if row == 0:          # first row
        ax.set_xlim(0, 5)
        ax.set_ylim(0, 5)
    elif row == 1:          # first row
        ax.set_xlim(0, 5)
        ax.set_ylim(0, 5)


    elif row == 2:        # second row
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
    elif row == 3:        # second row
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)



    # Limites particulières pour certaines stations
    if station == "MARRAKECH1":
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)

    elif station == "NOUASSER":
        ax.set_xlim(0, 3)
        ax.set_ylim(0, 3)
    elif station == "GUELMIM":
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
  


    max_lim = ax.get_xlim()[1]
    ax.plot([0, max_lim], [0, max_lim], "--", color="black", lw=1)

    ax.set_title(station, fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)

# ================================
# FINAL LAYOUT
# ================================

for k in range(len(stations_of_interest), len(axs)):
    axs[k].set_axis_off()

handles = [plt.Line2D([0],[0], color=colors[n], marker="+", linestyle="") for n in datasets]
fig.legend(
    handles, datasets.keys(),
    loc="lower center",
    bbox_to_anchor=(0.7, 0.2),
    fontsize=15,
    ncol=4,
    frameon=False
)

fig.text(0.2, 0.08, "Observed quantiles", ha="center", fontsize=14)
fig.text(0.02, 0.5, "Simulated quantiles", va="center", rotation="vertical", fontsize=14)

plt.tight_layout(rect=[0.03, 0.10, 1, 1])

output_figure = FIGURE_DIR / "qqplot_stations_daily_aligned.png"
plt.savefig(output_figure, dpi=400, bbox_inches="tight")
print(f"Figure saved to: {output_figure}")
plt.show()
