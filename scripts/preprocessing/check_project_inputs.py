from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
required = [
    ROOT / "data/raw/stations/ABH_stations_plusziz_and_abhbc.csv",
    ROOT / "data/raw/Foldes/station_folds3.csv",
    ROOT / "data/raw/elevation/elevation.tif",
    ROOT / "data/raw/boundaries/DA_12Region_Shapefiles/DA_REGIONS_12R.shp",
    ROOT / "data/raw/reference/mswep_1979_2020.nc",
    ROOT / "data/raw/reference/rr_ens_mean_0.1deg_reg_v31.0e_1979_2014_Morocco.nc",
    ROOT / "data/raw/boundaries/bv",
]
optional = [ROOT / "data/raw/reference/era5_1979_2014.nc"]
missing = [p for p in required if not p.exists()]
for p in required:
    print(("OK      " if p.exists() else "MISSING ") + str(p.relative_to(ROOT)))
for p in optional:
    print(("OK(opt) " if p.exists() else "MISS(opt)") + str(p.relative_to(ROOT)))
if missing:
    raise SystemExit(f"\n{len(missing)} required input(s) missing.")
print("\nAll required inputs are present.")
