"""Assemble per-year/per-day training outputs into the files used downstream."""
from pathlib import Path
import xarray as xr

PROJECT_DIR = Path(__file__).resolve().parents[2]
BASE = PROJECT_DIR / "data" / "generated" / "interpolation_output"


def concat_files(files, output, variable=None):
    if output.exists():
        print(f"EXISTS: {output.name} already exists, skipping.")
        return
    files = sorted(files)
    if not files:
        print(f"SKIP: no files found for {output.name}")
        return
    datasets = [xr.open_dataset(f) for f in files]
    try:
        ds = xr.concat(datasets, dim="time").sortby("time")
        if variable and variable in ds and variable != "precip":
            ds = ds.rename({variable: "precip"})
        output.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(output)
        print(f"WROTE: {output} ({len(files)} source files)")
    finally:
        for ds0 in datasets:
            ds0.close()


def main():
    concat_files((BASE / "rf_yearly").glob("RFSI_*.nc"), BASE / "rf_final.nc")
    
    xgb_files = list((BASE / "xgb_yearly").glob("XG_*.nc"))
    if not xgb_files:
        xgb_files = list((PROJECT_DIR / "data" / "intermediate" / "interpolation_output" / "xgb_yearly").glob("XG_*.nc"))
    concat_files(xgb_files, BASE / "xg_final.nc")

    concat_files((BASE / "gam_tps_daily").glob("*.nc"), BASE / "eobs.nc", variable="interpolated_values")


if __name__ == "__main__":
    main()
