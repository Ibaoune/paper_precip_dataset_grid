# -*- coding: utf-8 -*-

from pathlib import Path
import os
import glob
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import matplotlib.pyplot as plt

from matplotlib.colors import BoundaryNorm
from matplotlib.cm import ScalarMappable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import mark_inset


# ==========================================================
# PATHS
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

RAW_STATION_DIR = (
    PROJECT_DIR
    / "data"
    / "intermediate"
    / "stations"
)


RAW_BOUNDARY_DIR = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "boundaries"
)

dem_file = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "elevation"
    / "elevation.tif"
)
    
FIGURE_DIR = (
    PROJECT_DIR
    / "outputs"
    / "figures"
)


FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# INPUT FILES
# ==========================================================

csv_file = (
    RAW_STATION_DIR
    / "ABH_cleaned.csv"
)


# Folder containing ONLY catchment shapefiles
shape_root = (
    RAW_BOUNDARY_DIR
    / "bv"
)

# Morocco administrative-region shapefiles
morocco_root = (
    RAW_BOUNDARY_DIR
    / "DA_12Region_Shapefiles"
)


# ==========================================================
# CHECK INPUTS
# ==========================================================

required_files = [
    csv_file,
    dem_file,
]

missing_files = [
    path
    for path in required_files
    if not path.exists()
]

if missing_files:

    missing_text = "\n".join(
        f"  - {path}"
        for path in missing_files
    )

    raise FileNotFoundError(
        f"Required input files are missing:\n{missing_text}"
    )

if not shape_root.exists():
    raise FileNotFoundError(
        f"Catchment directory does not exist:\n"
        f"  - {shape_root}"
    )

if not morocco_root.exists():
    raise FileNotFoundError(
        f"Morocco boundary directory does not exist:\n"
        f"  - {morocco_root}"
    )


# ==========================================================
# READ STATIONS
# ==========================================================

df = pd.read_csv(csv_file)

stations = (
    df[["Station", "Longitude", "Latitude"]]
    .drop_duplicates(subset="Station")
)

stations = gpd.GeoDataFrame(
    stations,
    geometry=gpd.points_from_xy(
        stations["Longitude"],
        stations["Latitude"]
    ),
    crs="EPSG:4326"
)


# ==========================================================
# SEPARATE IN-SITU AND ERA5 STATIONS
# ==========================================================

era5_names = [
    "A", "B", "C", "D", "E",
    "F", "G", "H", "I", "J"
]

era5 = stations[
    stations["Station"].isin(era5_names)
]

insitu = stations[
    ~stations["Station"].isin(era5_names)
]

print(
    f"In-situ stations : {len(insitu)}"
)

print(
    f"ERA5 stations    : {len(era5)}"
)


# ==========================================================
# FIND AND READ CATCHMENT SHAPEFILES
# ==========================================================

shapefiles = glob.glob(
    str(
        shape_root / "*.shp"
    )
)

print(
    f"\nFound {len(shapefiles)} shapefiles "
    f"in '{shape_root}' folder:\n"
)

basin_layers = []

for shp in sorted(shapefiles):

    print(shp)

    try:

        basin = gpd.read_file(shp)

        if basin.crs is None:

            print(
                f"Warning: no CRS found for {shp}"
            )

            continue

        if basin.crs != stations.crs:

            basin = basin.to_crs(
                stations.crs
            )

        basin_layers.append(
            basin
        )

    except Exception as e:

        print(
            f"Could not read {shp}"
        )

        print(e)


# Combine all catchments to calculate the zoom extent
if len(basin_layers) > 0:

    all_basins = gpd.GeoDataFrame(
        pd.concat(
            basin_layers,
            ignore_index=True
        ),
        crs=stations.crs
    )

    (
        basin_minx,
        basin_miny,
        basin_maxx,
        basin_maxy
    ) = all_basins.total_bounds

    # Padding around catchments
    x_padding = max(
        (basin_maxx - basin_minx) * 0.03,
        0.03
    )

    y_padding = max(
        (basin_maxy - basin_miny) * 0.03,
        0.03
    )

    zoom_minx = (
        basin_minx - x_padding
    )

    zoom_maxx = (
        basin_maxx + x_padding
    )

    zoom_miny = (
        basin_miny - y_padding
    )

    zoom_maxy = (
        basin_maxy + y_padding
    )

else:

    all_basins = None


# ==========================================================
# DISCRETE COLORMAP
# ==========================================================

levels = [
    0,
    500,
    1000,
    1500,
    2000,
    2500,
    3000
]

cmap = plt.colormaps["Greys"].resampled(
    len(levels)
)

norm = BoundaryNorm(
    levels,
    cmap.N,
    extend="max"
)


# ==========================================================
# FIGURE
# ==========================================================

fig, ax = plt.subplots(
    figsize=(8, 10),
    dpi=300
)


# ==========================================================
# READ AND PLOT DEM
# ==========================================================

with rasterio.open(dem_file) as src:

    dem = src.read(
        1
    ).astype(float)

    if src.nodata is not None:

        dem[
            dem == src.nodata
        ] = np.nan

    dem = np.clip(
        dem,
        0,
        3500
    )

    extent = (
        src.bounds.left,
        src.bounds.right,
        src.bounds.bottom,
        src.bounds.top
    )

    im = ax.imshow(
        dem,
        extent=extent,
        origin="upper",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        zorder=0
    )


# ==========================================================
# DRAW CATCHMENTS ON MAIN MAP
# ==========================================================

for basin in basin_layers:

    basin.boundary.plot(
        ax=ax,
        color="darkblue",
        linewidth=0.99,
        zorder=12
    )


# ==========================================================
# MOROCCO OUTER BOUNDARY
# ==========================================================

morocco_shapes = glob.glob(
    str(
        morocco_root
        / "**"
        / "*.shp"
    ),
    recursive=True
)

regions = []

for shp in morocco_shapes:

    try:

        gdf = gpd.read_file(
            shp
        )

        if gdf.crs is None:
            continue

        if gdf.crs != stations.crs:

            gdf = gdf.to_crs(
                stations.crs
            )

        regions.append(
            gdf
        )

    except Exception as e:

        print(
            f"Could not read Morocco shapefile: {shp}"
        )

        print(e)


if len(regions) > 0:

    all_regions = gpd.GeoDataFrame(
        pd.concat(
            regions,
            ignore_index=True
        ),
        crs=stations.crs
    )

    morocco = gpd.GeoDataFrame(
        geometry=[
            all_regions.geometry.union_all()
        ],
        crs=stations.crs
    )

    morocco.boundary.plot(
        ax=ax,
        color="black",
        linewidth=2,
        zorder=9
    )

else:

    morocco = None


# ==========================================================
# PLOT STATIONS ON MAIN MAP
# ==========================================================

ax.scatter(
    insitu["Longitude"],
    insitu["Latitude"],
    s=12,
    c="#8B0000",
    edgecolors="black",
    linewidths=0.3,
    label="In-situ",
    zorder=15
)

ax.scatter(
    era5["Longitude"],
    era5["Latitude"],
    s=12,
    c="#1f77b4",
    edgecolors="black",
    linewidths=0.3,
    label="ERA5",
    zorder=15
)


# ==========================================================
# ZOOM WINDOW ON CATCHMENTS
# ==========================================================

if all_basins is not None:

    # Rectangle indicating the enlarged zone
    zoom_rectangle = Rectangle(
        (
            zoom_minx,
            zoom_miny
        ),
        zoom_maxx - zoom_minx,
        zoom_maxy - zoom_miny,
        fill=False,
        edgecolor="darkgray",
        linewidth=1.5,
        linestyle="--",
        zorder=20
    )

    ax.add_patch(
        zoom_rectangle
    )

    # Inset axes placed in the bottom-right corner
    ax_zoom = inset_axes(
        ax,
        width="70%",
        height="40%",
        bbox_to_anchor=(
            -0.055,
            0.006,
            2.45,
            1.36
        ),
        bbox_transform=ax.transAxes,
        loc="lower left",
        borderpad=0
    )

    # DEM inside the zoom
    ax_zoom.imshow(
        dem,
        extent=extent,
        origin="upper",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        zorder=0
    )

    # Morocco boundary inside the zoom
    if morocco is not None:

        morocco.boundary.plot(
            ax=ax_zoom,
            color="black",
            linewidth=1.0,
            zorder=5
        )

    # Catchment boundaries inside the zoom
    for basin in basin_layers:

        basin.boundary.plot(
            ax=ax_zoom,
            color="darkblue",
            linewidth=1.4,
            zorder=12
        )

    # Select only stations located in the zoomed area
    insitu_zoom = insitu[
        insitu.geometry.x.between(
            zoom_minx,
            zoom_maxx
        )
        &
        insitu.geometry.y.between(
            zoom_miny,
            zoom_maxy
        )
    ]

    era5_zoom = era5[
        era5.geometry.x.between(
            zoom_minx,
            zoom_maxx
        )
        &
        era5.geometry.y.between(
            zoom_miny,
            zoom_maxy
        )
    ]

    # Plot zoomed stations with larger symbols
    ax_zoom.scatter(
        insitu_zoom["Longitude"],
        insitu_zoom["Latitude"],
        s=10,
        c="#8B0000",
        edgecolors="black",
        linewidths=0.5,
        zorder=8
    )

    ax_zoom.scatter(
        era5_zoom["Longitude"],
        era5_zoom["Latitude"],
        s=10,
        c="#1f77b4",
        edgecolors="black",
        linewidths=0.5,
        zorder=8
    )

    # Zoom limits
    ax_zoom.set_xlim(
        zoom_minx,
        zoom_maxx
    )

    ax_zoom.set_ylim(
        zoom_miny,
        zoom_maxy
    )

    ax_zoom.set_aspect(
        "equal"
    )

    ax_zoom.set_xticks([])
    ax_zoom.set_yticks([])

    ax_zoom.grid(
        linestyle=":",
        linewidth=0.4,
        color="gray",
        alpha=0.6
    )

    # More visible frame around zoom
    for spine in ax_zoom.spines.values():

        spine.set_edgecolor(
            "darkgray"
        )

        spine.set_linewidth(
            1.5
        )

    mark_inset(
        ax,
        ax_zoom,
        loc1=1,
        loc2=2,
        fc="none",
        ec="darkgray",
        linestyle="--",
        linewidth=1.2
    )


# ==========================================================
# COLORBAR
# ==========================================================

sm = ScalarMappable(
    cmap=cmap,
    norm=norm
)

sm.set_array([])

cbar = plt.colorbar(
    sm,
    ax=ax,
    ticks=levels,
    boundaries=levels,
    extend="max",
    shrink=0.4,
    pad=0.02
)

cbar.set_label(
    "Altitude (m)",
    fontsize=11
)

cbar.ax.tick_params(
    labelsize=9
)


# ==========================================================
# AXES
# ==========================================================

ax.set_xlabel(
    "Longitude",
    fontsize=12
)

ax.set_ylabel(
    "Latitude",
    fontsize=12
)


legend_handles = [

    Line2D(
        [0], [0],
        marker="o",
        color="none",
        markerfacecolor="#8B0000",
        markeredgecolor="black",
        markersize=6,
        label="In-situ"
    ),

    Line2D(
        [0], [0],
        marker="o",
        color="none",
        markerfacecolor="#1f77b4",
        markeredgecolor="black",
        markersize=6,
        label="ERA5"
    ),

    Line2D(
        [0], [0],
        color="darkblue",
        linewidth=1.5,
        label="Catchment boundaries"
    )
]

ax.legend(
    handles=legend_handles,
    loc="upper left",
    frameon=True,
    fontsize=10
)

ax.grid(
    linestyle=":",
    color="lightgray",
    alpha=0.6
)

ax.set_aspect(
    "equal"
)

plt.tight_layout()


# ==========================================================
# SAVE FIGURE
# ==========================================================

output_figure = (
    FIGURE_DIR
    / "Morocco_Catchments_Stations_with_Zoom.png"
)

plt.savefig(
    output_figure,
    dpi=600,
    bbox_inches="tight"
)

print(
    "=" * 80
)

print(
    f"Figure saved as: {output_figure}"
)

print(
    "=" * 80
)

plt.show()
