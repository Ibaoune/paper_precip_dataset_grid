# occurrence_interpolation.py
from Interpolation_methods import ThinPlateSpline
import numpy as np

def interpolate_occurrence(df, grid_coords):
    """Interpolate rain/no-rain mask using custom thin-plate splines."""
    print("Interpolating rain occurrence...")
    tps = ThinPlateSpline()
    tps.fit(df[['Latitude', 'Longitude']].to_numpy(), df['RainIndicator'].to_numpy())
    occurrence_field = tps.predict(grid_coords)
    print("Rain occurrence interpolated.")
    return (occurrence_field >= 0.5).astype(int)  # Binary mask

