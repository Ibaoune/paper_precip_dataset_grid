# background_field_interpolation.py
from Interpolation_methods import ThinPlateSpline
import numpy as np

def interpolate_background_field(df, grid_coords):
    """Interpolate the background field using custom thin-plate splines."""
    print("Interpolating background field...")
    tps = ThinPlateSpline()
    
    tps.fit(df[['Latitude', 'Longitude']].to_numpy(), df['MonthlyTotal'].to_numpy())
    background_field = tps.predict(grid_coords)
    print("Background field interpolated.")
    return np.maximum(0, background_field)

