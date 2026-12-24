# gam_predictions.py
from Interpolation_methods import GAM, spline_term
import numpy as np

class GAMPredictor:
    """
    A class for fitting a GAM model and predicting trends.
    """

    def __init__(self, lam=0.1):
        """
        Initialize the GAMPredictor with a specified smoothing parameter.
        
        Parameters:
            lam (float): Smoothing parameter for the GAM model.
        """
        self.gam = GAM(terms=[spline_term], lam=lam)
        self.is_fitted = False

    def fit(self, df):
        """
        Fit the GAM model to precipitation data.
        
        Parameters:
            df (pd.DataFrame): DataFrame with Latitude, Longitude, BackgroundField, and Precipitation.
        """
        print("Fitting GAM...")
        
        # Add a new feature: the square root of the BackgroundField
       # df['SqrtBackgroundField'] = np.sqrt(df['BackgroundField'])
        df_d = df[df["Precipitation"]>0]
        print(df_d)
        # Prepare the features and target for training
        features = df_d[['Latitude', 'Longitude', 'SqrtBackgroundField']].to_numpy()
        print(features)
        target = np.sqrt(df_d['Precipitation'].to_numpy())  # Target variable is square-root transformed
        print(target)
        # Fit the GAM model
        self.gam.fit(features, target)
        self.is_fitted = True
        print("GAM fitting completed.")

    def predict(self, grid_coords, bg):
        """
        Predict trends using the fitted GAM model.
        
        Parameters:
            grid_coords (np.ndarray): Coordinates of the grid where predictions are to be made.
            bg (np.ndarray): Background field values corresponding to grid_coords.
        
        Returns:
            np.ndarray: Predicted trends on the grid.
        """
        if not self.is_fitted:
            raise RuntimeError("The GAM model must be fitted before predictions can be made.")
        
        print("Predicting trends with GAM...")
        
        
    
        # Calculate the square root of the background field for grid_coords
        sqrt_bg_on_grid = np.sqrt(bg)
        print(grid_coords)
        
        # Combine grid_coords with the transformed background field
        grid_features = np.column_stack((grid_coords, sqrt_bg_on_grid.reshape(-1, 1)))
        
        # Use the GAM model to predict trends
        trend = self.gam.predict(grid_features)
        print("GAM predictions completed.")
        return trend
