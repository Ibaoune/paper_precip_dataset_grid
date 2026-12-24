import numpy as np
from scipy.optimize import minimize

class GAM:
    """
    Custom Generalized Additive Model implementation using penalized least squares.
    Supports smoothing splines for multivariate inputs with customizable functional terms.
    """
    def __init__(self, terms, lam=0.1):
        # Initialize the model with terms and penalization parameter
        self.terms = terms  # List of terms (functions) to include in the model
        self.lam = lam  # Penalization parameter to control overfitting
        self.coefs = None  # To store coefficients after fitting
        self.design_matrix = None  # To store the design matrix

    def _generate_design_matrix(self, X):
        """Generate the design matrix based on specified terms."""
        design_matrix = []
        for term in self.terms:
            # Apply each term function to the input data
            design_matrix.append(term(X))
        return np.hstack(design_matrix)  # Combine all terms into one matrix

    def fit(self, X, y):
        """Fit the GAM model using penalized least squares."""
        # Generate the design matrix
        self.design_matrix = self._generate_design_matrix(X)

        # Define the penalization matrix to regularize the model
        penalty = self.lam * np.eye(self.design_matrix.shape[1])

        # Objective function for penalized least squares
        def objective(coefs):
            residuals = y - self.design_matrix @ coefs  # Calculate residuals
            penalty_term = coefs.T @ penalty @ coefs  # Regularization term
            return np.sum(residuals ** 2) + penalty_term  # Total objective

        # Optimize the objective function to find the coefficients
        result = minimize(objective, np.zeros(self.design_matrix.shape[1]))
        self.coefs = result.x  # Store the optimized coefficients

    def predict(self, X):
        """Predict using the fitted GAM model."""
        if self.design_matrix is None:
            raise ValueError("Model is not fitted yet.")  # Ensure the model is fitted
        # Generate the design matrix for the new input
        new_design_matrix = self._generate_design_matrix(X)
        return new_design_matrix @ self.coefs  # Return predictions

# Example functional terms for GAM
# Linear term
def linear_term(X):
    return X

# Cubic spline term
def spline_term(X, n_knots=10):
    knots = np.linspace(X.min(axis=0), X.max(axis=0), n_knots)
    basis = []
    for k in knots:
        basis.append(np.maximum(0, X - k) ** 3)
    return np.hstack(basis)

# Thin-plate spline term
def thin_plate_spline_term(X, centers):
    """Generate thin-plate spline basis functions."""
    def thin_plate_kernel(r):
        return r ** 2 * np.log(r + 1e-12)  # Kernel function with epsilon for stability

    # Compute pairwise distances between points and centers
    distances = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
    return thin_plate_kernel(distances)

# Tensor product term (interaction between two variables)
def tensor_product(X):
    return np.prod(X, axis=1, keepdims=True)

class ThinPlateSpline:
    """
    Custom Thin-Plate Spline interpolation for 2D or 3D fields.
    """
    def __init__(self, function="thin_plate"):
        # Ensure only the thin-plate spline function is used
        if function != "thin_plate":
            raise NotImplementedError("Only 'thin_plate' function is supported.")
        self.function = function
        self.weights = None  # To store interpolation weights
        self.rbf_centers = None  # To store RBF centers

    def _rbf_kernel(self, r):
        """Thin-plate spline kernel."""
        # Define the radial basis function for thin-plate splines
        return r ** 2 * np.log(r + 1e-12)  # Add small epsilon to avoid log(0)

    def fit(self, X, y):
        """Fit the thin-plate spline interpolator."""
        self.rbf_centers = X  # Store the center points for the RBF
        n_points = X.shape[0]
        
        # Compute the pairwise distance matrix between all points
        distances = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
        K = self._rbf_kernel(distances)  # Apply the kernel to the distances

        # Solve for the weights using linear algebra
        self.weights = np.linalg.solve(K + 1e-12 * np.eye(n_points), y)

    def predict(self, X_new):
        """Interpolate at new points."""
        # Compute distances between new points and RBF centers
        distances = np.linalg.norm(X_new[:, None, :] - self.rbf_centers[None, :, :], axis=2)
        K_new = self._rbf_kernel(distances)  # Apply the kernel to the new distances
        return K_new @ self.weights  # Return interpolated values
