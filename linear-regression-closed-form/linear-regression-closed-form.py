import numpy as np

def linear_regression_closed_form(X: list, y: list) -> list:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.linalg.solve(X.T @ X, X.T @ y).tolist()