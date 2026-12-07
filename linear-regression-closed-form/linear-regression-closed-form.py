import numpy as np

def linear_regression_closed_form(X: list, y: list) -> list:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    X_T = X.T
    XTX = X_T @ X
    XTy = X_T @ y

    w = np.linalg.inv(XTX) @ XTy
    return w.tolist()