import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    N, D = X.shape

    w = np.zeros(D, dtype=float)
    b = 0.0
    X_T = X.T  # precompute transpose outside the loop

    for _ in range(steps):
        p = _sigmoid(X @ w + b)
        err = p - y
        w -= (lr / N) * (X_T @ err)
        b -= (lr / N) * np.sum(err)

    return w, float(b)