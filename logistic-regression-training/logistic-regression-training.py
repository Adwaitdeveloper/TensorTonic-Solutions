import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return 0.5 * (1.0 + np.tanh(0.5 * z))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    N, D = X.shape

    w = np.zeros(D, dtype=float)
    b = 0.0

    scale = lr / N
    X_T_scaled = scale * X.T  # precompute (lr / N) * X^T once

    for _ in range(steps):
        p = 0.5 * (1.0 + np.tanh(0.5 * (X @ w + b)))
        err = p - y
        w -= X_T_scaled @ err
        b -= scale * err.sum()

    return w, float(b)