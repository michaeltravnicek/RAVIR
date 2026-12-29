import numpy as np


def split(x: np.ndarray, c: np.ndarray):
    """Least squares c = a + g * x: (a, g), this contrast part, and the rest."""
    A = np.stack([np.ones(x.size), x.ravel()], 1)
    w = np.linalg.lstsq(A, c.ravel().astype(np.float64), rcond=None)[0]
    line = (A @ w).reshape(x.shape)
    return w, line, c - line
