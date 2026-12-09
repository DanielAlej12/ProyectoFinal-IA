import numpy as np


def compute_kernel(X1: np.ndarray, X2: np.ndarray, kernel: str = "rbf", gamma: float | None = None) -> np.ndarray:
    """Calcula la matriz de Gram K(X1, X2) de forma vectorizada."""
    if kernel == "linear":
        return X1 @ X2.T
    elif kernel == "rbf":
        if gamma is None:
            gamma = 1.0 / X1.shape[1]
        # ||x - z||^2 = ||x||^2 + ||z||^2 - 2 x^T z con recorte numérico en cero
        sq_norms_1 = np.sum(X1 ** 2, axis=1, keepdims=True)
        sq_norms_2 = np.sum(X2 ** 2, axis=1, keepdims=True).T
        dist_sq = np.maximum(sq_norms_1 + sq_norms_2 - 2.0 * (X1 @ X2.T), 0.0)
        return np.exp(-gamma * dist_sq)
    else:
        raise ValueError(f"Kernel no soportado: {kernel}. Usa 'linear' o 'rbf'.")