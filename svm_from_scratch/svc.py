import numpy as np
from .kernels import compute_kernel


class MySVC:
    """Clasificador SVM binario desde cero usando el algoritmo SMO de Platt (1998)."""

    def __init__(self, C: float = 1.0, kernel: str = "rbf", gamma: float | str = "scale",
                 tol: float = 1e-3, max_passes: int = 10, max_iter: int = 5000, random_state: int = 42):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.tol = tol
        self.max_passes = max_passes
        self.max_iter = max_iter
        self.random_state = random_state

    def _resolve_gamma(self, X: np.ndarray) -> float:
        if isinstance(self.gamma, (int, float)):
            return float(self.gamma)
        if self.gamma == "auto":
            return 1.0 / X.shape[1]
        var = np.var(X)
        return 1.0 / (X.shape[1] * var) if var > 0 else 1.0

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        y_raw = np.asarray(y)
        self.classes_ = np.unique(y_raw)
        if len(self.classes_) != 2:
            raise ValueError("MySVC soporta clasificación binaria únicamente.")

        # Mapear etiquetas a {-1, +1}
        y_bin = np.where(y_raw == self.classes_[1], 1.0, -1.0)
        n_samples = X.shape[0]
        self.gamma_ = self._resolve_gamma(X)

        rng = np.random.default_rng(self.random_state)
        K = compute_kernel(X, X, kernel=self.kernel, gamma=self.gamma_)

        alphas = np.zeros(n_samples, dtype=np.float64)
        b = 0.0
        # Caché incremental de errores: E_i = f(x_i) - y_i
        errors = -y_bin.copy()

        passes = 0
        iters = 0
        examine_all = True

        while (passes < self.max_passes or examine_all) and iters < self.max_iter:
            num_changed = 0
            if examine_all:
                indices = range(n_samples)
            else:
                indices = np.where((alphas > 1e-8) & (alphas < self.C - 1e-8))[0]

            for i2 in indices:
                y2 = y_bin[i2]
                alpha2 = alphas[i2]
                E2 = errors[i2]
                r2 = E2 * y2

                # Verificar violación de condiciones KKT
                if (r2 < -self.tol and alpha2 < self.C) or (r2 > self.tol and alpha2 > 0):
                    # Heurística de segunda elección: maximizar |E1 - E2| entre multiplicadores libres
                    non_bound = np.where((alphas > 1e-8) & (alphas < self.C - 1e-8))[0]
                    if len(non_bound) > 1:
                        i1 = non_bound[np.argmax(np.abs(errors[non_bound] - E2))]
                        if i1 == i2:
                            candidates = [idx for idx in non_bound if idx != i2]
                            i1 = rng.choice(candidates)
                    else:
                        candidates = [idx for idx in range(n_samples) if idx != i2]
                        i1 = rng.choice(candidates)

                    if self._take_step(i1, i2, alphas, y_bin, K, errors, b_container := [b]):
                        b = b_container[0]
                        num_changed += 1
                    iters += 1

            if examine_all:
                examine_all = False
            elif num_changed == 0:
                examine_all = True
                passes += 1

        self.b_ = b
        sv_mask = alphas > 1e-7
        self.support_ = np.where(sv_mask)[0]
        self.support_vectors_ = X[sv_mask]
        self.dual_coef_ = alphas[sv_mask] * y_bin[sv_mask]
        self.alphas_ = alphas
        return self

    def _take_step(self, i1: int, i2: int, alphas: np.ndarray, y: np.ndarray,
                   K: np.ndarray, errors: np.ndarray, b_container: list) -> bool:
        if i1 == i2:
            return False

        alpha1, alpha2 = alphas[i1], alphas[i2]
        y1, y2 = y[i1], y[i2]
        E1, E2 = errors[i1], errors[i2]
        b = b_container[0]
        s = y1 * y2

        # Límites [L, H] para mantener 0 <= alpha <= C y sum(alpha_i * y_i) = 0
        if y1 != y2:
            L = max(0.0, alpha2 - alpha1)
            H = min(self.C, self.C + alpha2 - alpha1)
        else:
            L = max(0.0, alpha2 + alpha1 - self.C)
            H = min(self.C, alpha2 + alpha1)

        if L >= H - 1e-12:
            return False

        eta = K[i1, i1] + K[i2, i2] - 2.0 * K[i1, i2]
        if eta > 1e-12:
            a2_new = alpha2 + y2 * (E1 - E2) / eta
            a2_new = np.clip(a2_new, L, H)
        else:
            # Caso degenerado (eta <= 0): evaluar función objetivo en los extremos L y H
            f1 = y1 * (E1 + b) - alpha1 * K[i1, i1] - s * alpha2 * K[i1, i2]
            f2 = y2 * (E2 + b) - s * alpha1 * K[i1, i2] - alpha2 * K[i2, i2]
            L1 = alpha1 + s * (alpha2 - L)
            H1 = alpha1 + s * (alpha2 - H)
            psi_L = L1 * f1 + L * f2 + 0.5 * (L1 ** 2) * K[i1, i1] + 0.5 * (L ** 2) * K[i2, i2] + s * L * L1 * K[i1, i2]
            psi_H = H1 * f1 + H * f2 + 0.5 * (H1 ** 2) * K[i1, i1] + 0.5 * (H ** 2) * K[i2, i2] + s * H * H1 * K[i1, i2]
            if psi_L < psi_H - 1e-12:
                a2_new = L
            elif psi_H < psi_L - 1e-12:
                a2_new = H
            else:
                a2_new = alpha2

        if abs(a2_new - alpha2) < 1e-8 * (a2_new + alpha2 + 1e-8):
            return False

        a1_new = alpha1 + s * (alpha2 - a2_new)

        # Actualizar sesgo b
        b1 = b - E1 - y1 * (a1_new - alpha1) * K[i1, i1] - y2 * (a2_new - alpha2) * K[i1, i2]
        b2 = b - E2 - y1 * (a1_new - alpha1) * K[i1, i2] - y2 * (a2_new - alpha2) * K[i2, i2]

        if 0.0 < a1_new < self.C:
            b_new = b1
        elif 0.0 < a2_new < self.C:
            b_new = b2
        else:
            b_new = 0.5 * (b1 + b2)

        # Actualización vectorizada en O(n) de la caché de errores E_i
        delta1 = y1 * (a1_new - alpha1)
        delta2 = y2 * (a2_new - alpha2)
        errors += delta1 * K[:, i1] + delta2 * K[:, i2] + (b_new - b)

        alphas[i1] = a1_new
        alphas[i2] = a2_new
        b_container[0] = b_new
        return True

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        K_test = compute_kernel(X, self.support_vectors_, kernel=self.kernel, gamma=self.gamma_)
        return K_test @ self.dual_coef_ + self.b_

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        return np.where(scores >= 0.0, self.classes_[1], self.classes_[0])