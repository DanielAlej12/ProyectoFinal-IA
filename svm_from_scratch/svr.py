import numpy as np
from .kernels import compute_kernel


class MySVR:
    """Regresor epsilon-SVR desde cero usando SMO Exacto Cuadrático a Trozos y WSS (Keerthi/Shevade)."""

    def __init__(self, C: float = 1.0, epsilon: float = 0.1, kernel: str = "rbf",
                 gamma: float | str = "scale", tol: float = 1e-3, max_iter: int = 10000):
        self.C = C
        self.epsilon = epsilon
        self.kernel = kernel
        self.gamma = gamma
        self.tol = tol
        self.max_iter = max_iter

    def _resolve_gamma(self, X: np.ndarray) -> float:
        if isinstance(self.gamma, (int, float)):
            return float(self.gamma)
        if self.gamma == "auto":
            return 1.0 / X.shape[1]
        var = np.var(X)
        return 1.0 / (X.shape[1] * var) if var > 0 else 1.0

    def _solve_piecewise_1d(self, beta_i: float, beta_j: float, f_i: float, f_j: float,
                            eta: float, C: float, eps: float) -> tuple[float, float]:
        """
        Resuelve de forma exacta el subproblema convexo 1D cuadrático a trozos sobre beta_j
        con restricción beta_i + beta_j = s y -C <= beta <= C, evaluando quiebres en 0 y s.
        """
        s = beta_i + beta_j
        L = max(-C, s - C)
        H = min(C, s + C)

        if L >= H - 1e-12:
            return beta_i, beta_j

        # Gradiente base sin términos subdiferenciales de |beta|
        # d(Phi)/d(beta_j) = eta * (beta_j - beta_j_old) + (f_j - f_i) + eps * (sign(beta_j) - sign(beta_i))
        diff_f = f_j - f_i

        # Puntos críticos posibles: bordes [L, H], puntos de quiebre {0, s} y mínimos analíticos por tramo
        candidates = [L, H]
        if L < 0.0 < H:
            candidates.append(0.0)
        if L < s < H:
            candidates.append(s)

        # Evaluar las 4 combinaciones de signos (sg_j in {-1, +1}, sg_i in {-1, +1})
        for sg_j in (-1.0, 1.0):
            for sg_i in (-1.0, 1.0):
                b_j_star = beta_j - (diff_f + eps * (sg_j - sg_i)) / eta
                if L <= b_j_star <= H:
                    candidates.append(b_j_star)

        def objective_1d(bj: float) -> float:
            bi = s - bj
            quad = 0.5 * eta * ((bj - beta_j) ** 2) + diff_f * (bj - beta_j)
            l1 = eps * (abs(bi) + abs(bj))
            return quad + l1

        best_bj = min(candidates, key=objective_1d)
        best_bj = float(np.clip(best_bj, L, H))
        best_bi = s - best_bj
        return best_bi, best_bj

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        n_samples = X.shape[0]
        self.gamma_ = self._resolve_gamma(X)

        K = compute_kernel(X, X, kernel=self.kernel, gamma=self.gamma_)
        beta = np.zeros(n_samples, dtype=np.float64)  # beta_i = alpha_i - alpha_i*
        # f_i = (K @ beta)_i - y_i
        f = -y.copy()

        for _ in range(self.max_iter):
            # Selección del conjunto de trabajo (WSS - Keerthi/Shevade) por máxima violación KKT
            # Conjuntos I_up (donde beta_i puede aumentar) e I_low (donde beta_i puede disminuir)
            g_up = np.full(n_samples, -np.inf)
            g_low = np.full(n_samples, np.inf)

            for idx in range(n_samples):
                b_val = beta[idx]
                fi = f[idx]
                # Puede aumentar beta_idx:
                if b_val < -1e-9:
                    # En (-C, 0): subgradiente es -eps
                    g_up[idx] = -(fi - self.epsilon)
                elif b_val < self.C - 1e-9:
                    # En [0, C): subgradiente es +eps
                    g_up[idx] = -(fi + self.epsilon)

                # Puede disminuir beta_idx:
                if b_val > 1e-9:
                    # En (0, C]: subgradiente es +eps
                    g_low[idx] = -(fi + self.epsilon)
                elif b_val > -self.C + 1e-9:
                    # En (-C, 0]: subgradiente es -eps
                    g_low[idx] = -(fi - self.epsilon)

            i = int(np.argmax(g_up))
            j = int(np.argmin(g_low))

            # Condición de parada KKT
            if g_up[i] - g_low[j] <= self.tol or i == j:
                break

            eta = K[i, i] + K[j, j] - 2.0 * K[i, j]
            if eta <= 1e-12:
                eta = 1e-12

            bi_old, bj_old = beta[i], beta[j]
            bi_new, bj_new = self._solve_piecewise_1d(
                bi_old, bj_old, f[i], f[j], eta, self.C, self.epsilon
            )

            if abs(bj_new - bj_old) < 1e-9:
                break

            # Actualización vectorizada en O(n) de f = K @ beta - y
            f += (bi_new - bi_old) * K[:, i] + (bj_new - bj_old) * K[:, j]
            beta[i] = bi_new
            beta[j] = bj_new

        # Calcular sesgo b usando vectores de soporte libres (0 < |beta_i| < C)
        free_sv = np.where((np.abs(beta) > 1e-6) & (np.abs(beta) < self.C - 1e-6))[0]
        if len(free_sv) > 0:
            b_vals = -f[free_sv] - self.epsilon * np.sign(beta[free_sv])
            self.b_ = float(np.mean(b_vals))
        else:
            # Respaldo usando todos los vectores dentro del margen
            bound_sv = np.where(np.abs(beta) <= 1e-6)[0]
            if len(bound_sv) > 0:
                self.b_ = float(np.median(-f[bound_sv]))
            else:
                self.b_ = 0.0

        sv_mask = np.abs(beta) > 1e-6
        self.support_ = np.where(sv_mask)[0]
        self.support_vectors_ = X[sv_mask]
        self.dual_coef_ = beta[sv_mask]
        self.beta_ = beta
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        K_test = compute_kernel(X, self.support_vectors_, kernel=self.kernel, gamma=self.gamma_)
        return K_test @ self.dual_coef_ + self.b_