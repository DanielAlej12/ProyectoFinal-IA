import numpy as np
from sklearn.datasets import make_moons, load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.metrics import accuracy_score, f1_score, root_mean_squared_error, r2_score

from svm_from_scratch.kernels import compute_kernel
from svm_from_scratch.svc import MySVC
from svm_from_scratch.svr import MySVR


def test_kernels_symmetry_and_values():
    """Prueba 1: Simetría, diagonal unitaria en RBF y exactitud del kernel lineal."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 5))

    K_lin = compute_kernel(X, X, kernel="linear")
    assert np.allclose(K_lin, K_lin.T), "Kernel lineal debe ser simétrico"
    assert np.allclose(K_lin, X @ X.T)

    K_rbf = compute_kernel(X, X, kernel="rbf", gamma=0.2)
    assert np.allclose(K_rbf, K_rbf.T), "Kernel RBF debe ser simétrico"
    assert np.allclose(np.diag(K_rbf), 1.0), "Diagonal de K_rbf(X, X) debe ser 1"
    assert np.all((K_rbf >= 0.0) & (K_rbf <= 1.0))


def test_mysvc_dual_constraints_and_moons():
    """Prueba 2: Restricciones duales y validación 2D en make_moons (seed=42)."""
    X, y = make_moons(n_samples=200, noise=0.15, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    my_svc = MySVC(C=1.0, kernel="rbf", gamma="scale", tol=1e-4)
    my_svc.fit(X_train_s, y_train)

    y_bin = np.where(y_train == my_svc.classes_[1], 1.0, -1.0)
    assert np.isclose(np.sum(my_svc.alphas_ * y_bin), 0.0, atol=1e-4), "Violación de sum(alpha_i * y_i) = 0"
    assert np.all((my_svc.alphas_ >= -1e-7) & (my_svc.alphas_ <= my_svc.C + 1e-7)), "Alphas fuera de [0, C]"

    acc = accuracy_score(y_test, my_svc.predict(X_test_s))
    assert acc >= 0.90, f"Exactitud esperada >= 0.90 en make_moons, obtenida: {acc:.3f}"


def test_mysvc_parity_with_sklearn_breast_cancer():
    """Prueba 3: Paridad de MySVC vs sklearn.svm.SVC (dif <= 1.0% Accuracy/F1, concordancia >= 99%)."""
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    my_svc = MySVC(C=1.0, kernel="rbf", gamma="scale", tol=1e-4, max_passes=20).fit(X_train_s, y_train)
    sk_svc = SVC(C=1.0, kernel="rbf", gamma="scale", tol=1e-4).fit(X_train_s, y_train)

    pred_my = my_svc.predict(X_test_s)
    pred_sk = sk_svc.predict(X_test_s)

    acc_diff = abs(accuracy_score(y_test, pred_my) - accuracy_score(y_test, pred_sk))
    f1_diff = abs(f1_score(y_test, pred_my) - f1_score(y_test, pred_sk))
    agreement = np.mean(pred_my == pred_sk)

    assert acc_diff <= 0.01, f"Diferencia de Accuracy excede 1%: {acc_diff:.4f}"
    assert f1_diff <= 0.01, f"Diferencia de F1 excede 1%: {f1_diff:.4f}"
    assert agreement >= 0.99, f"Concordancia menor al 99%: {agreement:.4f}"


def test_mysvr_parity_with_sklearn_diabetes():
    """Prueba 4: Paridad de MySVR vs sklearn.svm.SVR (dif <= 1.0% RMSE/R2, r >= 0.999) y restricciones duales."""
    data = load_diabetes()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    my_svr = MySVR(C=100.0, epsilon=10.0, kernel="rbf", gamma="scale", tol=1e-4, max_iter=20000).fit(X_train_s, y_train)
    sk_svr = SVR(C=100.0, epsilon=10.0, kernel="rbf", gamma="scale", tol=1e-4).fit(X_train_s, y_train)

    # Verificar restricciones duales: sum(beta) = 0 y -C <= beta <= C
    assert np.isclose(np.sum(my_svr.beta_), 0.0, atol=1e-4), "Violación de sum(beta_i) = 0"
    assert np.all((my_svr.beta_ >= -my_svr.C - 1e-6) & (my_svr.beta_ <= my_svr.C + 1e-6)), "Betas fuera de [-C, C]"

    pred_my = my_svr.predict(X_test_s)
    pred_sk = sk_svr.predict(X_test_s)

    rmse_my = root_mean_squared_error(y_test, pred_my)
    rmse_sk = root_mean_squared_error(y_test, pred_sk)
    rel_rmse_diff = abs(rmse_my - rmse_sk) / rmse_sk

    r2_diff = abs(r2_score(y_test, pred_my) - r2_score(y_test, pred_sk))
    corr = np.corrcoef(pred_my, pred_sk)[0, 1]

    assert rel_rmse_diff <= 0.01, f"Diferencia relativa en RMSE excede 1%: {rel_rmse_diff:.4f}"
    assert r2_diff <= 0.01, f"Diferencia en R2 excede 1%: {r2_diff:.4f}"
    assert corr >= 0.999, f"Correlación entre predicciones < 0.999: {corr:.6f}"


if __name__ == "__main__":
    test_kernels_symmetry_and_values()
    test_mysvc_dual_constraints_and_moons()
    test_mysvc_parity_with_sklearn_breast_cancer()
    test_mysvr_parity_with_sklearn_diabetes()
    print("4/4 pruebas unitarias aprobadas exitosamente.")