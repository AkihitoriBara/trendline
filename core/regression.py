"""
Polynomial Least-Squares Regression & Train/Test Overfitting Analysis
---------------------------------------------------------------------
Builds scaled polynomial design matrices and fits degrees 1 through 5 using
BOTH from-scratch solvers:
1. Normal Equations: A^T A x_hat = A^T b  (via Gaussian elimination)
2. Modified Gram-Schmidt: A = Q R, R x_hat = Q^T b  (via back substitution)

Why we scale the time variable t to [-1, 1]:
If t represents raw period numbers (like 1..36) or years (like 2023..2026),
higher powers like t^5 grow huge while the intercept column stays 1. That
makes the columns of A differ by many orders of magnitude, causing A^T A to
become severely ill-conditioned (kappa(A^T A) = kappa(A)^2) and lose accuracy.
Mapping t linearly onto [-1, 1] keeps every power s^0, s^1, ..., s^5 bounded
in [-1, 1], keeping the math numerically stable up to degree 5.
"""

import math
import numpy as np

from core.linalg import (
    back_substitution,
    condition_number,
    dot_product,
    gaussian_elimination,
    modified_gram_schmidt,
    orthogonal_projection,
    vector_norm,
)


def scale_time(t, t_min: float | None = None, t_max: float | None = None):
    """
    Linearly scale time values t into the range [-1, 1]:
        s = 2 * (t - t_min) / (t_max - t_min) - 1

    When evaluating test data or future forecasts, pass the training set's
    t_min and t_max so predictions use the exact same coordinate transform.
    """
    t_arr = np.asarray(t, dtype=np.float64).reshape(-1)
    if t_arr.shape[0] == 0:
        raise ValueError("Time array t cannot be empty.")

    actual_min = float(np.min(t_arr)) if t_min is None else float(t_min)
    actual_max = float(np.max(t_arr)) if t_max is None else float(t_max)

    span = actual_max - actual_min
    if span == 0.0:
        raise ValueError("Cannot scale time when all t values are identical.")

    t_scaled = 2.0 * (t_arr - actual_min) / span - 1.0
    return t_scaled, actual_min, actual_max


def build_polynomial_design_matrix(t_scaled, degree: int) -> np.ndarray:
    """
    Construct the m x (degree + 1) polynomial design matrix A:
        row i = [1, s_i, s_i^2, ..., s_i^degree]
    where s_i is the scaled time variable.
    """
    if degree < 1:
        raise ValueError("Polynomial degree must be at least 1.")

    s_arr = np.asarray(t_scaled, dtype=np.float64).reshape(-1)
    m = s_arr.shape[0]

    A = np.ones((m, degree + 1), dtype=np.float64)
    for power in range(1, degree + 1):
        A[:, power] = s_arr ** power

    return A


def fit_normal_equations(A: np.ndarray, b: np.ndarray):
    """
    Solve the normal equations A^T A x_hat = A^T b using our Gaussian elimination
    with partial pivoting.
    """
    ATA = A.T @ A
    ATb = A.T @ b
    x_hat = gaussian_elimination(ATA, ATb)
    return x_hat, ATA, ATb


def fit_gram_schmidt(A: np.ndarray, b: np.ndarray):
    """
    Solve least squares via Modified Gram-Schmidt:
    1. Factor A = Q R (Q has orthonormal columns, R is upper triangular)
    2. Compute Q^T b using dot products with each basis vector q_j
    3. Solve R x_hat = Q^T b using back substitution
    4. Compute the orthogonal projection p = Q (Q^T b)
    """
    Q, R = modified_gram_schmidt(A)

    n = Q.shape[1]
    qt_b = np.zeros(n, dtype=np.float64)
    for j in range(n):
        qt_b[j] = dot_product(Q[:, j], b)

    x_hat = back_substitution(R, qt_b)
    projection = orthogonal_projection(Q, b)
    return x_hat, Q, R, qt_b, projection


def compute_rmse(b: np.ndarray, b_hat: np.ndarray) -> float:
    """Compute Root Mean Squared Error: ||b - b_hat||_2 / sqrt(m)."""
    diff = np.asarray(b, dtype=np.float64) - np.asarray(b_hat, dtype=np.float64)
    m = diff.shape[0]
    return vector_norm(diff) / math.sqrt(m)


def compute_r_squared(b: np.ndarray, b_hat: np.ndarray) -> float:
    """Compute R^2 = 1 - SS_res / SS_tot."""
    b_arr = np.asarray(b, dtype=np.float64)
    pred_arr = np.asarray(b_hat, dtype=np.float64)
    residuals = b_arr - pred_arr

    ss_res = dot_product(residuals, residuals)
    centered = b_arr - float(np.mean(b_arr))
    ss_tot = dot_product(centered, centered)

    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - (ss_res / ss_tot)


def fit_polynomial_model(
    t,
    b,
    degree: int,
    t_min: float | None = None,
    t_max: float | None = None,
) -> dict:
    """
    Fit a degree-d polynomial using BOTH Normal Equations and Modified Gram-Schmidt,
    and verify both against np.linalg.lstsq (independent reference check).

    Also computes residuals r = b - p, checks orthogonality (A^T r ~ 0 and
    <q_j, r> ~ 0), and records condition numbers of A^T A and R.
    """
    t_arr = np.asarray(t, dtype=np.float64).reshape(-1)
    b_vec = np.asarray(b, dtype=np.float64).reshape(-1)

    if t_arr.shape[0] != b_vec.shape[0]:
        raise ValueError("t and b must have the same number of observations.")

    m = t_arr.shape[0]
    n = degree + 1
    if m < n:
        raise ValueError(
            f"Need at least {n} observations to fit degree {degree} (got {m})."
        )

    t_scaled, used_min, used_max = scale_time(t_arr, t_min=t_min, t_max=t_max)
    A = build_polynomial_design_matrix(t_scaled, degree=degree)

    # Method 1: Normal Equations (A^T A x_hat = A^T b) via Gaussian elimination
    x_normal, ATA, ATb = fit_normal_equations(A, b_vec)

    # Method 2: Modified Gram-Schmidt (A = Q R, R x_hat = Q^T b) via back substitution
    x_gs, Q, R, qt_b, projection = fit_gram_schmidt(A, b_vec)

    # Independent reference check ONLY (not used for fitting)
    x_reference_lstsq, _, _, _ = np.linalg.lstsq(A, b_vec, rcond=None)

    # Predictions b_hat = A x_hat (equals orthogonal projection p = Q(Q^T b))
    predictions_normal = A @ x_normal
    predictions_gs = A @ x_gs
    residuals = b_vec - predictions_gs

    rmse = compute_rmse(b_vec, predictions_gs)
    r_squared = compute_r_squared(b_vec, predictions_gs)

    # Orthogonality checks:
    # 1) A^T r should be ~ 0 (orthogonal to every column of A)
    At_r = np.zeros(n, dtype=np.float64)
    for j in range(n):
        At_r[j] = dot_product(A[:, j], residuals)

    # 2) Q^T r should be ~ 0 (orthogonal to every Gram-Schmidt basis vector q_j)
    Qt_r = np.zeros(n, dtype=np.float64)
    for j in range(n):
        Qt_r[j] = dot_product(Q[:, j], residuals)

    # Verify projection identity: ||A x_hat - Q(Q^T b)||
    projection_diff_norm = vector_norm(predictions_gs - projection)

    # Method agreement diagnostics
    diff_normal_gs = float(np.max(np.abs(x_normal - x_gs)))
    diff_normal_ref = float(np.max(np.abs(x_normal - x_reference_lstsq)))
    diff_gs_ref = float(np.max(np.abs(x_gs - x_reference_lstsq)))

    # Condition numbers: kappa(A^T A) ~ kappa(A)^2 = kappa(R)^2
    cond_ATA = condition_number(ATA)
    cond_R = condition_number(R)

    return {
        "degree": degree,
        "m": m,
        "n": n,
        "exact_interpolation": (m == n),
        "t_raw": t_arr,
        "t_scaled": t_scaled,
        "t_min": used_min,
        "t_max": used_max,
        "A": A,
        "b": b_vec,
        "ATA": ATA,
        "ATb": ATb,
        "Q": Q,
        "R": R,
        "qt_b": qt_b,
        "coefficients_normal": x_normal,
        "coefficients_gs": x_gs,
        "coefficients_reference_lstsq": x_reference_lstsq,
        "predictions": predictions_gs,
        "predictions_normal": predictions_normal,
        "projection": projection,
        "projection_diff_norm": projection_diff_norm,
        "residuals": residuals,
        "rmse": rmse,
        "r_squared": r_squared,
        "At_r": At_r,
        "Qt_r": Qt_r,
        "max_abs_At_r": float(np.max(np.abs(At_r))),
        "max_abs_Qt_r": float(np.max(np.abs(Qt_r))),
        "diff_normal_gs": diff_normal_gs,
        "diff_normal_ref": diff_normal_ref,
        "diff_gs_ref": diff_gs_ref,
        "cond_ATA": cond_ATA,
        "cond_R": cond_R,
    }


def predict_polynomial(
    t_values,
    coefficients: np.ndarray,
    degree: int,
    t_min: float,
    t_max: float,
) -> np.ndarray:
    """
    Evaluate a fitted polynomial at new or existing time points t_values,
    applying the exact same [t_min, t_max] -> [-1, 1] scaling used during fitting.
    """
    t_scaled, _, _ = scale_time(t_values, t_min=t_min, t_max=t_max)
    A_new = build_polynomial_design_matrix(t_scaled, degree=degree)
    return A_new @ np.asarray(coefficients, dtype=np.float64)


def compare_degrees(
    t,
    b,
    test_size: int,
    future_periods: int = 0,
    max_degree: int = 5,
) -> dict:
    """
    Hold out the last `test_size` observations as a test set, fit degrees
    1..max_degree on the remaining training observations, and compare
    training RMSE vs test RMSE to expose overfitting at high degrees.
    """
    t_arr = np.asarray(t, dtype=np.float64).reshape(-1)
    b_arr = np.asarray(b, dtype=np.float64).reshape(-1)
    total = t_arr.shape[0]

    if test_size < 1 or test_size >= total - 1:
        raise ValueError(
            f"test_size must be between 1 and {total - 2} (got {test_size})."
        )

    split_idx = total - test_size
    t_train = t_arr[:split_idx]
    b_train = b_arr[:split_idx]
    t_test = t_arr[split_idx:]
    b_test = b_arr[split_idx:]

    # Use training min/max for scaling so test data never leaks into scaling
    train_min = float(np.min(t_train))
    train_max = float(np.max(t_train))

    t_last = float(np.max(t_arr))
    t_curve_end = t_last + float(future_periods)
    t_dense = np.linspace(float(np.min(t_arr)), t_curve_end, 250)

    degree_results = []
    for deg in range(1, max_degree + 1):
        n_params = deg + 1
        if len(t_train) < n_params:
            degree_results.append(
                {
                    "degree": deg,
                    "n_params": n_params,
                    "n_train": len(t_train),
                    "status": "underdetermined",
                    "exact_interpolation": False,
                    "train_rmse": None,
                    "test_rmse": None,
                    "cond_ATA": None,
                    "cond_R": None,
                    "diff_normal_gs": None,
                    "diff_gs_ref": None,
                    "curve_y": None,
                    "fit": None,
                }
            )
            continue

        fit = fit_polynomial_model(
            t_train, b_train, degree=deg, t_min=train_min, t_max=train_max
        )
        test_preds = predict_polynomial(
            t_test,
            fit["coefficients_gs"],
            degree=deg,
            t_min=train_min,
            t_max=train_max,
        )
        test_rmse = compute_rmse(b_test, test_preds)
        curve_y = predict_polynomial(
            t_dense,
            fit["coefficients_gs"],
            degree=deg,
            t_min=train_min,
            t_max=train_max,
        )

        degree_results.append(
            {
                "degree": deg,
                "n_params": n_params,
                "n_train": len(t_train),
                "status": "ok",
                "exact_interpolation": (len(t_train) == n_params),
                "train_rmse": fit["rmse"],
                "test_rmse": test_rmse,
                "cond_ATA": fit["cond_ATA"],
                "cond_R": fit["cond_R"],
                "diff_normal_gs": fit["diff_normal_gs"],
                "diff_gs_ref": fit["diff_gs_ref"],
                "curve_y": curve_y,
                "fit": fit,
            }
        )

    return {
        "t_train": t_train,
        "b_train": b_train,
        "t_test": t_test,
        "b_test": b_test,
        "t_dense": t_dense,
        "results": degree_results,
    }
