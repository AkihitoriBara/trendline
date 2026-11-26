"""
Least-Squares Linear Regression implemented from scratch using NumPy.

Linear Algebra Overview
-----------------------
Given m data points and n parameters (where typically m > n, making Ax = b an
overdetermined system with no exact solution), we want to find the vector x_hat
that minimizes the squared Euclidean distance ||b - A x||_2^2.

Geometrically:
- The vector A x lies in the column space of A, written Col(A).
- The closest vector in Col(A) to the target vector b is the orthogonal
  projection b_hat = A x_hat.
- Because b_hat is the orthogonal projection of b onto Col(A), the residual
  vector r = b - A x_hat must be orthogonal (perpendicular) to every column of A:
      A^T r = 0
      A^T (b - A x_hat) = 0
      A^T A x_hat = A^T b   (the Normal Equations)

This module implements:
1. Building the design matrix A (polynomial and multiple linear regression).
2. Solving the normal equations A^T A x_hat = A^T b using np.linalg.solve.
3. Solving the same least-squares problem via QR decomposition (A = Q R,
   then R x_hat = Q^T b) as a numerically more stable second method.
4. Verifying both methods against NumPy's reference solver np.linalg.lstsq.
5. Computing predictions, residuals, R^2, RMSE, and verifying A^T r ~ 0.
"""

import numpy as np


def build_polynomial_design_matrix(t, degree: int) -> np.ndarray:
    """
    Build the Vandermonde-style design matrix A for polynomial regression.

    For each time value t_i and polynomial degree d, the i-th row of A is:
        [1, t_i, t_i^2, ..., t_i^d]

    The column of ones corresponds to the intercept term x_0.

    Parameters
    ----------
    t : array-like of shape (m,)
        Input time or month values.
    degree : int
        Polynomial degree (must be >= 1).

    Returns
    -------
    np.ndarray of shape (m, degree + 1)
        The design matrix A.
    """
    if degree < 1:
        raise ValueError("Polynomial degree must be at least 1.")

    t_array = np.asarray(t, dtype=np.float64).reshape(-1)
    m = t_array.shape[0]

    # Start with a column of ones for the intercept (t^0 = 1)
    columns = [np.ones(m, dtype=np.float64)]

    # Append powers t^1, t^2, ..., t^degree
    for power in range(1, degree + 1):
        columns.append(t_array ** power)

    # Stack columns side by side into an (m, degree + 1) matrix
    A = np.column_stack(columns)
    return A


def build_linear_design_matrix(X) -> np.ndarray:
    """
    Build the design matrix A for multiple linear regression.

    Prepends a column of ones (for the intercept x_0) to the feature matrix X:
        A = [1 | x_1 | x_2 | ... | x_p]

    Parameters
    ----------
    X : array-like of shape (m, p) or (m,)
        Feature matrix with m observations and p features.

    Returns
    -------
    np.ndarray of shape (m, p + 1)
        The design matrix A.
    """
    X_array = np.asarray(X, dtype=np.float64)
    if X_array.ndim == 1:
        X_array = X_array.reshape(-1, 1)

    m = X_array.shape[0]
    ones_column = np.ones((m, 1), dtype=np.float64)

    # Combine the intercept column and all feature columns
    A = np.hstack([ones_column, X_array])
    return A


def solve_normal_equations(A: np.ndarray, b: np.ndarray):
    """
    Solve the normal equations A^T A x_hat = A^T b using np.linalg.solve.

    We avoid np.linalg.inv(A^T A) @ A^T b because explicitly inverting a matrix
    is slower and introduces unnecessary floating-point rounding error compared
    to solving the linear system directly with Gaussian elimination / LU.

    Parameters
    ----------
    A : np.ndarray of shape (m, n)
        Design matrix.
    b : np.ndarray of shape (m,)
        Target vector.

    Returns
    -------
    tuple: (x_hat, ATA, ATb)
        x_hat : solved parameter vector of shape (n,)
        ATA   : the normal (Gram) matrix A^T A of shape (n, n)
        ATb   : the right-hand side vector A^T b of shape (n,)
    """
    # Form the square n x n matrix A^T A and the n-vector A^T b
    ATA = A.T @ A
    ATb = A.T @ b

    # Solve the square system (A^T A) x_hat = A^T b
    x_hat = np.linalg.solve(ATA, ATb)
    return x_hat, ATA, ATb


def solve_qr(A: np.ndarray, b: np.ndarray):
    """
    Solve the least-squares problem using reduced QR decomposition.

    Factor A = Q R, where:
    - Q has shape (m, n) with orthonormal columns (Q^T Q = I_n), spanning Col(A).
    - R has shape (n, n) and is upper triangular.

    Substituting A = Q R into the normal equations A^T A x_hat = A^T b:
        R^T Q^T Q R x_hat = R^T Q^T b
        R^T R x_hat       = R^T Q^T b
        R x_hat           = Q^T b   (when A has full column rank, R is invertible)

    This avoids forming A^T A, which squares the condition number of A.

    Parameters
    ----------
    A : np.ndarray of shape (m, n)
        Design matrix.
    b : np.ndarray of shape (m,)
        Target vector.

    Returns
    -------
    tuple: (x_hat, Q, R, QT_b)
    """
    Q, R = np.linalg.qr(A, mode="reduced")
    QT_b = Q.T @ b
    x_hat = np.linalg.solve(R, QT_b)
    return x_hat, Q, R, QT_b


def compute_metrics(b: np.ndarray, b_hat: np.ndarray):
    """
    Compute residuals, R^2 (coefficient of determination), and RMSE.

    Parameters
    ----------
    b : np.ndarray of shape (m,)
        Actual target values.
    b_hat : np.ndarray of shape (m,)
        Predicted values A x_hat (orthogonal projection of b onto Col(A)).

    Returns
    -------
    tuple: (residuals, r_squared, rmse)
    """
    # Residual vector r = b - b_hat = b - A x_hat
    residuals = b - b_hat

    # Sum of squared residuals (SS_res) and total sum of squares (SS_tot)
    ss_res = float(np.sum(residuals ** 2))
    b_mean = float(np.mean(b))
    ss_tot = float(np.sum((b - b_mean) ** 2))

    # R^2 = 1 - SS_res / SS_tot (measures fraction of variance explained by Col(A))
    if ss_tot == 0.0:
        r_squared = 1.0 if ss_res == 0.0 else 0.0
    else:
        r_squared = 1.0 - (ss_res / ss_tot)

    # Root Mean Squared Error (average error magnitude in target units)
    m = len(b)
    rmse = float(np.sqrt(ss_res / m))

    return residuals, r_squared, rmse


def fit_least_squares(A: np.ndarray, b) -> dict:
    """
    Fit a least-squares model on design matrix A and target vector b.

    Solves the system with three methods to demonstrate and verify the math:
    1. Normal Equations:  A^T A x_hat = A^T b
    2. QR Decomposition:  R x_hat = Q^T b
    3. Reference Solver:  np.linalg.lstsq(A, b)

    Also checks the geometric orthogonality condition A^T r ~ 0.

    Parameters
    ----------
    A : np.ndarray of shape (m, n)
        Design matrix (m observations, n parameters including intercept).
    b : array-like of shape (m,)
        Target vector.

    Returns
    -------
    dict
        Dictionary containing solved coefficients, intermediate matrices,
        predictions, residuals, error metrics, method comparisons, and
        orthogonality check results.
    """
    A_mat = np.asarray(A, dtype=np.float64)
    b_vec = np.asarray(b, dtype=np.float64).reshape(-1)

    if A_mat.ndim != 2:
        raise ValueError("Design matrix A must be 2-dimensional.")

    m, n = A_mat.shape
    if b_vec.shape[0] != m:
        raise ValueError(
            f"Row count mismatch: A has {m} rows, but b has {b_vec.shape[0]} entries."
        )
    if m < n:
        raise ValueError(
            f"System is underdetermined ({m} rows < {n} parameters). "
            "Need at least as many rows as parameters."
        )

    # Check matrix rank to catch duplicate or linearly dependent columns early
    rank = int(np.linalg.matrix_rank(A_mat))
    if rank < n:
        raise ValueError(
            f"Design matrix A does not have full column rank (rank {rank} < {n}). "
            "Check for constant or duplicate columns."
        )

    # Method 1: Normal Equations (A^T A x_hat = A^T b)
    x_normal, ATA, ATb = solve_normal_equations(A_mat, b_vec)

    # Method 2: QR Decomposition (A = QR, then R x_hat = Q^T b)
    x_qr, Q, R, QT_b = solve_qr(A_mat, b_vec)

    # Method 3: Reference verification with np.linalg.lstsq
    x_lstsq, _, _, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)

    # Projection of b onto Col(A): b_hat = A x_hat
    predictions = A_mat @ x_normal

    # Residuals and goodness-of-fit metrics
    residuals, r_squared, rmse = compute_metrics(b_vec, predictions)

    # Geometric orthogonality check: r must be perpendicular to every column of A
    At_r = A_mat.T @ residuals
    orthogonality_max_abs = float(np.max(np.abs(At_r)))
    orthogonality_norm = float(np.linalg.norm(At_r))

    # Compare the three solvers numerically
    diff_normal_qr = float(np.max(np.abs(x_normal - x_qr)))
    diff_normal_lstsq = float(np.max(np.abs(x_normal - x_lstsq)))
    diff_qr_lstsq = float(np.max(np.abs(x_qr - x_lstsq)))

    all_methods_match = bool(
        np.allclose(x_normal, x_lstsq, rtol=1e-5, atol=1e-6)
        and np.allclose(x_qr, x_lstsq, rtol=1e-5, atol=1e-6)
    )

    return {
        "A": A_mat,
        "b": b_vec,
        "m": m,
        "n": n,
        "rank": rank,
        "ATA": ATA,
        "ATb": ATb,
        "Q": Q,
        "R": R,
        "QT_b": QT_b,
        "coefficients": x_normal,
        "coefficients_qr": x_qr,
        "coefficients_lstsq": x_lstsq,
        "predictions": predictions,
        "residuals": residuals,
        "r_squared": r_squared,
        "rmse": rmse,
        "At_r": At_r,
        "orthogonality_max_abs": orthogonality_max_abs,
        "orthogonality_norm": orthogonality_norm,
        "diff_normal_qr": diff_normal_qr,
        "diff_normal_lstsq": diff_normal_lstsq,
        "diff_qr_lstsq": diff_qr_lstsq,
        "all_methods_match": all_methods_match,
    }


def predict(A: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """
    Compute predicted target values b_hat = A x_hat for a design matrix A.

    Parameters
    ----------
    A : np.ndarray of shape (k, n)
        Design matrix for k new (or existing) observations.
    coefficients : np.ndarray of shape (n,)
        Fitted parameter vector x_hat.

    Returns
    -------
    np.ndarray of shape (k,)
        Predicted values.
    """
    return np.asarray(A, dtype=np.float64) @ np.asarray(coefficients, dtype=np.float64)

