"""
Linear Algebra Primitives Implemented From Scratch
------------------------------------------------
This module implements the core linear algebra algorithms used for
least-squares regression without calling high-level solvers such as
np.linalg.solve, np.linalg.qr, np.linalg.inv, or np.polyfit.

Implemented algorithms:
1. dot_product            -- Euclidean inner product <u, v> = sum(u_i * v_i)
2. vector_norm            -- Euclidean (L2) norm ||v||_2 = sqrt(<v, v>)
3. modified_gram_schmidt  -- Orthonormalizes columns of A into A = Q R
4. back_substitution      -- Solves upper-triangular system R x = y
5. gaussian_elimination   -- Solves square system M x = rhs using partial pivoting
6. orthogonal_projection  -- Projects b onto Col(A) via p = Q (Q^T b)
7. condition_number       -- Diagnostic condition number kappa(M)
"""

import math
import numpy as np


def dot_product(u, v) -> float:
    """
    Compute the Euclidean inner product (dot product) of two 1D vectors:
        <u, v> = u_0*v_0 + u_1*v_1 + ... + u_{m-1}*v_{m-1}
    """
    u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
    v_arr = np.asarray(v, dtype=np.float64).reshape(-1)

    if u_arr.shape[0] != v_arr.shape[0]:
        raise ValueError(
            f"Vector length mismatch in dot_product: {u_arr.shape[0]} vs {v_arr.shape[0]}."
        )

    total = 0.0
    for i in range(u_arr.shape[0]):
        total += float(u_arr[i]) * float(v_arr[i])
    return total


def vector_norm(v) -> float:
    """
    Compute the Euclidean (L2) norm of a vector:
        ||v||_2 = sqrt(<v, v>)
    """
    return math.sqrt(dot_product(v, v))


def modified_gram_schmidt(A):
    """
    Compute the reduced QR factorization A = Q R using Modified Gram-Schmidt.

    Given an m x n matrix A (with m >= n and linearly independent columns):
    - Q has shape (m, n) with orthonormal columns: <q_i, q_j> = 1 if i == j else 0.
      These columns form an orthonormal basis for the column space Col(A).
    - R has shape (n, n) and is upper triangular, storing how each original
      column of A is built from the orthonormal basis vectors in Q.

    Modified Gram-Schmidt subtracts each new unit vector q_j from all remaining
    columns immediately, which gives much better orthogonality in floating point
    than classical Gram-Schmidt.
    """
    A_mat = np.asarray(A, dtype=np.float64)
    if A_mat.ndim != 2:
        raise ValueError("Input A must be a 2D matrix.")

    m, n = A_mat.shape
    if m < n:
        raise ValueError(
            f"Cannot compute QR of {m}x{n} matrix: need m >= n for full column rank."
        )

    # Copy A so we can orthogonalize remaining columns in place
    V = A_mat.copy()
    Q = np.zeros((m, n), dtype=np.float64)
    R = np.zeros((n, n), dtype=np.float64)

    for j in range(n):
        # Length of the current orthogonalized column becomes R[j, j]
        norm_j = vector_norm(V[:, j])
        if norm_j <= 1e-12:
            raise ValueError(
                f"Column {j} is linearly dependent (norm={norm_j:.2e}); "
                "cannot construct an orthonormal basis."
            )

        R[j, j] = norm_j
        Q[:, j] = V[:, j] / norm_j

        # Remove the component along q_j from every subsequent column k > j
        for k in range(j + 1, n):
            proj_coeff = dot_product(Q[:, j], V[:, k])
            R[j, k] = proj_coeff
            V[:, k] = V[:, k] - proj_coeff * Q[:, j]

    return Q, R


def back_substitution(R, y) -> np.ndarray:
    """
    Solve an upper-triangular linear system R x = y using back substitution.

    Starting from the last equation (which has only one unknown x_{n-1}) and
    working upward to row 0:
        x_i = (y_i - sum_{j=i+1}^{n-1} R[i, j] * x_j) / R[i, i]
    """
    R_mat = np.asarray(R, dtype=np.float64)
    y_vec = np.asarray(y, dtype=np.float64).reshape(-1)

    n = R_mat.shape[0]
    if R_mat.shape != (n, n) or y_vec.shape[0] != n:
        raise ValueError("Shape mismatch in back_substitution.")

    x = np.zeros(n, dtype=np.float64)

    for i in range(n - 1, -1, -1):
        rhs_val = float(y_vec[i])
        for j in range(i + 1, n):
            rhs_val -= float(R_mat[i, j]) * float(x[j])

        diag = float(R_mat[i, i])
        if abs(diag) <= 1e-14:
            raise ValueError(f"Zero or near-zero diagonal R[{i}, {i}] = {diag:.2e}.")

        x[i] = rhs_val / diag

    return x


def gaussian_elimination(M, rhs) -> np.ndarray:
    """
    Solve a square linear system M x = rhs using Gaussian elimination with
    partial pivoting followed by back substitution.

    Partial pivoting swaps the row with the largest absolute value in the
    current column into the pivot position, preventing division by small
    numbers and reducing floating-point rounding errors.
    """
    U = np.asarray(M, dtype=np.float64).copy()
    b_work = np.asarray(rhs, dtype=np.float64).reshape(-1).copy()

    n = U.shape[0]
    if U.shape != (n, n) or b_work.shape[0] != n:
        raise ValueError("Shape mismatch in gaussian_elimination.")

    # Forward elimination: turn U into an upper-triangular matrix
    for col in range(n):
        # 1. Find the row with the largest |U[row, col]| at or below the diagonal
        pivot_row = col
        max_val = abs(float(U[col, col]))
        for row in range(col + 1, n):
            candidate = abs(float(U[row, col]))
            if candidate > max_val:
                max_val = candidate
                pivot_row = row

        if max_val <= 1e-14:
            raise ValueError(
                f"Matrix is singular or nearly singular at column {col} "
                f"(pivot={max_val:.2e})."
            )

        # 2. Swap the pivot row into position `col`
        if pivot_row != col:
            U[[col, pivot_row], :] = U[[pivot_row, col], :]
            b_work[col], b_work[pivot_row] = b_work[pivot_row], b_work[col]

        # 3. Eliminate entries below the pivot in column `col`
        pivot_val = float(U[col, col])
        for row in range(col + 1, n):
            factor = float(U[row, col]) / pivot_val
            if factor != 0.0:
                U[row, col:] = U[row, col:] - factor * U[col, col:]
                U[row, col] = 0.0
                b_work[row] = b_work[row] - factor * b_work[col]

    # Solve the resulting upper-triangular system
    return back_substitution(U, b_work)


def orthogonal_projection(Q, b) -> np.ndarray:
    """
    Compute the orthogonal projection of vector b onto Col(A) = span(Q):
        p = Q (Q^T b) = sum_{j=0}^{n-1} <q_j, b> * q_j

    Because the columns q_j of Q are orthonormal, each coordinate along q_j
    is simply the dot product <q_j, b>.
    """
    Q_mat = np.asarray(Q, dtype=np.float64)
    b_vec = np.asarray(b, dtype=np.float64).reshape(-1)

    m, n = Q_mat.shape
    if b_vec.shape[0] != m:
        raise ValueError("Vector b length must match number of rows in Q.")

    p = np.zeros(m, dtype=np.float64)
    for j in range(n):
        q_j = Q_mat[:, j]
        coord = dot_product(q_j, b_vec)
        p = p + coord * q_j

    return p


def condition_number(M) -> float:
    """
    Diagnostic helper returning the 2-norm condition number kappa(M).
    Used only for numerical stability analysis (not for fitting).
    """
    M_arr = np.asarray(M, dtype=np.float64)
    try:
        val = float(np.linalg.cond(M_arr))
        return val
    except np.linalg.LinAlgError:
        return float("inf")
