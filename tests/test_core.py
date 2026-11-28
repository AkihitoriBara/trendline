"""
Unit & Integration Tests for TrendLine Core Math, SQLite DB, and Deque MA.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Ensure project root is importable when running pytest from any directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.linalg import (
    back_substitution,
    dot_product,
    gaussian_elimination,
    modified_gram_schmidt,
    orthogonal_projection,
    vector_norm,
)
from core.regression import fit_polynomial_model
from db.database import (
    get_aggregated_series,
    init_db,
    insert_dataset,
    save_model,
    save_predictions,
)
from dsa.moving_average import sliding_window_moving_average


def test_dot_product_and_norm():
    u = np.array([3.0, 4.0, 0.0])
    v = np.array([1.0, 2.0, 5.0])
    assert abs(dot_product(u, v) - 11.0) < 1e-12
    assert abs(vector_norm(u) - 5.0) < 1e-12


def test_gaussian_elimination_with_pivoting_and_back_substitution():
    # First entry is 0, forcing partial pivoting row swap
    M = np.array([[0.0, 2.0, 1.0], [1.0, -1.0, 2.0], [2.0, 1.0, -1.0]])
    x_true = np.array([1.0, -2.0, 3.0])
    rhs = M @ x_true
    x_solved = gaussian_elimination(M, rhs)
    assert np.allclose(x_solved, x_true, atol=1e-10)

    R = np.array([[2.0, 3.0, -1.0], [0.0, 4.0, 2.0], [0.0, 0.0, 5.0]])
    y = R @ x_true
    assert np.allclose(back_substitution(R, y), x_true, atol=1e-10)


def test_modified_gram_schmidt_orthonormality_and_qr_reconstruction():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(25, 5))
    Q, R = modified_gram_schmidt(A)

    # Check Q^T Q = I_5
    identity = np.eye(5)
    assert np.allclose(Q.T @ Q, identity, atol=1e-10)

    # Check R is upper triangular
    assert np.allclose(np.tril(R, k=-1), 0.0, atol=1e-12)

    # Check Q R = A
    assert np.allclose(Q @ R, A, atol=1e-10)


def test_both_methods_match_reference_lstsq_and_orthogonality():
    t = np.arange(1, 37, dtype=np.float64)
    rng = np.random.default_rng(123)
    b = 50.0 + 4.0 * t - 0.05 * (t ** 2) + rng.normal(0.0, 3.0, size=len(t))

    for degree in range(1, 6):
        res = fit_polynomial_model(t, b, degree=degree)

        # Both from-scratch solvers agree with np.linalg.lstsq reference check
        assert np.allclose(
            res["coefficients_normal"], res["coefficients_reference_lstsq"], atol=1e-6
        )
        assert np.allclose(
            res["coefficients_gs"], res["coefficients_reference_lstsq"], atol=1e-8
        )

        # Orthogonal projection identity: A x_hat == Q(Q^T b)
        proj = orthogonal_projection(res["Q"], b)
        assert np.allclose(res["predictions"], proj, atol=1e-8)

        # Residual orthogonality: A^T r ~ 0 and Q^T r ~ 0
        assert res["max_abs_At_r"] < 1e-7
        assert res["max_abs_Qt_r"] < 1e-7


def test_deque_moving_average_matches_sql_window_function(tmp_path):
    db_path = tmp_path / "test_trendline.db"
    init_db(db_path)

    # Test with sales dataset (daily -> monthly aggregation)
    sales_df = pd.read_csv(PROJECT_ROOT / "data" / "sample_sales.csv")
    norm_sales = sales_df.rename(columns={"date": "period_date", "sales": "value"})
    ds_id = insert_dataset("sample_sales", "sales", norm_sales, db_path=db_path)

    for k in [2, 3, 5]:
        agg_df = get_aggregated_series(ds_id, "sales", window_size=k, db_path=db_path)
        assert len(agg_df) == 36

        deque_ma = sliding_window_moving_average(agg_df["value"].tolist(), window_size=k)
        sql_ma = agg_df["sql_moving_avg"].to_numpy(dtype=np.float64)
        max_diff = float(np.max(np.abs(np.array(deque_ma) - sql_ma)))
        assert max_diff < 1e-10

    # Test saving a model and predictions to SQLite
    model_id = save_model(
        dataset_id=ds_id,
        degree=2,
        method="gram_schmidt",
        coefficients=[1.0, 2.0, 3.0],
        train_rmse=4.5,
        test_rmse=5.1,
        db_path=db_path,
    )
    save_predictions(model_id, [37, 38], [250.5, 255.0], db_path=db_path)

    # Test with marks dataset (students -> semester averages)
    marks_df = pd.read_csv(PROJECT_ROOT / "data" / "sample_marks.csv")
    norm_marks = marks_df.rename(columns={"marks": "value"})
    marks_id = insert_dataset("sample_marks", "marks", norm_marks, db_path=db_path)
    agg_marks = get_aggregated_series(marks_id, "marks", window_size=3, db_path=db_path)
    assert len(agg_marks) == 8

    deque_marks_ma = sliding_window_moving_average(
        agg_marks["value"].tolist(), window_size=3
    )
    sql_marks_ma = agg_marks["sql_moving_avg"].to_numpy(dtype=np.float64)
    assert np.max(np.abs(np.array(deque_marks_ma) - sql_marks_ma)) < 1e-10
