"""
SQLite Database Layer for TrendLine
-----------------------------------
Manages datasets, raw observations, SQL aggregation (monthly averages/sums
for sales, per-semester averages for marks), SQL window-function moving
averages, and persistence of fitted models and future predictions.
"""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import pandas as pd

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "trendline.db"


@contextmanager
def get_connection(db_path: Path | str = DEFAULT_DB_PATH):
    """Open a SQLite connection with foreign keys enabled and close it on exit."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the SQLite database file and tables from schema.sql if missing."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)


def insert_dataset(
    name: str,
    kind: str,
    df: pd.DataFrame,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """
    Insert a dataset record and its raw observations into SQLite.

    Expected normalized DataFrame columns:
    - If kind == 'sales': ['period_date', 'value'] (period_date as 'YYYY-MM-DD')
    - If kind == 'marks': ['semester', 'value'] and optional 'student_id'
    """
    if kind not in ("sales", "marks"):
        raise ValueError("kind must be 'sales' or 'marks'.")

    init_db(db_path)

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO datasets (name, kind) VALUES (?, ?)",
            (name, kind),
        )
        dataset_id = int(cursor.lastrowid)

        rows = []
        if kind == "sales":
            for _, row in df.iterrows():
                rows.append(
                    (
                        dataset_id,
                        str(row["period_date"]),
                        None,
                        None,
                        float(row["value"]),
                    )
                )
        else:
            has_student = "student_id" in df.columns
            for _, row in df.iterrows():
                student_val = str(row["student_id"]) if has_student else None
                rows.append(
                    (
                        dataset_id,
                        None,
                        int(row["semester"]),
                        student_val,
                        float(row["value"]),
                    )
                )

        cursor.executemany(
            """
            INSERT INTO observations (dataset_id, period_date, semester, student_id, value)
            VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()

    return dataset_id


def get_aggregated_series(
    dataset_id: int,
    kind: str,
    window_size: int = 3,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """
    Aggregate raw observations into a clean time series using SQL GROUP BY,
    and compute the moving average using a SQL window function:
        AVG(value) OVER (ORDER BY period ROWS BETWEEN k-1 PRECEDING AND CURRENT ROW)
    """
    k = int(window_size)
    if k < 1:
        raise ValueError("window_size must be at least 1.")

    if kind == "sales":
        # Group daily or transaction-level sales into monthly averages and totals
        query = f"""
        WITH monthly AS (
            SELECT
                ROW_NUMBER() OVER (ORDER BY strftime('%Y-%m', period_date)) AS period,
                strftime('%Y-%m', period_date) AS period_label,
                AVG(value) AS value,
                SUM(value) AS total_value,
                COUNT(*) AS obs_count
            FROM observations
            WHERE dataset_id = ?
            GROUP BY strftime('%Y-%m', period_date)
        )
        SELECT
            period,
            period_label,
            value,
            total_value,
            obs_count,
            AVG(value) OVER (
                ORDER BY period
                ROWS BETWEEN {k - 1} PRECEDING AND CURRENT ROW
            ) AS sql_moving_avg
        FROM monthly
        ORDER BY period ASC
        """
    elif kind == "marks":
        # Group student marks by semester using AVG(value)
        query = f"""
        WITH semester_avg AS (
            SELECT
                semester AS period,
                'Semester ' || semester AS period_label,
                AVG(value) AS value,
                COUNT(*) AS obs_count
            FROM observations
            WHERE dataset_id = ?
            GROUP BY semester
        )
        SELECT
            period,
            period_label,
            value,
            obs_count,
            AVG(value) OVER (
                ORDER BY period
                ROWS BETWEEN {k - 1} PRECEDING AND CURRENT ROW
            ) AS sql_moving_avg
        FROM semester_avg
        ORDER BY period ASC
        """
    else:
        raise ValueError("kind must be 'sales' or 'marks'.")

    with get_connection(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=(int(dataset_id),))

    return df


def save_model(
    dataset_id: int,
    degree: int,
    method: str,
    coefficients,
    train_rmse: float,
    test_rmse: float | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Save a fitted regression model and its JSON-encoded coefficients."""
    coef_json = json.dumps([float(c) for c in coefficients])
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO models (dataset_id, degree, method, coefficients, train_rmse, test_rmse)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                int(dataset_id),
                int(degree),
                str(method),
                coef_json,
                float(train_rmse),
                None if test_rmse is None else float(test_rmse),
            ),
        )
        model_id = int(cursor.lastrowid)
        conn.commit()
    return model_id


def save_predictions(
    model_id: int,
    periods,
    predicted_values,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Save future period predictions associated with a saved model."""
    rows = [
        (int(model_id), int(p), float(val))
        for p, val in zip(periods, predicted_values)
    ]
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO predictions (model_id, period, predicted_value)
            VALUES (?, ?, ?)
            """,
            rows,
        )
        conn.commit()


def get_recent_models(
    dataset_id: int,
    limit: int = 10,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Fetch recent saved models and prediction counts for display in the UI."""
    query = """
    SELECT
        m.id AS model_id,
        m.degree,
        m.method,
        m.train_rmse,
        m.test_rmse,
        m.coefficients,
        m.created_at,
        COUNT(p.id) AS saved_predictions
    FROM models m
    LEFT JOIN predictions p ON p.model_id = m.id
    WHERE m.dataset_id = ?
    GROUP BY m.id
    ORDER BY m.id DESC
    LIMIT ?
    """
    with get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=(int(dataset_id), int(limit)))
