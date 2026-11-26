"""
Generate sample datasets for TrendLine using a fixed random seed.

Creates two CSV files in the same directory as this script:
1. sales_data.csv    -- 36 months of sales (trend + seasonality + noise)
2. student_marks.csv -- 100 students with 4 study/assessment features and final marks
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_sales_data(seed: int = 42) -> pd.DataFrame:
    """Create 36 months of realistic sales data with trend, seasonality, and noise."""
    rng = np.random.default_rng(seed)

    # Months 1 through 36 (3 full years)
    months = np.arange(1, 37, dtype=int)

    # Underlying quadratic growth trend + 12-month seasonal cycle + random noise
    trend = 120.0 + 3.8 * months + 0.08 * (months ** 2)
    seasonality = 18.0 * np.sin(2.0 * np.pi * months / 12.0)
    noise = rng.normal(loc=0.0, scale=8.5, size=len(months))

    sales = np.round(trend + seasonality + noise, 2)

    return pd.DataFrame(
        {
            "month": months,
            "sales": sales,
        }
    )


def generate_student_marks(seed: int = 42) -> pd.DataFrame:
    """Create 100 synthetic student records for multiple linear regression."""
    rng = np.random.default_rng(seed)
    n_students = 100

    # Independent features for each student
    midterm_mark = np.round(rng.uniform(42.0, 96.0, size=n_students), 1)
    attendance_pct = np.round(rng.uniform(55.0, 100.0, size=n_students), 1)
    weekly_study_hours = np.round(rng.uniform(2.0, 20.0, size=n_students), 1)
    assignment_avg = np.round(rng.uniform(48.0, 98.0, size=n_students), 1)

    # True linear relationship plus realistic exam-day noise
    noise = rng.normal(loc=0.0, scale=3.8, size=n_students)
    raw_final = (
        5.0
        + 0.42 * midterm_mark
        + 0.14 * attendance_pct
        + 0.95 * weekly_study_hours
        + 0.25 * assignment_avg
        + noise
    )
    final_mark = np.round(np.clip(raw_final, 0.0, 100.0), 1)

    return pd.DataFrame(
        {
            "midterm_mark": midterm_mark,
            "attendance_pct": attendance_pct,
            "weekly_study_hours": weekly_study_hours,
            "assignment_avg": assignment_avg,
            "final_mark": final_mark,
        }
    )


def main() -> None:
    """Generate and save both sample CSV files into the data/ folder."""
    data_dir = Path(__file__).resolve().parent

    sales_df = generate_sales_data(seed=42)
    sales_path = data_dir / "sales_data.csv"
    sales_df.to_csv(sales_path, index=False)

    marks_df = generate_student_marks(seed=42)
    marks_path = data_dir / "student_marks.csv"
    marks_df.to_csv(marks_path, index=False)

    print(f"Saved {len(sales_df)} rows to {sales_path}")
    print(f"Saved {len(marks_df)} rows to {marks_path}")


if __name__ == "__main__":
    main()

