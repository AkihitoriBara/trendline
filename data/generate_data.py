"""
Generate synthetic sample datasets for TrendLine using a fixed random seed (42).

Outputs saved in data/:
1. sample_sales.csv -- ~3 years of daily sales (columns: date, sales)
2. sample_marks.csv -- 60 students across 8 semesters (columns: student_id, semester, marks)
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_sales_data(seed: int = 42) -> pd.DataFrame:
    """
    Generate daily sales for 3 full years (2023-01-01 to 2025-12-31).
    Includes an upward trend, yearly seasonality, and daily random noise.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start="2023-01-01", end="2025-12-31", freq="D")
    n_days = len(dates)

    # Convert days into fractional years/months for smooth trend + seasonality
    t_months = np.arange(n_days, dtype=np.float64) / 30.4375

    trend = 140.0 + 3.2 * t_months + 0.04 * (t_months ** 2)
    seasonality = 28.0 * np.sin(2.0 * np.pi * t_months / 12.0 - 0.5)
    noise = rng.normal(loc=0.0, scale=14.0, size=n_days)

    sales = np.round(np.maximum(20.0, trend + seasonality + noise), 2)

    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "sales": sales,
        }
    )


def generate_marks_data(seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic marks for 60 students over 8 semesters.
    Includes a realistic semester progression, small cohort effects, and noise.
    """
    rng = np.random.default_rng(seed)
    n_students = 60
    n_semesters = 8

    # Slight semester-to-semester variation around a smooth quadratic progression
    semester_shifts = rng.normal(loc=0.0, scale=1.4, size=n_semesters)
    student_baselines = rng.normal(loc=0.0, scale=5.5, size=n_students)

    records = []
    for sem in range(1, n_semesters + 1):
        sem_base = 63.0 + 3.6 * sem - 0.22 * (sem ** 2) + semester_shifts[sem - 1]
        for s_idx in range(n_students):
            student_id = f"STU-{s_idx + 1:03d}"
            noise = rng.normal(loc=0.0, scale=4.5)
            mark = float(np.clip(sem_base + student_baselines[s_idx] + noise, 0.0, 100.0))
            records.append(
                {
                    "student_id": student_id,
                    "semester": sem,
                    "marks": round(mark, 1),
                }
            )

    return pd.DataFrame(records)


def main() -> None:
    """Write both synthetic CSV files into the data/ directory."""
    data_dir = Path(__file__).resolve().parent

    sales_df = generate_sales_data(seed=42)
    sales_path = data_dir / "sample_sales.csv"
    sales_df.to_csv(sales_path, index=False)

    marks_df = generate_marks_data(seed=42)
    marks_path = data_dir / "sample_marks.csv"
    marks_df.to_csv(marks_path, index=False)

    print(f"Generated {len(sales_df)} daily sales rows -> {sales_path}")
    print(f"Generated {len(marks_df)} student mark rows -> {marks_path}")


if __name__ == "__main__":
    main()
