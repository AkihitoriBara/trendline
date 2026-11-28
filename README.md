# TrendLine: Sales & Marks Trend Predictor

**Live demo:** [trendline-vivek.streamlit.app](https://trendline-vivek.streamlit.app)

A Linear Algebra project that fits a best-fit line or polynomial curve (degree 1 to 5) to **monthly sales** or **semester marks**, predicts the next few periods, and shows when a curve starts to overfit.

All the linear algebra is written **from scratch**: Gram-Schmidt, Gaussian elimination, back substitution, orthogonal projection, normal equations and least squares. The data is stored in **SQLite**, and moving averages are computed both with **SQL** and with a **sliding window using a deque**.

---

## Team

| Name | Enrollment No. |
| --- | --- |
| Nayi Vivekkumar Arvind Bhai | 2501442059 |
| Ohm Chauhan | 2501442060 |
| Padaliya Isha Sureshbhai | 2501442061 |
| Panchal Tamanna Rajeshbhai | 2501442063 |

---

## The Idea in Plain Words

Real data is noisy, so no single line or curve passes through every point. Each data point gives one equation, which leaves **more equations than unknowns** and no exact solution.

Least squares finds the curve that is **closest to all the points together**. Geometrically, this is the **projection** of the data vector onto the column space of the design matrix. The leftover error (the residual) is **perpendicular** to that space.

---

## Features

The app has five tabs:

1. **Data:** Upload a CSV or pick a sample dataset. SQL `GROUP BY` turns raw rows into monthly averages (sales) or semester averages (marks).
2. **Fit & Predict:** Choose a degree from 1 to 5. The app plots the data, the fitted curve, the moving average and predictions for future periods.
3. **Residuals:** Plots the residual for every point and shows that it is orthogonal to the column space (Aᵀr ≈ 0 and Qᵀr ≈ 0).
4. **Compare Degrees:** Holds back the last few periods as a test set, fits degrees 1 to 5, and compares training error with test error to show overfitting.
5. **Linear Algebra Walkthrough:** Shows A, AᵀA, Aᵀb, Q, R, Qᵀb and the coefficients from both methods side by side, with condition numbers.

---

## The Math

### 1. Inconsistent linear system
With $m$ data points and a polynomial of degree $d$ ($n = d + 1$ unknowns), the time values are first scaled to $s \in [-1, 1]$ to keep large powers stable. Each row of the design matrix $A$ is:

$$[\,1,\ s_i,\ s_i^2,\ \dots,\ s_i^d\,]$$

When $m > n$, the system $Ax = b$ has no exact solution.

### 2. Orthogonal projection
The best approximation $p = A\hat{x}$ is the orthogonal projection of $b$ onto $\text{Col}(A)$. The residual $r = b - A\hat{x}$ is orthogonal to every column of $A$:

$$A^T r = 0$$

### 3. Normal equations
Substituting $r = b - A\hat{x}$ into $A^T r = 0$ gives:

$$A^TA\,\hat{x} = A^Tb$$

This is solved with Gaussian elimination with partial pivoting, written from scratch.

### 4. Gram-Schmidt (stable alternative)
Modified Gram-Schmidt builds an orthonormal basis $Q$ of the column space, so that $A = QR$ with $R$ upper triangular. The problem becomes:

$$R\,\hat{x} = Q^Tb$$

This is solved by back substitution. It is more stable because $\kappa(A^TA) = \kappa(R)^2$: the normal equations square the condition number, and Gram-Schmidt avoids that.

### 5. Measuring error
$$\text{RMSE} = \sqrt{\frac{1}{m}\sum_{i=1}^{m}(b_i - \hat{b}_i)^2}$$

---

## Results: Overfitting

Training error always falls as the degree rises. Test error (on held-back periods) shows when the curve stops following the trend and starts following the noise.

**Sales** (36 months: 30 to train, 6 to test)

| Degree | Train RMSE | Test RMSE |
| ---: | ---: | ---: |
| 1 | 20.07 | **13.45** |
| 2 | 17.93 | 44.86 |
| 3 | 17.64 | 68.87 |
| 4 | 17.41 | 112.68 |
| 5 | 16.64 | 284.85 |

**Marks** (8 semesters: 6 to train, 2 to test)

| Degree | Train RMSE | Test RMSE |
| ---: | ---: | ---: |
| 1 | 1.63 | **2.08** |
| 2 | 1.07 | 5.11 |
| 3 | 1.03 | 9.39 |
| 4 | 0.26 | 45.85 |
| 5 | 0.00 | 115.70 |

At degree 5 on the marks data, there are 6 unknowns and 6 training points, so the curve passes through every point exactly (zero training error) but predicts badly. That is overfitting.

---

## Requirements Checklist

| Requirement | Where |
| --- | --- |
| Gram-Schmidt, orthogonal projection, normal equations, least squares (from scratch) | `core/linalg.py`, `core/regression.py` |
| Degrees 1 to 5 with error comparison | `core/regression.py` (`compare_degrees`), Compare Degrees tab |
| Residual orthogonal to the column space | Residuals tab (Aᵀr ≈ 0, Qᵀr ≈ 0) |
| Overfitting at high degree | Compare Degrees tab (train vs test error) |
| Database: datasets, observations, models, predictions | `db/schema.sql`, `db/database.py` (SQLite) |
| SQL aggregation (monthly / semester averages) and SQL moving average | `db/database.py` (`GROUP BY`, `AVG() OVER (...)`) |
| Sliding window and deque for moving averages | `dsa/moving_average.py` |

`np.linalg.lstsq` is used only as an independent reference check, never to fit the models.

---

## Data

The sample datasets are **synthetic**, generated by `data/generate_data.py` with a fixed random seed (42):

- `sample_sales.csv`: 3 years of daily sales (`date`, `sales`), aggregated to 36 monthly averages
- `sample_marks.csv`: 60 students over 8 semesters (`student_id`, `semester`, `marks`), aggregated to semester averages

You can also upload your own CSV and choose its columns in the sidebar: a date and value column for sales, or a semester, value and optional student ID column for marks.

---

## Project Structure

```
trendline/
├── app.py                  # Streamlit app (5 tabs)
├── core/
│   ├── linalg.py           # Dot product, norm, Gram-Schmidt, Gaussian elimination, back substitution, projection
│   └── regression.py       # Scaling, design matrix, both solvers, residuals, error, degree comparison
├── db/
│   ├── schema.sql          # SQLite tables
│   └── database.py         # Storage, SQL aggregation, SQL moving average
├── dsa/
│   └── moving_average.py   # Sliding-window moving average with a deque
├── data/
│   ├── generate_data.py
│   ├── sample_sales.csv
│   └── sample_marks.csv
├── tests/
│   └── test_core.py        # pytest checks for the math and the moving average
├── requirements.txt
└── README.md
```

---

## Run Locally

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows (PowerShell)
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
pytest -v
streamlit run app.py
```

The SQLite database (`trendline.db`) is created automatically when the app starts.

---

## Built With
Python · NumPy · pandas · SQLite · Streamlit · Plotly