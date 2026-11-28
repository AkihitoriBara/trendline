# TrendLine: Sales & Marks Trend Predictor

A **Linear Algebra + SQLite + DSA** Streamlit web application that fits polynomial trends (degrees 1–5) from scratch using **Normal Equations** and **Modified Gram-Schmidt**, verifies residual orthogonality, exposes overfitting on a holdout split, and compares a `collections.deque` sliding-window moving average against a SQL window function.

---

## The Math Behind It

Given $m$ aggregated observations $(t_i, b_i)$, we first scale $t$ to $s \in [-1, 1]$ so powers up to $s^5$ remain numerically well-conditioned, and build the design matrix $A$ with rows $[1, s_i, s_i^2, \dots, s_i^d]$.

1. **Overdetermined System ($Ax \approx b$):** When $m > n$, no curve passes through every noisy point, so we seek the orthogonal projection $p = A\hat{x}$ onto $\text{Col}(A)$ minimizing $\|b - Ax\|_2^2$.
2. **Normal Equations:** Requiring $r = b - A\hat{x}$ to be orthogonal to every column of $A$ ($A^T r = 0$) gives:
   $$A^T A \hat{x} = A^T b$$
   Solved with from-scratch **Gaussian elimination with partial pivoting** + back substitution.
3. **Modified Gram-Schmidt:** Factors $A = Q R$ ($Q$ has orthonormal columns, $R$ is upper triangular) and solves:
   $$R \hat{x} = Q^T b$$
   via back substitution, avoiding squaring the condition number ($\kappa(A^T A) = \kappa(R)^2$).
4. **Orthogonal Projection:** $p = Q(Q^T b) = A\hat{x}$, with residual $r = b - p$ satisfying $A^T r \approx 0$ and $Q^T r \approx 0$.

---

## How Each Requirement Is Met

| Requirement | Implementation |
| --- | --- |
| Dot product, norm, Gram-Schmidt, Gaussian elimination, back substitution, projection | `core/linalg.py` |
| Time scaling $[-1, 1]$, Normal Eq. + Gram-Schmidt fit, `np.linalg.lstsq` reference check, degree 1–5 comparison | `core/regression.py` |
| SQLite schema (`datasets`, `observations`, `models`, `predictions`), `GROUP BY`, `AVG() OVER (...)` window MA | `db/schema.sql`, `db/database.py` |
| $O(n)$ sliding-window moving average with `collections.deque` | `dsa/moving_average.py` |
| Synthetic daily sales (3 yrs) & student marks (60 students × 8 semesters) | `data/generate_data.py`, `data/sample_sales.csv`, `data/sample_marks.csv` |
| Interactive 5-tab UI (Data, Fit & Predict, Residuals, Compare Degrees, Walkthrough) | `app.py` |
| Automated verification tests | `tests/test_core.py` |

---

## How to Run Locally

```powershell
cd "d:\All Coding Stuff\trend-predictor\trendline"
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
streamlit run app.py
```

On Streamlit Community Cloud, point the app to `app.py` in the repository root; SQLite initializes `trendline.db` automatically at startup.
