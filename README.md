# TrendLine: Sales & Marks Trend Predictor

A beginner-readable **Linear Algebra** web application built with **Streamlit** and **NumPy**.  
It predicts sales trends (polynomial regression) and student final marks (multiple linear regression) using **ordinary least-squares regression implemented by hand**—no `scikit-learn` or `statsmodels` is used to fit the models.

---

## What the Project Does

1. **Sales Trend Predictor (Polynomial Regression)**
   - Fits a degree 1 (linear), 2 (quadratic), or 3 (cubic) curve to monthly sales data.
   - Lets you forecast future months with a slider and visualizes actual points, the fitted curve, and future forecasts.
   - Includes a 36-month sample dataset (`data/sales_data.csv`) with trend, seasonality, and noise, plus CSV upload support.

2. **Student Marks Predictor (Multiple Linear Regression)**
   - Predicts `final_mark` from `midterm_mark`, `attendance_pct`, `weekly_study_hours`, and `assignment_avg`.
   - Displays the fitted equation, a Predicted vs Actual scatter plot, and a feature-coefficient comparison chart.
   - Includes an interactive form to predict a new student's final mark and supports custom CSV uploads.

3. **Show the Linear Algebra (Inspectable Math)**
   - Every prediction page has an expandable **"Show the Linear Algebra"** panel displaying:
     - The design matrix $A$ (first rows)
     - The normal matrix $A^T A$ and vector $A^T b$
     - Solved coefficients $\hat{x}$ via **Normal Equations** (`np.linalg.solve`)
     - Comparison with **QR Decomposition** ($R\hat{x} = Q^T b$) and **`np.linalg.lstsq`**
     - Numerical verification of residual orthogonality ($A^T r \approx 0$)

---

## The Math Behind It

Given $m$ observations and $n$ parameters ($m > n$), the system $Ax = b$ is **overdetermined** and generally has no exact solution.

1. **Design Matrix $A$**:
   - Polynomial fit of degree $d$: rows are $[1,\; t_i,\; t_i^2,\; \dots,\; t_i^d]$.
   - Multiple linear regression: rows are $[1,\; x_{i,1},\; x_{i,2},\; \dots,\; x_{i,p}]$.
2. **Projection onto $\text{Col}(A)$**:
   - The best approximation $\hat{b} = A\hat{x}$ is the orthogonal projection of $b$ onto the column space of $A$.
   - The residual vector $r = b - A\hat{x}$ is orthogonal to every column of $A$: $A^T r = 0$.
3. **Normal Equations**:
   $$A^T A \hat{x} = A^T b$$
   Solved directly with `np.linalg.solve(A.T @ A, A.T @ b)` (avoiding `np.linalg.inv`).
4. **QR Decomposition**:
   Factor $A = Q R$ with orthonormal columns in $Q$ ($Q^T Q = I$) and upper-triangular $R$, reducing the normal equations to:
   $$R \hat{x} = Q^T b$$
5. **Metrics**:
   $$R^2 = 1 - \frac{\|b - \hat{b}\|_2^2}{\|b - \bar{b}\|_2^2}, \qquad \text{RMSE} = \sqrt{\frac{1}{m}\sum_{i=1}^{m}(b_i - \hat{b}_i)^2}$$

---

## Project Structure

```text
trendline/
├── app.py                  # Streamlit UI (Sales Trend, Marks Predictor, About)
├── regression.py           # Hand-written NumPy least-squares math
├── data/
│   ├── generate_data.py    # Script used to generate the sample CSVs (seed=42)
│   ├── sales_data.csv      # 36 months of sample sales data
│   └── student_marks.csv   # 100 sample student records
├── requirements.txt        # Python dependencies
├── README.md
└── .gitignore
```

---

## How to Run Locally

1. Open a terminal inside the `trendline/` folder.
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```

---

## How to Deploy on Streamlit Community Cloud

1. Push the `trendline/` project folder to a GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
3. Click **New app**, select your repository and branch, and set **Main file path** to `app.py` (or `trendline/app.py` if `trendline` is a subfolder inside your repo).
4. Click **Deploy!** — Streamlit Community Cloud will install packages from `requirements.txt` automatically.

