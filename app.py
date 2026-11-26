"""
TrendLine: Sales & Marks Trend Predictor
--------------------------------------
A Streamlit web app that demonstrates least-squares linear regression
implemented from scratch with NumPy (no scikit-learn or statsmodels).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from regression import (
    build_linear_design_matrix,
    build_polynomial_design_matrix,
    fit_least_squares,
    predict,
)

# Path to the bundled sample CSV files
DATA_DIR = Path(__file__).resolve().parent / "data"


def format_polynomial_latex(coefficients: np.ndarray, var_name: str = "t") -> str:
    """Build a readable LaTeX equation string for a fitted polynomial."""
    terms = [f"{coefficients[0]:.3f}"]
    for power in range(1, len(coefficients)):
        coef = coefficients[power]
        sign = "+" if coef >= 0 else "-"
        abs_coef = abs(coef)
        if power == 1:
            terms.append(f"{sign} {abs_coef:.3f}{var_name}")
        else:
            terms.append(f"{sign} {abs_coef:.4f}{var_name}^{power}")
    return r"\hat{y} = " + " ".join(terms)


def format_linear_latex(
    coefficients: np.ndarray, feature_names: list[str], target_name: str = "y"
) -> str:
    """Build a readable LaTeX equation string for multiple linear regression."""
    safe_target = target_name.replace("_", r"\_")
    terms = [f"{coefficients[0]:.3f}"]
    for coef, name in zip(coefficients[1:], feature_names):
        sign = "+" if coef >= 0 else "-"
        safe_name = name.replace("_", r"\_")
        terms.append(f"{sign} {abs(coef):.3f} \\cdot \\text{{{safe_name}}}")
    return rf"\widehat{{\text{{{safe_target}}}}} = " + " ".join(terms)


def render_linear_algebra_section(result: dict, param_names: list[str]) -> None:
    """
    Display the expandable 'Show the Linear Algebra' breakdown on any model page.
    Shows A (first rows), A^T A, A^T b, solved x_hat, QR comparison, and A^T r ~ 0.
    """
    with st.expander("Show the Linear Algebra"):
        A = result["A"]
        ATA = result["ATA"]
        ATb = result["ATb"]
        x_normal = result["coefficients"]
        x_qr = result["coefficients_qr"]
        x_lstsq = result["coefficients_lstsq"]
        At_r = result["At_r"]

        st.markdown(
            f"**Overdetermined System:** We have **{result['m']}** equations (rows) "
            f"and **{result['n']}** unknowns (columns), so $Ax = b$ generally has no "
            "exact solution. Least squares finds $\\hat{x}$ so that $A\\hat{x}$ is the "
            "orthogonal projection of $b$ onto $\\text{Col}(A)$."
        )

        # 1. Design matrix A (first rows)
        st.markdown(f"#### 1. Design Matrix $A$ (showing first 8 of {result['m']} rows)")
        st.caption(
            "Each row is one observation. Column '1' is the intercept column; "
            "the remaining columns are the features (or powers of t)."
        )
        preview_rows = min(8, A.shape[0])
        A_df = pd.DataFrame(A[:preview_rows], columns=param_names)
        st.dataframe(A_df, width="stretch")

        # 2. Normal matrix A^T A and right-hand side A^T b
        col_left, col_right = st.columns([2, 1])
        with col_left:
            st.markdown("#### 2. Normal Matrix $A^T A$")
            st.caption(
                f"Multiplying $A^T A$ turns the {result['m']} x {result['n']} system "
                f"into a square {result['n']} x {result['n']} symmetric matrix."
            )
            ATA_df = pd.DataFrame(ATA, index=param_names, columns=param_names)
            st.dataframe(ATA_df, width="stretch")

        with col_right:
            st.markdown("#### 3. Vector $A^T b$")
            st.caption("Right-hand side of the normal equations $A^T A \\hat{x} = A^T b$.")
            ATb_df = pd.DataFrame({"A^T b": ATb}, index=param_names)
            st.dataframe(ATb_df, width="stretch")

        # 4. Solved coefficients & QR / lstsq verification
        st.markdown("#### 4. Solved Coefficients $\\hat{x}$ & Method Verification")
        st.caption(
            "Solved via Normal Equations (np.linalg.solve), QR Decomposition "
            "(A = QR, then R x_hat = Q^T b), and verified against np.linalg.lstsq."
        )
        comparison_df = pd.DataFrame(
            {
                "Parameter": param_names,
                "Normal Equations (x_hat)": x_normal,
                "QR Decomposition": x_qr,
                "np.linalg.lstsq": x_lstsq,
            }
        )
        st.dataframe(comparison_df, width="stretch", hide_index=True)

        max_diff = max(result["diff_normal_qr"], result["diff_normal_lstsq"])
        if result["all_methods_match"]:
            st.success(
                f"All three methods agree! Max coefficient difference = {max_diff:.2e}"
            )
        else:
            st.warning(
                f"Small numerical difference between solvers (max diff = {max_diff:.2e}). "
                "This can happen if feature scales vary widely or t values are very large."
            )

        # 5. Orthogonality check A^T r ~ 0
        st.markdown("#### 5. Geometric Orthogonality Check ($A^T r \\approx 0$)")
        st.caption(
            "Because b_hat = A x_hat is the orthogonal projection of b onto Col(A), "
            "the residual vector r = b - A x_hat must be perpendicular to every column of A."
        )
        ortho_df = pd.DataFrame({"A^T r": At_r}, index=param_names)
        st.dataframe(ortho_df, width="stretch")
        st.info(
            f"||A^T r||_2 = {result['orthogonality_norm']:.2e}  |  "
            f"max |A^T r| = {result['orthogonality_max_abs']:.2e}  "
            "(values near 0 confirm orthogonality up to floating-point precision)."
        )


def render_sales_page() -> None:
    """Render Part 1: Sales Trend Predictor (polynomial least-squares regression)."""
    st.title("Sales Trend Predictor")
    st.write(
        "Fit a polynomial curve ($d = 1, 2, 3$) to monthly sales data using the "
        "normal equations $A^T A \\hat{x} = A^T b$, then forecast future months."
    )

    # --- Sidebar controls for Sales Trend ---
    st.sidebar.subheader("Data Source")
    data_source = st.sidebar.radio(
        "Choose dataset",
        ["Sample Dataset", "Upload CSV"],
        key="sales_data_source",
    )

    df = None
    if data_source == "Sample Dataset":
        sample_path = DATA_DIR / "sales_data.csv"
        df = pd.read_csv(sample_path)
        t_col = "month"
        y_col = "sales"
    else:
        uploaded_file = st.sidebar.file_uploader(
            "Upload a CSV file", type=["csv"], key="sales_uploader"
        )
        if uploaded_file is None:
            st.info("Upload a CSV file in the sidebar (or switch to Sample Dataset).")
            return

        df = pd.read_csv(uploaded_file)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) < 2:
            st.error("The uploaded CSV needs at least two numeric columns (time and sales).")
            return

        t_col = st.sidebar.selectbox("Time / Month column (t)", numeric_cols, index=0)
        default_y_idx = 1 if len(numeric_cols) > 1 else 0
        y_col = st.sidebar.selectbox("Target / Sales column (b)", numeric_cols, index=default_y_idx)
        if t_col == y_col:
            st.warning("Please select different columns for time (t) and target (b).")
            return

    st.sidebar.subheader("Model Options")
    degree_label = st.sidebar.selectbox(
        "Polynomial Degree",
        ["1 (Linear)", "2 (Quadratic)", "3 (Cubic)"],
        index=1,
    )
    degree = int(degree_label[0])

    forecast_months = st.sidebar.slider(
        "Months to forecast",
        min_value=1,
        max_value=24,
        value=6,
        step=1,
    )

    # Clean missing rows and sort by time column
    clean_df = df[[t_col, y_col]].dropna().sort_values(by=t_col).reset_index(drop=True)
    if len(clean_df) < degree + 1:
        st.error(
            f"Need at least {degree + 1} valid rows to fit a degree-{degree} polynomial."
        )
        return

    t_values = clean_df[t_col].to_numpy(dtype=np.float64)
    b_values = clean_df[y_col].to_numpy(dtype=np.float64)

    # Build design matrix A = [1, t, t^2, ..., t^degree] and solve least squares
    A = build_polynomial_design_matrix(t_values, degree=degree)
    try:
        result = fit_least_squares(A, b_values)
    except ValueError as err:
        st.error(f"Could not fit model: {err}")
        return
    except np.linalg.LinAlgError as err:
        st.error(f"Linear algebra solver error: {err}")
        return

    coefficients = result["coefficients"]

    # --- Top Metrics ---
    m1, m2, m3 = st.columns(3)
    m1.metric("R² Score", f"{result['r_squared']:.4f}")
    m2.metric("RMSE", f"{result['rmse']:.2f}")
    m3.metric("Data Points", f"{result['m']}")

    # Display fitted equation
    st.markdown("**Fitted Polynomial Equation:**")
    st.latex(format_polynomial_latex(coefficients, var_name="t"))

    # --- Prepare smooth fitted curve + future forecast ---
    t_min = float(np.min(t_values))
    t_max = float(np.max(t_values))

    # Dense grid across observed data for a smooth curve
    t_smooth = np.linspace(t_min, t_max, 200)
    A_smooth = build_polynomial_design_matrix(t_smooth, degree=degree)
    y_smooth = predict(A_smooth, coefficients)

    # Future months: t_max + 1, ..., t_max + forecast_months
    future_t = np.arange(t_max + 1, t_max + forecast_months + 1, dtype=np.float64)
    A_future = build_polynomial_design_matrix(future_t, degree=degree)
    y_future = predict(A_future, coefficients)

    # --- Plotly Chart ---
    fig = go.Figure()

    # Actual observed points
    fig.add_trace(
        go.Scatter(
            x=t_values,
            y=b_values,
            mode="markers",
            name="Actual Sales",
            marker=dict(size=8, color="#2563EB"),
        )
    )

    # Fitted curve on observed range
    fig.add_trace(
        go.Scatter(
            x=t_smooth,
            y=y_smooth,
            mode="lines",
            name=f"Fitted Curve (Degree {degree})",
            line=dict(color="#0F766E", width=3),
        )
    )

    # Forecasted future points in a distinct style (dashed line + diamond markers)
    # Connect smoothly from the last fitted point at t_max
    y_at_tmax = float(predict(build_polynomial_design_matrix([t_max], degree), coefficients)[0])
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([[t_max], future_t]),
            y=np.concatenate([[y_at_tmax], y_future]),
            mode="lines",
            name="Forecast Trend",
            line=dict(color="#EA580C", width=2.5, dash="dash"),
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_t,
            y=y_future,
            mode="markers",
            name="Forecasted Sales",
            marker=dict(size=10, color="#EA580C", symbol="diamond"),
        )
    )

    fig.update_layout(
        title="Sales Trend & Forecast",
        xaxis_title=t_col,
        yaxis_title=y_col,
        hovermode="x unified",
        template="plotly_white",
        height=440,
    )
    st.plotly_chart(fig, width="stretch")

    # --- Forecast Table ---
    st.subheader("Forecasted Values")
    forecast_df = pd.DataFrame(
        {
            t_col: future_t.astype(int) if np.all(future_t == np.floor(future_t)) else future_t,
            f"Predicted {y_col}": np.round(y_future, 2),
        }
    )
    st.dataframe(forecast_df, width="stretch", hide_index=True)

    # --- Expandable Linear Algebra Section ---
    param_names = ["1 (Intercept)"] + [f"{t_col}^{p}" if p > 1 else t_col for p in range(1, degree + 1)]
    render_linear_algebra_section(result, param_names)


def render_marks_page() -> None:
    """Render Part 2: Student Marks Predictor (multiple linear regression)."""
    st.title("Student Marks Predictor")
    st.write(
        "Predict final exam marks from multiple student features using multiple "
        "linear regression solved via the normal equations $A^T A \\hat{x} = A^T b$."
    )

    # --- Sidebar controls for Marks Predictor ---
    st.sidebar.subheader("Data Source")
    data_source = st.sidebar.radio(
        "Choose dataset",
        ["Sample Dataset", "Upload CSV"],
        key="marks_data_source",
    )

    if data_source == "Sample Dataset":
        sample_path = DATA_DIR / "student_marks.csv"
        df = pd.read_csv(sample_path)
        all_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        target_col = "final_mark"
        default_features = [
            "midterm_mark",
            "attendance_pct",
            "weekly_study_hours",
            "assignment_avg",
        ]
        available_features = [c for c in all_numeric if c != target_col]
        feature_cols = st.sidebar.multiselect(
            "Feature columns (X)",
            available_features,
            default=default_features,
        )
    else:
        uploaded_file = st.sidebar.file_uploader(
            "Upload a CSV file", type=["csv"], key="marks_uploader"
        )
        if uploaded_file is None:
            st.info("Upload a CSV file in the sidebar (or switch to Sample Dataset).")
            return

        df = pd.read_csv(uploaded_file)
        all_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(all_numeric) < 2:
            st.error("The uploaded CSV needs at least two numeric columns (features and target).")
            return

        target_col = st.sidebar.selectbox(
            "Target column (b)", all_numeric, index=len(all_numeric) - 1
        )
        available_features = [c for c in all_numeric if c != target_col]
        feature_cols = st.sidebar.multiselect(
            "Feature columns (X)",
            available_features,
            default=available_features,
        )

    if len(feature_cols) == 0:
        st.warning("Select at least one feature column in the sidebar.")
        return

    # Clean missing rows
    clean_df = df[feature_cols + [target_col]].dropna().reset_index(drop=True)
    if len(clean_df) < len(feature_cols) + 1:
        st.error(
            f"Need at least {len(feature_cols) + 1} valid rows to fit {len(feature_cols)} features."
        )
        return

    X_values = clean_df[feature_cols].to_numpy(dtype=np.float64)
    b_values = clean_df[target_col].to_numpy(dtype=np.float64)

    # Build design matrix A = [1 | X] and solve least squares
    A = build_linear_design_matrix(X_values)
    try:
        result = fit_least_squares(A, b_values)
    except ValueError as err:
        st.error(f"Could not fit model: {err}")
        return
    except np.linalg.LinAlgError as err:
        st.error(f"Linear algebra solver error: {err}")
        return

    coefficients = result["coefficients"]

    # --- Top Metrics ---
    m1, m2, m3 = st.columns(3)
    m1.metric("R² Score", f"{result['r_squared']:.4f}")
    m2.metric("RMSE", f"{result['rmse']:.2f}")
    m3.metric("Students (Rows)", f"{result['m']}")

    # Display fitted equation
    st.markdown("**Fitted Linear Equation:**")
    st.latex(format_linear_latex(coefficients, feature_cols, target_name=target_col))

    # --- Interactive Prediction Form ---
    st.subheader("Predict a New Student's Final Mark")
    with st.form("student_prediction_form"):
        cols = st.columns(min(len(feature_cols), 4))
        user_inputs = []
        for idx, feat in enumerate(feature_cols):
            col_ui = cols[idx % len(cols)]
            col_mean = float(clean_df[feat].mean())
            col_min = float(clean_df[feat].min())
            col_max = float(clean_df[feat].max())
            # Give comfortable room around observed min/max for experimentation
            val = col_ui.number_input(
                label=feat,
                min_value=min(0.0, col_min - abs(col_min) * 0.5),
                max_value=max(100.0, col_max * 1.5),
                value=round(col_mean, 1),
                step=1.0,
            )
            user_inputs.append(val)

        submitted = st.form_submit_button("Predict Final Mark")

    if submitted:
        X_new = np.array([user_inputs], dtype=np.float64)
        A_new = build_linear_design_matrix(X_new)
        raw_pred = float(predict(A_new, coefficients)[0])
        st.success(f"Predicted {target_col}: **{raw_pred:.2f}**")
        if data_source == "Sample Dataset" and (raw_pred < 0.0 or raw_pred > 100.0):
            clamped = float(np.clip(raw_pred, 0.0, 100.0))
            st.caption(
                f"Note: Linear models are unbounded; clamped to a 0–100 exam scale this is {clamped:.2f}."
            )

    # --- Charts: Predicted vs Actual & Largest Coefficients ---
    chart_left, chart_right = st.columns(2)

    with chart_left:
        actual = b_values
        predicted = result["predictions"]
        min_val = float(min(np.min(actual), np.min(predicted)))
        max_val = float(max(np.max(actual), np.max(predicted)))

        fig_pva = go.Figure()
        fig_pva.add_trace(
            go.Scatter(
                x=actual,
                y=predicted,
                mode="markers",
                name="Students",
                marker=dict(size=7, color="#2563EB", opacity=0.8),
            )
        )
        fig_pva.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                name="Ideal (y = y_hat)",
                line=dict(color="#DC2626", width=2, dash="dash"),
            )
        )
        fig_pva.update_layout(
            title="Predicted vs Actual Marks",
            xaxis_title=f"Actual {target_col}",
            yaxis_title=f"Predicted {target_col}",
            template="plotly_white",
            height=400,
        )
        st.plotly_chart(fig_pva, width="stretch")

    with chart_right:
        # Sort features by absolute coefficient size (excluding intercept)
        feature_coefs = coefficients[1:]
        coef_df = pd.DataFrame(
            {
                "Feature": feature_cols,
                "Coefficient": feature_coefs,
                "Abs_Coefficient": np.abs(feature_coefs),
            }
        ).sort_values(by="Abs_Coefficient", ascending=True)

        colors = ["#0F766E" if c >= 0 else "#DC2626" for c in coef_df["Coefficient"]]
        fig_coef = go.Figure(
            go.Bar(
                x=coef_df["Coefficient"],
                y=coef_df["Feature"],
                orientation="h",
                marker_color=colors,
                text=[f"{c:.3f}" for c in coef_df["Coefficient"]],
                textposition="outside",
            )
        )
        fig_coef.update_layout(
            title="Feature Coefficients (Sorted by Magnitude)",
            xaxis_title="Coefficient Value (x_hat)",
            yaxis_title="Feature",
            template="plotly_white",
            height=400,
        )
        st.plotly_chart(fig_coef, width="stretch")

    st.caption(
        "Tip for interpretation: Raw coefficients represent the change in predicted mark per "
        "1-unit increase in that feature (e.g., +1 study hour vs +1 percentage point of attendance)."
    )

    # --- Expandable Linear Algebra Section ---
    param_names = ["1 (Intercept)"] + feature_cols
    render_linear_algebra_section(result, param_names)


def render_about_page() -> None:
    """Render the About page explaining least-squares regression in plain language."""
    st.title("About TrendLine & Least-Squares Linear Algebra")

    st.markdown(
        """
        **TrendLine** predicts sales trends and student final marks without using any
        high-level machine learning library. Every fit is computed directly with NumPy
        using **ordinary least squares (OLS)**.
        """
    )

    st.header("1. The Overdetermined System")
    st.markdown(
        """
        Suppose we collect $m$ observations and want to learn $n$ weights (an intercept
        plus one weight per feature or polynomial power). When $m > n$, we have more
        equations than unknowns, so the linear system:
        """
    )
    st.latex(r"A x = b")
    st.markdown(
        """
        almost never has an exact solution because real-world data contains noise.
        Here, $A$ is the $m \\times n$ **design matrix** (with a column of $1$s for the
        intercept), and $b$ is the $m$-dimensional vector of actual observed outcomes.
        """
    )

    st.header("2. Column Space & Orthogonal Projection")
    st.markdown(
        """
        For any coefficient vector $x$, the vector $Ax$ is a linear combination of the
        columns of $A$, meaning $Ax$ must live inside the **column space** $\\text{Col}(A)$.
        Since $b$ usually lies outside $\\text{Col}(A)$, least squares searches for the
        closest point $\\hat{b} = A\\hat{x}$ in $\\text{Col}(A)$ by minimizing the squared
        error length:
        """
    )
    st.latex(r"\min_{x} \|b - A x\|_2^2")
    st.markdown(
        """
        Geometrically, the closest vector in a subspace to $b$ is the **orthogonal projection**
        of $b$ onto $\\text{Col}(A)$. That means the residual (error) vector $r = b - A\\hat{x}$
        must be **perpendicular (orthogonal)** to every column of $A$:
        """
    )
    st.latex(r"A^T r = A^T (b - A\hat{x}) = 0")

    st.header("3. The Normal Equations")
    st.markdown("Expanding $A^T (b - A\\hat{x}) = 0$ produces the **normal equations**:")
    st.latex(r"A^T A \hat{x} = A^T b")
    st.markdown(
        """
        When the columns of $A$ are linearly independent, $A^T A$ is a symmetric,
        positive-definite $n \\times n$ matrix. We solve this system directly using
        `np.linalg.solve(A.T @ A, A.T @ b)` rather than inverting $A^T A$ with `np.linalg.inv`,
        because direct solving is faster and more accurate.
        """
    )

    st.header("4. QR Decomposition (Second Method)")
    st.markdown(
        """
        Forming $A^T A$ squares the condition number of $A$, which can amplify rounding
        errors when columns have very different scales. A cleaner way is **QR decomposition**:
        factor $A = Q R$, where $Q$ has orthonormal columns ($Q^T Q = I$) and $R$ is upper
        triangular. Substituting $A = Q R$ into the normal equations simplifies to:
        """
    )
    st.latex(r"R \hat{x} = Q^T b")
    st.markdown(
        """
        In the **"Show the Linear Algebra"** section on each page, TrendLine solves the
        problem with both the normal equations and QR decomposition, then verifies both
        against `np.linalg.lstsq` and checks numerically that $A^T r \\approx 0$.
        """
    )

    st.header("5. Error Metrics")
    st.latex(
        r"R^2 = 1 - \frac{\|b - \hat{b}\|_2^2}{\|b - \bar{b}\|_2^2}, \qquad "
        r"\text{RMSE} = \sqrt{\frac{1}{m} \sum_{i=1}^{m} (b_i - \hat{b}_i)^2}"
    )
    st.markdown(
        """
        - **$R^2$** tells us the fraction of variation in $b$ explained by the model (1.0 is a perfect fit).
        - **RMSE** measures the typical prediction error in the same units as $b$ (sales or marks).
        """
    )


def main() -> None:
    """Configure the Streamlit page and route between app views."""
    st.set_page_config(
        page_title="TrendLine: Sales & Marks Predictor",
        page_icon="📈",
        layout="wide",
    )

    st.sidebar.title("TrendLine")
    st.sidebar.caption("Least-Squares Regression with NumPy")

    page = st.sidebar.radio(
        "Navigate",
        ["Sales Trend", "Marks Predictor", "About"],
    )

    if page == "Sales Trend":
        render_sales_page()
    elif page == "Marks Predictor":
        render_marks_page()
    else:
        render_about_page()


if __name__ == "__main__":
    main()

