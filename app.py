"""
TrendLine: Sales & Marks Trend Predictor
--------------------------------------
Streamlit web application demonstrating least-squares polynomial regression
implemented from scratch with Modified Gram-Schmidt, Gaussian elimination,
orthogonal projection, SQLite aggregation/windowing, and a deque sliding-window
moving average.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.regression import (
    compare_degrees,
    fit_polynomial_model,
    predict_polynomial,
)
from db.database import (
    get_aggregated_series,
    get_recent_models,
    init_db,
    insert_dataset,
    save_model,
    save_predictions,
)
from dsa.moving_average import sliding_window_moving_average

DATA_DIR = Path(__file__).resolve().parent / "data"


def format_polynomial_latex(coefficients: np.ndarray) -> str:
    """Format fitted polynomial coefficients in scaled variable s in [-1, 1]."""
    terms = [f"{coefficients[0]:.3f}"]
    for power in range(1, len(coefficients)):
        coef = coefficients[power]
        sign = "+" if coef >= 0 else "-"
        abs_coef = abs(coef)
        if power == 1:
            terms.append(f"{sign} {abs_coef:.3f} s")
        else:
            terms.append(f"{sign} {abs_coef:.3f} s^{power}")
    return r"\hat{b} = " + " ".join(terms)


def normalize_uploaded_dataframe(
    raw_df: pd.DataFrame,
    kind: str,
    period_col: str,
    value_col: str,
    student_col: str | None = None,
) -> tuple[pd.DataFrame, int]:
    """
    Validate and normalize an uploaded CSV into the schema expected by SQLite.
    Returns (normalized_df, dropped_row_count).
    """
    work = pd.DataFrame()
    work["value"] = pd.to_numeric(raw_df[value_col], errors="coerce")

    if kind == "sales":
        # Parse dates to ISO YYYY-MM-DD so SQLite strftime('%Y-%m', period_date) works
        parsed_dates = pd.to_datetime(raw_df[period_col], errors="coerce")
        work["period_date"] = parsed_dates.dt.strftime("%Y-%m-%d")
        before = len(work)
        work = work.dropna(subset=["period_date", "value"]).reset_index(drop=True)
        dropped = before - len(work)
        return work[["period_date", "value"]], dropped

    # Marks mode: integer semester + numeric mark + optional student_id
    work["semester"] = pd.to_numeric(raw_df[period_col], errors="coerce")
    if student_col and student_col != "(None)":
        work["student_id"] = raw_df[student_col].astype(str)
    before = len(work)
    work = work.dropna(subset=["semester", "value"]).reset_index(drop=True)
    work["semester"] = work["semester"].astype(int)
    dropped = before - len(work)
    cols = ["semester", "value"] + (["student_id"] if "student_id" in work.columns else [])
    return work[cols], dropped


def load_active_dataset() -> tuple[int, str, str, pd.DataFrame] | None:
    """
    Sidebar dataset selector & SQLite ingestion.
    Caches dataset_id in st.session_state so slider changes do not duplicate rows.
    Returns (dataset_id, dataset_name, kind, raw_display_df) or None if waiting for upload.
    """
    st.sidebar.subheader("1. Dataset")
    source_choice = st.sidebar.radio(
        "Choose data source",
        [
            "Sample Sales (Daily -> Monthly)",
            "Sample Marks (Students -> Semester Avg)",
            "Upload CSV",
        ],
    )
    st.sidebar.caption(
        "Note: Bundled sample datasets are synthetic (generated with fixed seed=42)."
    )

    if source_choice == "Sample Sales (Daily -> Monthly)":
        raw_df = pd.read_csv(DATA_DIR / "sample_sales.csv")
        norm_df = raw_df.rename(columns={"date": "period_date", "sales": "value"})
        signature = "sample_sales"
        dataset_name = "sample_sales.csv (Synthetic)"
        kind = "sales"
    elif source_choice == "Sample Marks (Students -> Semester Avg)":
        raw_df = pd.read_csv(DATA_DIR / "sample_marks.csv")
        norm_df = raw_df.rename(columns={"marks": "value"})
        signature = "sample_marks"
        dataset_name = "sample_marks.csv (Synthetic)"
        kind = "marks"
    else:
        kind = st.sidebar.radio("Dataset type", ["sales", "marks"])
        uploaded = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
        if uploaded is None:
            st.info("Upload a CSV file in the sidebar (or choose a synthetic sample dataset).")
            return None

        raw_df = pd.read_csv(uploaded)
        if len(raw_df.columns) < 2:
            st.error("Uploaded CSV must contain at least 2 columns.")
            return None

        cols = raw_df.columns.tolist()
        numeric_cols = raw_df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            numeric_cols = cols

        if kind == "sales":
            period_col = st.sidebar.selectbox("Date column", cols, index=0)
            default_val = numeric_cols[-1]
            val_idx = cols.index(default_val)
            value_col = st.sidebar.selectbox("Sales / Value column", cols, index=val_idx)
            student_col = None
        else:
            period_col = st.sidebar.selectbox("Semester column", cols, index=0)
            default_val = numeric_cols[-1]
            val_idx = cols.index(default_val)
            value_col = st.sidebar.selectbox("Marks / Value column", cols, index=val_idx)
            student_options = ["(None)"] + cols
            student_col = st.sidebar.selectbox("Student ID column (optional)", student_options)

        norm_df, dropped = normalize_uploaded_dataframe(
            raw_df, kind=kind, period_col=period_col, value_col=value_col, student_col=student_col
        )
        if dropped > 0:
            st.sidebar.warning(f"Dropped {dropped} invalid/non-numeric rows.")
        if len(norm_df) < 2:
            st.error("Not enough valid rows after parsing. Check your column mapping.")
            return None

        signature = f"upload:{uploaded.name}:{uploaded.size}:{kind}:{period_col}:{value_col}:{student_col}"
        dataset_name = uploaded.name

    # Only insert into SQLite when the selected/mapped dataset actually changes
    if st.session_state.get("dataset_signature") != signature:
        dataset_id = insert_dataset(dataset_name, kind, norm_df)
        st.session_state["dataset_signature"] = signature
        st.session_state["dataset_id"] = dataset_id
        st.session_state["last_saved_model_sig"] = None

    return st.session_state["dataset_id"], dataset_name, kind, raw_df


def render_data_tab(
    dataset_id: int, dataset_name: str, kind: str, raw_df: pd.DataFrame, agg_df: pd.DataFrame
) -> None:
    """Section 1: Raw rows and SQL-aggregated series."""
    st.subheader("Raw Observations & SQL Aggregation")
    c1, c2, c3 = st.columns(3)
    c1.metric("Dataset", dataset_name)
    c2.metric("Raw Rows", f"{len(raw_df)}")
    c3.metric("Aggregated Periods", f"{len(agg_df)}")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Raw CSV Rows (First 50)")
        st.dataframe(raw_df.head(50), width="stretch")

    with right:
        agg_title = (
            "SQL Monthly Aggregation (`GROUP BY month`)"
            if kind == "sales"
            else "SQL Semester Aggregation (`GROUP BY semester`)"
        )
        st.markdown(f"#### {agg_title}")
        st.dataframe(agg_df, width="stretch", hide_index=True)

    with st.expander("View SQL Aggregation & Window Function Query"):
        if kind == "sales":
            st.code(
                """SELECT
    ROW_NUMBER() OVER (ORDER BY strftime('%Y-%m', period_date)) AS period,
    strftime('%Y-%m', period_date) AS period_label,
    AVG(value) AS value,
    SUM(value) AS total_value,
    COUNT(*) AS obs_count
FROM observations
WHERE dataset_id = ?
GROUP BY strftime('%Y-%m', period_date);

-- Plus moving average window function:
AVG(value) OVER (ORDER BY period ROWS BETWEEN k-1 PRECEDING AND CURRENT ROW)""",
                language="sql",
            )
        else:
            st.code(
                """SELECT
    semester AS period,
    'Semester ' || semester AS period_label,
    AVG(value) AS value,
    COUNT(*) AS obs_count
FROM observations
WHERE dataset_id = ?
GROUP BY semester;

-- Plus moving average window function:
AVG(value) OVER (ORDER BY period ROWS BETWEEN k-1 PRECEDING AND CURRENT ROW)""",
                language="sql",
            )


def render_fit_predict_tab(
    dataset_id: int,
    kind: str,
    agg_df: pd.DataFrame,
    fit: dict,
    degree: int,
    future_periods: int,
    window_size: int,
) -> None:
    """Section 2: Fitted curve, deque vs SQL moving average, future forecast, DB persistence."""
    periods = agg_df["period"].to_numpy(dtype=np.float64)
    values = agg_df["value"].to_numpy(dtype=np.float64)
    sql_ma = agg_df["sql_moving_avg"].to_numpy(dtype=np.float64)

    # DSA sliding-window moving average using collections.deque
    deque_ma = np.array(
        sliding_window_moving_average(values.tolist(), window_size=window_size),
        dtype=np.float64,
    )
    ma_max_diff = float(np.max(np.abs(deque_ma - sql_ma)))

    # Predict future periods using the exact same [t_min, t_max] scaling
    t_min = fit["t_min"]
    t_max = fit["t_max"]
    future_t = np.arange(t_max + 1, t_max + future_periods + 1, dtype=np.float64)
    future_preds = predict_polynomial(
        future_t, fit["coefficients_gs"], degree=degree, t_min=t_min, t_max=t_max
    )

    # Save fitted model and future predictions into SQLite (once per unique config)
    model_sig = (dataset_id, degree, future_periods, round(fit["rmse"], 8))
    if st.session_state.get("last_saved_model_sig") != model_sig:
        model_id = save_model(
            dataset_id=dataset_id,
            degree=degree,
            method="gram_schmidt",
            coefficients=fit["coefficients_gs"],
            train_rmse=fit["rmse"],
            test_rmse=None,
        )
        save_predictions(model_id, future_t, future_preds)
        st.session_state["last_saved_model_sig"] = model_sig

    # Metrics row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fit RMSE", f"{fit['rmse']:.3f}")
    m2.metric("R² Score", f"{fit['r_squared']:.4f}")
    m3.metric(f"Moving Avg Window (k={window_size})", f"{deque_ma[-1]:.2f}")
    m4.metric("Max |Deque MA - SQL MA|", f"{ma_max_diff:.2e}")

    if fit["exact_interpolation"]:
        st.warning(
            f"Degree {degree} has {fit['n']} unknowns for {fit['m']} data points: "
            "the curve interpolates every point exactly (zero degrees of freedom)."
        )

    st.info(
        "Time Scaling Note: Raw periods t are linearly scaled to s in [-1, 1] "
        f"(t_min={t_min:.0f}, t_max={t_max:.0f}) before computing powers s^1..s^{degree}. "
        "Without scaling, t^5 grows huge and degree 5 becomes numerically unstable."
    )

    st.markdown("**Fitted Polynomial Equation (in scaled time $s \\in [-1, 1]$):**")
    st.latex(format_polynomial_latex(fit["coefficients_gs"]))

    # Smooth curve across observed range
    t_smooth = np.linspace(float(np.min(periods)), float(np.max(periods)), 200)
    y_smooth = predict_polynomial(
        t_smooth, fit["coefficients_gs"], degree=degree, t_min=t_min, t_max=t_max
    )
    y_at_tmax = float(
        predict_polynomial([t_max], fit["coefficients_gs"], degree=degree, t_min=t_min, t_max=t_max)[0]
    )

    # Main Plot
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=periods,
            y=values,
            mode="markers+lines",
            name="Aggregated Data",
            line=dict(color="#94A3B8", width=1),
            marker=dict(size=8, color="#2563EB"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t_smooth,
            y=y_smooth,
            mode="lines",
            name=f"Fitted Degree-{degree} Curve",
            line=dict(color="#0F766E", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=periods,
            y=deque_ma,
            mode="lines",
            name=f"Moving Avg (deque, k={window_size})",
            line=dict(color="#9333EA", width=2.5, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([[t_max], future_t]),
            y=np.concatenate([[y_at_tmax], future_preds]),
            mode="lines",
            line=dict(color="#EA580C", width=2.5, dash="dash"),
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_t,
            y=future_preds,
            mode="markers",
            name="Future Predictions",
            marker=dict(size=10, color="#EA580C", symbol="diamond"),
        )
    )

    x_title = "Month Index" if kind == "sales" else "Semester"
    y_title = "Average Sales" if kind == "sales" else "Average Mark"
    fig.update_layout(
        title=f"Trend Fit, Sliding-Window Moving Average & {future_periods}-Period Forecast",
        xaxis_title=x_title,
        yaxis_title=y_title,
        hovermode="x unified",
        template="plotly_white",
        height=460,
    )
    st.plotly_chart(fig, width="stretch")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Future Period Predictions")
        pred_df = pd.DataFrame(
            {
                x_title: future_t.astype(int),
                "Predicted Value": np.round(future_preds, 3),
            }
        )
        st.dataframe(pred_df, width="stretch", hide_index=True)

    with col_right:
        st.markdown("#### Coefficients Vector ($\\hat{x}$)")
        param_names = ["1 (Intercept)"] + [f"s^{p}" if p > 1 else "s" for p in range(1, degree + 1)]
        coef_df = pd.DataFrame(
            {
                "Term": param_names,
                "Gram-Schmidt": fit["coefficients_gs"],
                "Normal Equations": fit["coefficients_normal"],
            }
        )
        st.dataframe(coef_df, width="stretch", hide_index=True)

    with st.expander("Recent Models Saved to SQLite (`models` & `predictions` tables)"):
        st.dataframe(get_recent_models(dataset_id, limit=8), width="stretch", hide_index=True)


def render_residuals_tab(agg_df: pd.DataFrame, fit: dict, degree: int) -> None:
    """Section 3: Residual plot and geometric orthogonality proof."""
    st.subheader("Residuals & Geometric Orthogonality Proof")
    periods = agg_df["period"].to_numpy(dtype=np.float64)
    residuals = fit["residuals"]

    # Residual Plot
    fig_res = go.Figure()
    fig_res.add_hline(y=0.0, line_dash="dash", line_color="#64748B")
    fig_res.add_trace(
        go.Bar(
            x=periods,
            y=residuals,
            name="Residual (r = b - p)",
            marker_color=["#0F766E" if r >= 0 else "#DC2626" for r in residuals],
        )
    )
    fig_res.update_layout(
        title="Residual Plot ($r_i = b_i - \\hat{b}_i$)",
        xaxis_title="Period",
        yaxis_title="Residual",
        template="plotly_white",
        height=360,
    )
    st.plotly_chart(fig_res, width="stretch")

    st.markdown(
        """
        **Why orthogonality proves optimality:** The fitted vector $p = A\\hat{x} = Q(Q^T b)$
        is the orthogonal projection of $b$ onto $\\text{Col}(A)$. Therefore, the residual
        $r = b - p$ must be perpendicular to every column of $A$ and every Gram-Schmidt
        basis vector $q_j$.
        """
    )

    col_a, col_q = st.columns(2)
    param_names = ["1 (Intercept)"] + [f"s^{p}" if p > 1 else "s" for p in range(1, degree + 1)]
    q_names = [f"q_{j}" for j in range(degree + 1)]

    with col_a:
        st.markdown("#### 1. $A^T r \\approx 0$ (One Entry per Column of $A$)")
        st.dataframe(
            pd.DataFrame({"Column of A": param_names, "<a_j, r>": fit["At_r"]}),
            width="stretch",
            hide_index=True,
        )
        st.success(f"max |A^T r| = {fit['max_abs_At_r']:.2e}")

    with col_q:
        st.markdown("#### 2. $Q^T r \\approx 0$ (Dot Product with Each $q_j$)")
        st.dataframe(
            pd.DataFrame({"Basis Vector": q_names, "<q_j, r>": fit["Qt_r"]}),
            width="stretch",
            hide_index=True,
        )
        st.success(f"max |Q^T r| = {fit['max_abs_Qt_r']:.2e}")

    st.markdown("#### 3. Orthogonal Projection Verification: $p = Q(Q^T b) = A\\hat{x}$")
    st.caption(
        f"||A x_hat - Q(Q^T b)||_2 = {fit['projection_diff_norm']:.2e} "
        "(confirms both formulas produce the exact same projection vector)."
    )
    proj_df = pd.DataFrame(
        {
            "Period": periods.astype(int),
            "Actual (b)": fit["b"],
            "Projection p = Q(Q^T b)": fit["projection"],
            "Fitted A x_hat": fit["predictions"],
            "Residual (r = b - p)": residuals,
        }
    )
    st.dataframe(proj_df, width="stretch", hide_index=True)


def render_compare_degrees_tab(
    kind: str, agg_df: pd.DataFrame, future_periods: int
) -> None:
    """Section 4: Holdout train/test error comparison (degrees 1-5) to demonstrate overfitting."""
    st.subheader("Compare Degrees 1–5 (Overfitting Analysis)")
    periods = agg_df["period"].to_numpy(dtype=np.float64)
    values = agg_df["value"].to_numpy(dtype=np.float64)
    n_total = len(periods)

    if n_total < 4:
        st.warning("Need at least 4 aggregated periods to create a train/test split.")
        return

    default_test = min(6, max(2, n_total // 4))
    max_test = n_total - 2
    test_size = st.slider(
        "Hold back last N periods as test set",
        min_value=1,
        max_value=max_test,
        value=min(default_test, max_test),
        step=1,
    )

    comp = compare_degrees(
        periods, values, test_size=test_size, future_periods=future_periods, max_degree=5
    )
    results = comp["results"]
    n_train = len(comp["t_train"])

    # Warn clearly if exact interpolation or underdetermined occurs
    for r in results:
        if r["exact_interpolation"]:
            st.warning(
                f"Degree {r['degree']} has {r['n_params']} unknowns for {r['n_train']} "
                "training points: the curve passes through every training point exactly "
                "(Train RMSE ~ 0) and typically overfits badly on the test set!"
            )
        elif r["status"] == "underdetermined":
            st.warning(
                f"Degree {r['degree']} requires {r['n_params']} unknowns, which exceeds "
                f"the {r['n_train']} training points (underdetermined), so it is skipped."
            )

    # Summary Table
    table_rows = []
    valid_results = []
    for r in results:
        if r["status"] == "ok":
            valid_results.append(r)
            note = "Exact interpolation (n == m_train)" if r["exact_interpolation"] else "OK"
            table_rows.append(
                {
                    "Degree": r["degree"],
                    "Unknowns (d+1)": r["n_params"],
                    "Train RMSE": round(r["train_rmse"], 4),
                    "Test RMSE": round(r["test_rmse"], 4),
                    "cond(A^T A)": f"{r['cond_ATA']:.2e}",
                    "cond(R)": f"{r['cond_R']:.2e}",
                    "Max |Normal - GS|": f"{r['diff_normal_gs']:.2e}",
                    "Note": note,
                }
            )
        else:
            table_rows.append(
                {
                    "Degree": r["degree"],
                    "Unknowns (d+1)": r["n_params"],
                    "Train RMSE": None,
                    "Test RMSE": None,
                    "cond(A^T A)": None,
                    "cond(R)": None,
                    "Max |Normal - GS|": None,
                    "Note": f"Skipped (need >= {r['n_params']} train pts, have {n_train})",
                }
            )

    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    if valid_results:
        best_deg = min(valid_results, key=lambda x: x["test_rmse"])
        st.info(
            f"Lowest Test RMSE is at **Degree {best_deg['degree']}** "
            f"(Test RMSE = {best_deg['test_rmse']:.3f}). Higher degrees continue lowering "
            "Train RMSE while Test RMSE rises — demonstrating **overfitting**."
        )

    # Chart 1: Train RMSE vs Test RMSE
    c_left, c_right = st.columns(2)
    with c_left:
        degs = [r["degree"] for r in valid_results]
        train_errs = [r["train_rmse"] for r in valid_results]
        test_errs = [r["test_rmse"] for r in valid_results]

        fig_err = go.Figure()
        fig_err.add_trace(
            go.Scatter(
                x=degs,
                y=train_errs,
                mode="lines+markers",
                name="Train RMSE",
                line=dict(color="#2563EB", width=3),
                marker=dict(size=9),
            )
        )
        fig_err.add_trace(
            go.Scatter(
                x=degs,
                y=test_errs,
                mode="lines+markers",
                name="Test RMSE",
                line=dict(color="#DC2626", width=3),
                marker=dict(size=9, symbol="diamond"),
            )
        )
        fig_err.update_layout(
            title="Train Error vs Test Error by Degree",
            xaxis_title="Polynomial Degree",
            yaxis_title="RMSE",
            xaxis=dict(dtick=1),
            template="plotly_white",
            height=420,
        )
        st.plotly_chart(fig_err, width="stretch")

    # Chart 2: Overlay all fitted curves extended into the future
    with c_right:
        palette = ["#0F766E", "#2563EB", "#9333EA", "#D97706", "#DC2626"]
        fig_all = go.Figure()
        fig_all.add_trace(
            go.Scatter(
                x=comp["t_train"],
                y=comp["b_train"],
                mode="markers",
                name="Train Data",
                marker=dict(size=8, color="#1E293B"),
            )
        )
        fig_all.add_trace(
            go.Scatter(
                x=comp["t_test"],
                y=comp["b_test"],
                mode="markers",
                name="Test Holdout Data",
                marker=dict(size=9, color="#DC2626", symbol="x"),
            )
        )

        # Keep y-axis readable even when degree 4-5 diverges wildly in the future
        y_vals = values
        y_span = float(np.max(y_vals) - np.min(y_vals))
        y_pad = max(y_span * 1.2, 20.0)
        y_range = [float(np.min(y_vals) - y_pad), float(np.max(y_vals) + y_pad)]

        for idx, r in enumerate(valid_results):
            fig_all.add_trace(
                go.Scatter(
                    x=comp["t_dense"],
                    y=r["curve_y"],
                    mode="lines",
                    name=f"Degree {r['degree']}",
                    line=dict(color=palette[idx % len(palette)], width=2),
                )
            )

        fig_all.add_vline(
            x=float(np.max(comp["t_train"])) + 0.5,
            line_dash="dot",
            line_color="#64748B",
        )
        fig_all.add_vline(
            x=float(np.max(periods)) + 0.5,
            line_dash="dash",
            line_color="#EA580C",
        )
        fig_all.update_layout(
            title="All Degrees Extended Into Test & Future Periods",
            xaxis_title="Month Index" if kind == "sales" else "Semester",
            yaxis_title="Value",
            yaxis=dict(range=y_range),
            template="plotly_white",
            height=420,
        )
        st.plotly_chart(fig_all, width="stretch")


def render_walkthrough_tab(agg_df: pd.DataFrame, fit: dict, degree: int) -> None:
    """Section 5: Step-by-step Linear Algebra walkthrough with matrices & condition numbers."""
    st.subheader("Linear Algebra Walkthrough")
    st.markdown(
        """
        Because $A$ has more rows ($m$) than columns ($n$), the system $A x = b$ is
        **overdetermined** and has no exact solution. We find $\\hat{x}$ such that
        $p = A\\hat{x}$ is the closest vector to $b$ in the column space $\\text{Col}(A)$.
        """
    )

    st.latex(
        r"A x \approx b \quad\Longrightarrow\quad "
        r"\text{Normal Equations: } A^T A \hat{x} = A^T b \qquad\text{vs.}\qquad "
        r"\text{Gram-Schmidt: } A = Q R,\;\; R \hat{x} = Q^T b"
    )

    param_names = ["1"] + [f"s^{p}" if p > 1 else "s" for p in range(1, degree + 1)]
    q_names = [f"q_{j}" for j in range(degree + 1)]

    # Step 1: Design Matrix A
    st.markdown(f"#### 1. Scaled Design Matrix $A$ (first 8 of {fit['m']} rows)")
    st.caption(
        "Time t is scaled into [-1, 1] first so columns stay balanced up to degree 5."
    )
    st.dataframe(
        pd.DataFrame(fit["A"][: min(8, fit["m"])], columns=param_names),
        width="stretch",
    )

    # Step 2: Normal Equations Matrices
    st.markdown("#### 2. Normal Equations: $A^T A$ and $A^T b$")
    st.caption(
        "Solved via Gaussian elimination with partial pivoting (no np.linalg.solve or inv)."
    )
    c1, c2 = st.columns([2, 1])
    with c1:
        st.dataframe(
            pd.DataFrame(fit["ATA"], index=param_names, columns=param_names),
            width="stretch",
        )
    with c2:
        st.dataframe(
            pd.DataFrame({"A^T b": fit["ATb"]}, index=param_names),
            width="stretch",
        )

    # Step 3: Modified Gram-Schmidt Matrices
    st.markdown("#### 3. Modified Gram-Schmidt: $Q$, $R$, and $Q^T b$")
    st.caption(
        "Q has orthonormal columns spanning Col(A) (Q^T Q = I). R is upper triangular, "
        "solved via back substitution."
    )
    g1, g2, g3 = st.columns([1.4, 1.4, 0.8])
    with g1:
        st.markdown("**$Q$ (first 8 rows)**")
        st.dataframe(
            pd.DataFrame(fit["Q"][: min(8, fit["m"])], columns=q_names),
            width="stretch",
        )
    with g2:
        st.markdown("**Upper-Triangular $R$**")
        st.dataframe(
            pd.DataFrame(fit["R"], index=q_names, columns=param_names),
            width="stretch",
        )
    with g3:
        st.markdown("**$Q^T b$**")
        st.dataframe(
            pd.DataFrame({"Q^T b": fit["qt_b"]}, index=q_names),
            width="stretch",
        )

    # Step 4: Side-by-side coefficients + Reference Check
    st.markdown("#### 4. Coefficient Comparison & Independent Reference Check")
    st.caption(
        "`np.linalg.lstsq` is used strictly as an independent reference check to verify "
        "both from-scratch solvers."
    )
    cmp_df = pd.DataFrame(
        {
            "Term": param_names,
            "Normal Equations (Gaussian Elim.)": fit["coefficients_normal"],
            "Modified Gram-Schmidt (Back Sub.)": fit["coefficients_gs"],
            "Reference Check (np.linalg.lstsq)": fit["coefficients_reference_lstsq"],
        }
    )
    st.dataframe(cmp_df, width="stretch", hide_index=True)

    st.success(
        f"Max |Normal - Gram-Schmidt| = {fit['diff_normal_gs']:.2e}  |  "
        f"Max |Gram-Schmidt - Reference lstsq| = {fit['diff_gs_ref']:.2e}"
    )

    # Step 5: Condition Numbers across degrees 1..5
    st.markdown("#### 5. Numerical Stability: Condition Number $\\kappa(A^T A)$ vs $\\kappa(R)$")
    st.caption(
        "Forming A^T A squares the condition number: kappa(A^T A) = kappa(R)^2. "
        "Gram-Schmidt works directly with R, keeping errors much smaller at higher degrees."
    )
    periods = agg_df["period"].to_numpy(dtype=np.float64)
    values = agg_df["value"].to_numpy(dtype=np.float64)
    cond_rows = []
    for deg in range(1, 6):
        if len(periods) >= deg + 1:
            deg_fit = fit_polynomial_model(periods, values, degree=deg)
            cond_rows.append(
                {
                    "Degree": deg,
                    "cond(R) [Gram-Schmidt]": f"{deg_fit['cond_R']:.3e}",
                    "cond(A^T A) [Normal Eq.]": f"{deg_fit['cond_ATA']:.3e}",
                    "Max |Normal - GS|": f"{deg_fit['diff_normal_gs']:.2e}",
                }
            )
    st.dataframe(pd.DataFrame(cond_rows), width="stretch", hide_index=True)


def main() -> None:
    """Configure Streamlit app, initialize SQLite, and render the 5 workflow tabs."""
    st.set_page_config(
        page_title="TrendLine: Sales & Marks Trend Predictor",
        page_icon="📈",
        layout="wide",
    )

    # Create SQLite database & tables automatically at startup
    init_db()

    st.title("TrendLine: Sales & Marks Trend Predictor")
    st.caption(
        "Least-Squares Polynomial Regression from Scratch (Normal Equations, Modified "
        "Gram-Schmidt, Orthogonal Projection, SQLite Aggregation, and Deque Sliding Window)"
    )

    st.sidebar.title("TrendLine Controls")
    loaded = load_active_dataset()
    if loaded is None:
        return

    dataset_id, dataset_name, kind, raw_df = loaded

    # Check number of aggregated periods first using default window=2
    probe_df = get_aggregated_series(dataset_id, kind=kind, window_size=2)
    n_periods = len(probe_df)
    if n_periods < 2:
        st.error("Need at least 2 aggregated periods to fit a trend line.")
        return

    st.sidebar.subheader("2. Model & Window Options")
    max_deg_allowed = min(5, n_periods - 1)
    degree = st.sidebar.slider(
        "Polynomial Degree",
        min_value=1,
        max_value=max_deg_allowed,
        value=min(2, max_deg_allowed),
        step=1,
    )
    future_periods = st.sidebar.slider(
        "Future Periods to Predict",
        min_value=1,
        max_value=12,
        value=6 if kind == "sales" else 3,
        step=1,
    )
    max_window = min(12, n_periods)
    window_size = st.sidebar.slider(
        "Moving Average Window (k)",
        min_value=2 if max_window >= 2 else 1,
        max_value=max_window,
        value=min(3, max_window),
        step=1,
    )

    # Fetch aggregated series + SQL window-function moving average for chosen k
    agg_df = get_aggregated_series(dataset_id, kind=kind, window_size=window_size)
    periods = agg_df["period"].to_numpy(dtype=np.float64)
    values = agg_df["value"].to_numpy(dtype=np.float64)

    try:
        fit = fit_polynomial_model(periods, values, degree=degree)
    except ValueError as err:
        st.error(f"Could not fit degree-{degree} polynomial: {err}")
        return

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Data",
            "2. Fit & Predict",
            "3. Residuals",
            "4. Compare Degrees",
            "5. Linear Algebra Walkthrough",
        ]
    )

    with tab1:
        render_data_tab(dataset_id, dataset_name, kind, raw_df, agg_df)
    with tab2:
        render_fit_predict_tab(
            dataset_id, kind, agg_df, fit, degree, future_periods, window_size
        )
    with tab3:
        render_residuals_tab(agg_df, fit, degree)
    with tab4:
        render_compare_degrees_tab(kind, agg_df, future_periods)
    with tab5:
        render_walkthrough_tab(agg_df, fit, degree)


if __name__ == "__main__":
    main()
