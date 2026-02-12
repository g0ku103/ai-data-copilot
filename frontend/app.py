import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd

from backend.services.file_parser import parse_file
from backend.services.eda_engine import *
from backend.services.cleaning_engine import *
from backend.services.smart_engine import generate_suggestions
from backend.services.insight_engine import generate_insights



# --------------------------------
# PAGE CONFIG
# --------------------------------
st.set_page_config(page_title="AI Data Copilot", layout="wide")

st.title("🚀 AI Data Intelligence Copilot")

# --------------------------------
# SESSION STORAGE (CORRECT)
# --------------------------------
if "original_df" not in st.session_state:
    st.session_state.original_df = None

if "working_df" not in st.session_state:
    st.session_state.working_df = None


# --------------------------------
# TABS
# --------------------------------
tab_upload, tab_dashboard, tab_charts, tab_ai, tab_clean = st.tabs(
    ["📤 Upload Data", "📊 Dashboard", "🧪 Charts Lab", "🤖 AI Copilot", "🧹 Cleaning"]
)

# ========================================
# TAB 1 — UPLOAD
# ========================================
with tab_upload:

    file = st.file_uploader("Upload CSV / Excel / PDF")

    if file:

        os.makedirs("data", exist_ok=True)
        path = f"data/{file.name}"

        with open(path, "wb") as f:
            f.write(file.read())

        result = parse_file(path)

        if isinstance(result, pd.DataFrame):

            # ======================================
            # 🔥 RESET ALL APP STATE (IMPORTANT)
            # ======================================
            st.session_state.original_df = result.copy(deep=True)
            st.session_state.working_df = result.copy(deep=True)

            st.session_state.dashboard_data = None
            st.session_state.suggestions = []
            st.session_state.insights = []

            st.success("New dataset loaded. State refreshed ✅")


# ========================================
# TAB 2 — DASHBOARD
# ========================================
with tab_dashboard:

    from backend.services.dashboard_engine import build_dashboard

    df = st.session_state.working_df

    if df is None:
        st.info("Upload data first")
        st.stop()

    st.subheader("📊 Executive Dashboard")

    if "dashboard_data" not in st.session_state:
        st.session_state.dashboard_data = None

    if st.button("Generate Executive Dashboard"):

        st.session_state.dashboard_data = build_dashboard(df)

    if st.session_state.dashboard_data:

        data = st.session_state.dashboard_data

        # -----------------------
        # KPI Section
        # -----------------------
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", data["rows"])
        c2.metric("Columns", data["columns"])
        c3.metric("Missing", data["missing"])
        c4.metric("Duplicates", data["duplicates"])

        st.divider()

        # -----------------------
        # Charts
        # -----------------------
        st.subheader("📈 Key Visuals")

        charts = data["charts"]

        for i in range(0, len(charts), 2):
            cols = st.columns(2)
            for j, fig in enumerate(charts[i:i+2]):
                cols[j].plotly_chart(fig, width="stretch")

        st.divider()

        # -----------------------
        # Insights
        # -----------------------
        st.subheader("🧠 Key Insights")

        for insight in data["insights"]:
            st.success(insight)


# ========================================
# TAB 3 — CHARTS LAB
# ========================================
with tab_charts:

    df = st.session_state.working_df

    if df is None:
        st.info("Upload data first.")
        st.stop()

    numeric = get_numeric_cols(df)
    cat = get_cat_cols(df)
    dates = get_date_cols(df)

    chart_type = st.selectbox(
        "Select Chart Type",
        ["Histogram", "Bar Chart", "Trend Line", "Outlier Detection"]
    )

    if chart_type == "Histogram" and numeric:
        col = st.selectbox("Numeric Column", numeric)
        st.plotly_chart(histogram(df, col), width="stretch")

    elif chart_type == "Bar Chart" and cat:
        col = st.selectbox("Category Column", cat)
        st.plotly_chart(bar_chart(df, col), width="stretch")

    elif chart_type == "Trend Line" and dates and numeric:
        x = st.selectbox("Date Column", dates)
        y = st.selectbox("Numeric Column", numeric)

        if x == y:
            st.error("X and Y cannot be the same.")
        else:
            st.plotly_chart(line_chart(df, x, y), width="stretch")

    elif chart_type == "Outlier Detection" and numeric:
        col = st.selectbox("Numeric Column", numeric)
        fig, count = detect_outliers(df, col)
        st.write(f"Outliers detected: {count}")
        st.plotly_chart(fig, width="stretch")


# ========================================
# TAB 4 — AI COPILOT
# ========================================
with tab_ai:

    df = st.session_state.working_df

    if df is None:
        st.info("Upload data first.")
        st.stop()

    from backend.services.llm_engine import ask_llm

    question = st.text_input("Ask a question about your dataset")

    if st.button("Ask AI") and question:
        answer = ask_llm(question, df)
        st.markdown("### 🤖 AI Response")
        st.write(answer)


# ========================================
# TAB 5 — CLEANING
# ========================================
with tab_clean:

    if st.session_state.working_df is None:
        st.warning("Upload data first.")
        st.stop()

    df = st.session_state.working_df

    st.subheader("🧹 Data Cleaning")

    st.subheader("🧠 Smart Suggestions")

    if "suggestions" not in st.session_state:
        st.session_state.suggestions = []

    if st.button("Generate Suggestions"):

        st.session_state.suggestions = generate_suggestions(
            st.session_state.working_df
        )

    # show only if exists
    for s in st.session_state.suggestions:
        st.info(s)

    st.divider()

    st.subheader("📊 Auto Insights")

    if st.button("Generate Insights"):

        insights = generate_insights(st.session_state.working_df)

        for i in insights:
            st.success(i)

    st.divider()

    # =====================================
    # ACTIONS FIRST
    # =====================================

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    col1, col2, col3 = st.columns(3)

    # -------- IMPUTE --------
    with col1:

        st.markdown("### Impute Missing")

        col_name = st.selectbox("Column", df.columns, key="imp_col")

        if col_name in numeric_cols:
            strategy = st.selectbox(
                "Strategy",
                ["mean", "median", "mode", "zero", "custom"],
                key="imp_strategy"
            )

            custom_val = None
            if strategy == "custom":
                custom_val = st.number_input("Custom value", value=0.0)

            if st.button("Apply Impute"):
                st.session_state.working_df = impute_numeric(
                    st.session_state.working_df,
                    col_name,
                    strategy,
                    custom_val
                )
                st.success("Imputed")

        else:
            if st.button("Fill Mode"):
                st.session_state.working_df = impute_categorical(
                    st.session_state.working_df,
                    col_name
                )
                st.success("Categorical filled with mode")

    # -------- DROP NULL --------
    with col2:

        st.markdown("### Drop Null Rows")

        drop_col = st.selectbox("Column", df.columns, key="drop_null")

        if st.button("Drop Nulls"):
            st.session_state.working_df = drop_null_rows(
                st.session_state.working_df,
                drop_col
            )
            st.success("Rows removed")

    # -------- DROP DUP --------
    with col3:

        st.markdown("### Remove Duplicates")

        if st.button("Drop Duplicates"):
            new_df, removed = drop_duplicates(st.session_state.working_df)
            st.session_state.working_df = new_df
            st.success(f"Removed {removed} duplicates")

    st.divider()

    # =====================================
    # ALWAYS REFRESH TABLE (AFTER ACTIONS)
    # =====================================
    st.subheader("Missing Values Summary")

    missing = st.session_state.working_df.isna().sum()

    table = pd.DataFrame({
        "Column": missing.index,
        "Missing Count": missing.values,
        "Missing %": (missing.values / len(st.session_state.working_df) * 100).round(2)
    })

    st.dataframe(table, width="stretch")

    st.divider()

    # =====================================
    # PREVIEW
    # =====================================
    st.subheader("Preview")

    st.dataframe(st.session_state.working_df.head(50), width="stretch")

    st.divider()

    # =====================================
    # DOWNLOAD
    # =====================================
    csv = st.session_state.working_df.to_csv(index=False).encode()

    st.download_button(
        "Download Cleaned CSV",
        csv,
        "cleaned_data.csv"
    )
