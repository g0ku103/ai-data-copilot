import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd

from backend.services.file_parser import parse_file
from backend.services.eda_engine import *


# --------------------------------
# PAGE CONFIG
# --------------------------------
st.set_page_config(
    page_title="AI Data Copilot",
    layout="wide"
)

st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


st.title("🚀 AI Data Intelligence Copilot")


# --------------------------------
# SESSION STORAGE
# --------------------------------
if "df" not in st.session_state:
    st.session_state.df = None


# --------------------------------
# TABS (cleaner than sidebar)
# --------------------------------
tab_upload, tab_dashboard, tab_charts, tab_ai = st.tabs(
    ["📤 Upload Data", "📊 Dashboard", "🧪 Charts Lab", "🤖 AI Copilot"]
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
            st.session_state.df = result
            st.success("Dataset Loaded Successfully! Go to Dashboard tab ➡️")

        else:
            st.text(result[:1500])


# ========================================
# TAB 2 — DASHBOARD
# ========================================
with tab_dashboard:

    df = st.session_state.df

    if df is None:
        st.info("Upload data first in Upload tab")
        st.stop()

    stats = get_basic_stats(df)

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", stats["rows"])
    col2.metric("Columns", stats["columns"])
    col3.metric("Missing Values", stats["missing"])

    st.divider()

    st.subheader("Data Preview")
    st.dataframe(df.head(), use_container_width=True)

    st.divider()

    numeric_cols = get_numeric_cols(df)

    if numeric_cols:
        st.subheader("Correlation Heatmap")
        st.plotly_chart(
            correlation_heatmap(df),
            use_container_width=True
        )


# ========================================
# TAB 3 — CHARTS LAB
# ========================================
with tab_charts:

    df = st.session_state.df

    if df is None:
        st.info("Upload data first in Upload tab")
        st.stop()

    numeric = get_numeric_cols(df)
    cat = get_cat_cols(df)
    dates = get_date_cols(df)

    chart_type = st.selectbox(
        "Select Chart Type",
        ["Histogram", "Bar Chart", "Trend Line", "Outlier Detection"]
    )

    st.divider()

    if chart_type == "Histogram":
        if numeric:
            col = st.selectbox("Numeric Column", numeric)
            st.plotly_chart(histogram(df, col), use_container_width=True)

    elif chart_type == "Bar Chart":
        if cat:
            col = st.selectbox("Category Column", cat)
            st.plotly_chart(bar_chart(df, col), use_container_width=True)

    elif chart_type == "Trend Line":
        if dates and numeric:
            x = st.selectbox("Date Column", dates)
            y = st.selectbox("Numeric Column", numeric)

            if x == y:
                st.error("❌ X and Y columns cannot be the same.")
            else:
                st.plotly_chart(
                    line_chart(df, x, y),
                    width="stretch"
                )


    elif chart_type == "Outlier Detection":
        if numeric:
            col = st.selectbox("Numeric Column", numeric)
            fig, count = detect_outliers(df, col)
            st.write(f"Outliers detected: {count}")
            st.plotly_chart(fig, use_container_width=True)



# ========================================
# TAB 4 — AI COPILOT
# ========================================
with tab_ai:

    df = st.session_state.df

    if df is None:
        st.info("Upload data first in Upload tab")
        st.stop()

    from backend.services.llm_engine import ask_llm

    st.subheader("Ask questions about your dataset")

    question = st.text_input(
        "Example: Summarize the dataset or give key insights"
    )

    if st.button("Ask AI") and question:

        with st.spinner("Thinking..."):
            answer = ask_llm(question, df)

        st.markdown("### 🤖 AI Response")
        st.write(answer)