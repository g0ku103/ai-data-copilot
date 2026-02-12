import pandas as pd
import plotly.express as px
import numpy as np


# -----------------------
# BASIC STATS
# -----------------------
def get_basic_stats(df):
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing": int(df.isna().sum().sum())
    }


# -----------------------
# COLUMN DETECTION
# -----------------------
def get_numeric_cols(df):
    return df.select_dtypes(include=np.number).columns.tolist()


def get_cat_cols(df):
    return df.select_dtypes(include="object").columns.tolist()


def get_date_cols(df):
    date_cols = []

    for col in df.columns:

        # ONLY allow object or datetime types
        if not (
            pd.api.types.is_object_dtype(df[col]) or
            pd.api.types.is_datetime64_any_dtype(df[col])
        ):
            continue

        converted = pd.to_datetime(df[col], errors="coerce")

        # require 80% valid dates
        if converted.notna().mean() > 0.8:
            date_cols.append(col)

    return date_cols




# -----------------------
# CHARTS
# -----------------------
def histogram(df, col):
    fig = px.histogram(
        df,
        x=col,
        nbins=30,
        title=f"{col} Distribution",
        template="plotly_dark"
    )
    return fig


def bar_chart(df, col):
    counts = df[col].value_counts().reset_index()
    counts.columns = [col, "count"]

    fig = px.bar(
        counts,
        x=col,
        y="count",
        title=f"{col} Count",
        template="plotly_dark"
    )
    return fig


def line_chart(df, x_col, y_col):
    df = df.copy()

    df[x_col] = pd.to_datetime(df[x_col], errors="coerce")
    df = df.dropna(subset=[x_col])

    grouped = df.groupby(x_col)[y_col].mean().reset_index()

    fig = px.line(
        grouped,
        x=x_col,
        y=y_col,
        title=f"{y_col} Trend Over Time",
        template="plotly_dark"
    )
    return fig


def correlation_heatmap(df):
    corr = df.corr(numeric_only=True)

    fig = px.imshow(
        corr,
        text_auto=True,
        title="Correlation Heatmap",
        template="plotly_dark"
    )
    return fig


# -----------------------
# OUTLIERS (BOXPLOT BETTER)
# -----------------------
def detect_outliers(df, col):
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = df[(df[col] < lower) | (df[col] > upper)]

    fig = px.box(
        df,
        y=col,
        points="all",
        title=f"{col} Outlier Detection",
        template="plotly_dark"
    )

    return fig, len(outliers)
