import pandas as pd
from backend.services.chart_engine import (
    histogram,
    bar,
    line,
)
from backend.services.eda_engine import correlation_heatmap
from backend.services.insight_engine import generate_insights


def build_dashboard(df: pd.DataFrame):

    output = {}

    # KPIs
    output["rows"] = df.shape[0]
    output["columns"] = df.shape[1]
    output["missing"] = int(df.isna().sum().sum())
    output["duplicates"] = int(df.duplicated().sum())

    # Charts
    numeric = df.select_dtypes(include="number").columns.tolist()
    categorical = df.select_dtypes(include="object").columns.tolist()

    charts = []

    # numeric distributions
    for col in numeric[:2]:
        charts.append(histogram(df, col))

    # categorical bars
    for col in categorical[:2]:
        charts.append(bar(df, col))

    # trend
    date_cols = []
    for col in df.columns:
        try:
            pd.to_datetime(df[col])
            date_cols.append(col)
        except:
            pass

    if date_cols and numeric:
        charts.append(line(df, date_cols[0], numeric[0]))

    # correlation
    if len(numeric) > 1:
        charts.append(correlation_heatmap(df))

    output["charts"] = charts

    # Insights
    output["insights"] = generate_insights(df)

    return output
