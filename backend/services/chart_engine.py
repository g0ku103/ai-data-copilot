import pandas as pd
import plotly.express as px


# =========================================
# COLUMN DETECTION
# =========================================
def get_numeric(df):
    return df.select_dtypes(include="number").columns.tolist()


def get_categorical(df):
    return df.select_dtypes(include="object").columns.tolist()


def get_dates(df):
    dates = []
    for col in df.columns:
        try:
            pd.to_datetime(df[col])
            dates.append(col)
        except:
            pass
    return dates


# =========================================
# SMART CHART BUILDERS
# =========================================
def histogram(df, col):
    return px.histogram(df, x=col, title=f"{col} Distribution")


def bar(df, col):
    counts = df[col].value_counts().reset_index()
    counts.columns = [col, "count"]
    return px.bar(counts, x=col, y="count", title=f"{col} Count")


def line(df, x, y):
    df2 = df.sort_values(x)
    return px.line(df2, x=x, y=y, title=f"{y} Trend over {x}")


def boxplot(df, col):
    return px.box(df, y=col, title=f"{col} Outlier Check")


# =========================================
# AUTO CHART GENERATOR
# =========================================
def auto_generate_charts(df, max_charts=6):

    figs = []

    numeric = get_numeric(df)
    categorical = get_categorical(df)
    dates = get_dates(df)

    # numeric histograms
    for col in numeric[:2]:
        figs.append(histogram(df, col))

    # categorical bars
    for col in categorical[:2]:
        figs.append(bar(df, col))

    # trend if possible
    if dates and numeric:
        figs.append(line(df, dates[0], numeric[0]))

    # boxplot for outlier check
    if numeric:
        figs.append(boxplot(df, numeric[0]))

    return figs[:max_charts]
