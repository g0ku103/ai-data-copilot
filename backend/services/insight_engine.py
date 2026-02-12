import pandas as pd
import numpy as np


def generate_insights(df: pd.DataFrame):

    insights = []

    rows, cols = df.shape

    insights.append(f"Dataset contains {rows} rows and {cols} columns.")

    # -----------------------
    # Missing overview
    # -----------------------
    total_missing = df.isna().sum().sum()
    if total_missing > 0:
        insights.append(f"There are {total_missing} missing values in total.")

    # -----------------------
    # Numeric distributions
    # -----------------------
    numeric_df = df.select_dtypes(include="number")

    for col in numeric_df.columns:

        mean = numeric_df[col].mean()
        std = numeric_df[col].std()

        if std > mean:
            insights.append(
                f"{col} shows high variance relative to its mean."
            )

    # -----------------------
    # Correlation
    # -----------------------
    if len(numeric_df.columns) > 1:

        corr = numeric_df.corr()

        for i in corr.columns:
            for j in corr.columns:
                if i != j and corr.loc[i, j] > 0.8:
                    insights.append(
                        f"Strong positive relationship between {i} and {j} ({corr.loc[i,j]:.2f})."
                    )

    # -----------------------
    # Categorical overview
    # -----------------------
    cat_df = df.select_dtypes(include="object")

    for col in cat_df.columns:

        unique = df[col].nunique()

        if unique < 5:
            insights.append(
                f"{col} has limited categories ({unique} unique values)."
            )

    if not insights:
        insights.append("No major analytical patterns detected.")

    return insights
