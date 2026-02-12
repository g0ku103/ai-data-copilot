import pandas as pd
import numpy as np

# =====================================
# Main Suggestion Engine
# =====================================


def generate_suggestions(df):
    suggestions = []
    rows = len(df)

    #--------------------------------
    # Missing Value 
    #--------------------------------

    missing_pct = (df.isna().sum() / rows) * 100
    for col, pct in missing_pct.items():
        if pct > 50:
            suggestions.append(f"Column '{col}' has {pct:.2f}% missing values. Consider dropping it.")
        elif 10 < pct <= 50:
            suggestions.append(f"Column '{col}' has {pct:.2f}% missing values. Consider imputation.")
    

    #--------------------------------
    # Duplicates
    #--------------------------------

    dup = df.duplicated().sum()

    if dup > 0:
        suggestions.append(f"The dataset contains {dup} duplicate rows. Consider removing duplicates.")

    #--------------------------------
    #Correlations
    #--------------------------------

    numeric_df = df.select_dtypes(include = "number")

    if len(numeric_df.columns) > 1:
        corr = numeric_df.corr().abs()

        for i in corr.columns:
            for j in corr.columns:
                if i != j and corr.loc[i, j] > 0.8:
                    suggestions.append(
                        f"📈 Strong correlation between {i} and {j} ({corr.loc[i, j]:.2f})"
                    )

    #--------------------------------
    # Outliers
    #--------------------------------

    outlier_cols = []

    for col in numeric_df.columns:
        q1 = numeric_df[col].quantile(0.25)
        q3 = numeric_df[col].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = ((numeric_df[col] < lower) | (numeric_df[col] > upper)).sum()

        if count > rows * 0.05:
            outlier_cols.append(col)

    if outlier_cols:
        suggestions.append(
            f"📊 Outliers detected in: {', '.join(outlier_cols)}"
        )

    # -----------------------
    if not suggestions:
        suggestions.append("✅ Dataset looks clean. No major issues detected.")

    return suggestions
