import pandas as pd


# =====================================
# SAFE COPY HELPER
# =====================================
def safe_copy(df):
    return df.copy(deep=True)


# =====================================
# IMPUTE NUMERIC
# =====================================
def impute_numeric(df, col, strategy, custom_value=None):
    df2 = df.copy(deep=True)

    if strategy == "mean":
        val = df2[col].mean()
    elif strategy == "median":
        val = df2[col].median()
    elif strategy == "mode":
        val = df2[col].mode()[0]
    elif strategy == "zero":
        val = 0
    elif strategy == "custom":
        val = custom_value
    else:
        return df2

    df2[col] = df2[col].fillna(val)
    return df2


def impute_categorical(df, col):
    df2 = df.copy(deep=True)
    mode = df2[col].mode()[0]
    df2[col] = df2[col].fillna(mode)
    return df2



# =====================================
# DROP NULL ROWS
# =====================================
def drop_null_rows(df, col):

    df2 = safe_copy(df)

    df2 = df2.dropna(subset=[col])

    return df2


# =====================================
# DROP DUPLICATES
# =====================================
def drop_duplicates(df):

    df2 = safe_copy(df)

    before = len(df2)

    df2 = df2.drop_duplicates()

    removed = before - len(df2)

    return df2, removed
