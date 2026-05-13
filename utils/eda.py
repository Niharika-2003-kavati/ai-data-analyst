import pandas as pd

def get_eda_summary(df):
    summary = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe().to_dict(),
        "sample": df.head(3).to_dict()
    }
    return summary

def get_data_quality_score(df):
    total_cells = df.shape[0] * df.shape[1]
    missing = df.isnull().sum().sum()
    score = round((1 - missing / total_cells) * 100, 2)
    return score

def get_missing_summary(df):
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) == 0:
        return None
    percent = round((missing / len(df)) * 100, 2)
    result = pd.DataFrame({
        "Missing Count": missing,
        "Missing %": percent
    })
    return result

def get_column_types(df):
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    categorical_cols = df.select_dtypes(include='object').columns.tolist()
    datetime_cols = df.select_dtypes(include='datetime').columns.tolist()
    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols
    }