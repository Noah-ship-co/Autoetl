import re

import pandas as pd


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [re.sub(r"\s+", "_", str(name).strip()) for name in out.columns]
    if not out.columns.is_unique:
        raise ValueError("Column names collide after whitespace normalization.")
    null_tokens = {"", "nan", "none", "null", "n/a", "na", "-", "--", "unknown"}
    for column in out.select_dtypes(include=["object", "string"]):
        text = out[column].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        out[column] = text.mask(text.str.lower().isin(null_tokens))
    return out.dropna(how="all").drop_duplicates().reset_index(drop=True)
