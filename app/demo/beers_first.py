import pandas as pd


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["abv"] = out["abv"].astype(float)
    out["ounces"] = out["ounces"].astype(float)
    return out.drop_duplicates().reset_index(drop=True)
