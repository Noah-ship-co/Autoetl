import pandas as pd


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for column in out.select_dtypes(include=["object", "string"]):
        text = out[column].astype("string").str.strip()
        out[column] = text.mask(text.str.lower().isin({"", "nan", "n/a", "null", "none"}))

    has_percent = out["abv"].astype("string").str.contains("%", na=False)
    for column in ("ounces", "abv", "ibu"):
        if column in out.columns:
            number = out[column].astype("string").str.extract(r"([+-]?\d+(?:\.\d+)?)", expand=False)
            out[column] = pd.to_numeric(number, errors="coerce").astype(float)
    abv = out["abv"]
    out["abv"] = abv.where(~has_percent & (abv <= 1), abv / 100).round(4)
    return out.drop_duplicates().reset_index(drop=True)
