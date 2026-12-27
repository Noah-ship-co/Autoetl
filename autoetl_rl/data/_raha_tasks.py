"""Build the five Raha task sets from slices of the original dirty tables."""

from __future__ import annotations

import os

import pandas as pd

from autoetl_rl.data._task_files import save_task_artifacts
from autoetl_rl.envs.table_etl_env import TableETLTask


def build_raha_tasks(raw_raha_dir: str, out_root: str) -> list[TableETLTask]:
    tasks: list[TableETLTask] = []

    # --- 1. BigDaMa/raha: BEERS (real dirty.csv with '12.0 oz', '12.0 oz.', '12.0 ounce', 'N/A') ---
    beers_raw = pd.read_csv(
        os.path.join(raw_raha_dir, "beers", "dirty.csv"), dtype=str, keep_default_na=False
    )
    for slice_i, start in enumerate((0, 300, 700, 1200, 1600, 2000)):
        sample = beers_raw.iloc[start : start + 120].copy().reset_index(drop=True)
        if slice_i % 2 == 0:
            task_id = f"raha_beers_norm_{slice_i}"
            instruction = (
                "1. Keep only columns `['id', 'beer_name', 'style', 'ounces', 'abv', 'ibu', 'state']`.\n"
                "2. In `ounces`, extract the numeric value as float (handling any unit suffixes such as `oz`, `oz.`, `ounce`, `oz. Silo Can`, etc.).\n"
                "3. Convert `abv` and `ibu` to float (treating `'N/A'`, `''`, or non-numeric placeholders as `NaN`).\n"
                "4. Strip whitespace from `beer_name`, `style`, and `state`, and uppercase `state`.\n"
                "5. Drop rows where `abv` or `ounces` is null, and drop duplicate `id` rows keeping the first occurrence.\n"
                "6. Add column `abv_pct` equal to `(abv * 100).round(2)`.\n"
                "7. Sort by `id` ascending (as integer) and reset index (`drop=True`)."
            )
            reference = """
import re
import pandas as pd

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    cols = ['id', 'beer_name', 'style', 'ounces', 'abv', 'ibu', 'state']
    out = df[cols].copy()
    out['id'] = pd.to_numeric(out['id'], errors='coerce')
    out['ounces'] = out['ounces'].astype(str).str.extract(r'([-+]?\\d+(?:\\.\\d+)?)')[0]
    out['ounces'] = pd.to_numeric(out['ounces'], errors='coerce')
    out['abv'] = pd.to_numeric(out['abv'], errors='coerce')
    out['ibu'] = pd.to_numeric(out['ibu'], errors='coerce')
    for c in ('beer_name', 'style', 'state'):
        out[c] = out[c].fillna('').astype(str).str.strip()
        out.loc[out[c] == '', c] = pd.NA
    out['state'] = out['state'].str.upper()
    out = out.dropna(subset=['id', 'abv', 'ounces'])
    out['id'] = out['id'].astype(int)
    out = out.drop_duplicates(subset=['id'], keep='first')
    out['abv_pct'] = (out['abv'] * 100.0).round(2)
    out = out.sort_values('id', ascending=True).reset_index(drop=True)
    return out
"""
            contract = {
                "no_null_cols": ["id", "ounces", "abv", "abv_pct"],
                "unique_key_cols": ["id"],
                "regex_patterns": {"state": r"^[A-Z]{2}$"},
                "value_ranges": {"abv_pct": [0.0, 25.0], "ounces": [1.0, 200.0]},
            }
            tasks.append(
                save_task_artifacts(
                    out_root,
                    task_id,
                    "heldout_real",
                    "raha_beers",
                    sample,
                    instruction,
                    reference,
                    contract,
                    True,
                    2,
                )
            )
        else:
            task_id = f"raha_beers_agg_{slice_i}"
            instruction = (
                "1. Parse `ounces` (extracting float value ignoring any `oz`/`oz.`/`ounce` text) and `abv` (float, invalid -> NaN).\n"
                "2. Normalize `state` by stripping whitespace and converting to uppercase; drop rows where `state`, `ounces`, or `abv` is null/empty.\n"
                "3. Group by `state` and compute:\n"
                "   - `beer_count`: number of rows in that state (int)\n"
                "   - `avg_abv_pct`: mean of `abv * 100` rounded to 2 decimals (float)\n"
                "   - `max_ounces`: maximum `ounces` rounded to 2 decimals (float)\n"
                "4. Return columns `['state', 'beer_count', 'avg_abv_pct', 'max_ounces']` sorted by `state` ascending and reset index."
            )
            reference = """
import pandas as pd

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out['ounces'] = pd.to_numeric(out['ounces'].astype(str).str.extract(r'([-+]?\\d+(?:\\.\\d+)?)')[0], errors='coerce')
    out['abv'] = pd.to_numeric(out['abv'], errors='coerce')
    out['state'] = out['state'].fillna('').astype(str).str.strip().str.upper()
    out = out[(out['state'] != '') & out['ounces'].notna() & out['abv'].notna()]
    agg = out.groupby('state', as_index=False).agg(
        beer_count=('abv', 'size'),
        avg_abv_pct=('abv', lambda s: round(float(s.mean()) * 100.0, 2)),
        max_ounces=('ounces', lambda s: round(float(s.max()), 2)),
    )
    agg['beer_count'] = agg['beer_count'].astype(int)
    agg = agg.sort_values('state', ascending=True).reset_index(drop=True)
    return agg[['state', 'beer_count', 'avg_abv_pct', 'max_ounces']]
"""
            contract = {
                "no_null_cols": ["state", "beer_count", "avg_abv_pct", "max_ounces"],
                "unique_key_cols": ["state"],
                "regex_patterns": {"state": r"^[A-Z]{2}$"},
            }
            tasks.append(
                save_task_artifacts(
                    out_root,
                    task_id,
                    "heldout_real",
                    "raha_beers",
                    sample,
                    instruction,
                    reference,
                    contract,
                    True,
                    3,
                )
            )

    # --- 2. BigDaMa/raha: HOSPITAL (real 'empty' nulls, '92%', '28 patients', lowercase state/city) ---
    hospital_raw = pd.read_csv(
        os.path.join(raw_raha_dir, "hospital", "dirty.csv"), dtype=str, keep_default_na=False
    )
    for slice_i, start in enumerate((0, 160, 320, 480, 640, 800)):
        sample = hospital_raw.iloc[start : start + 120].copy().reset_index(drop=True)
        if slice_i % 2 == 0:
            task_id = f"raha_hospital_clean_{slice_i}"
            instruction = (
                "1. Select columns `['provider_number', 'name', 'city', 'state', 'zip', 'measure_code', 'score', 'sample']`.\n"
                "2. Replace literal `'empty'` (case-insensitive, with any surrounding whitespace) and empty strings `''` with `NaN` across all selected columns.\n"
                "3. Strip whitespace on text columns; uppercase `state`, and title-case `city`.\n"
                "4. Parse `score` by stripping `%` and converting to float (invalid/missing -> `NaN`).\n"
                "5. Parse `sample` by extracting the leading integer (e.g. `'28 patients'` -> `28`, missing -> `NaN`) as float.\n"
                "6. Keep only rows where `provider_number`, `score`, and `sample` are non-null and `state` is a valid 2-letter alphabetic code matching `^[A-Z]{2}$`.\n"
                "7. Deduplicate on `['provider_number', 'measure_code']` keeping the first row, sort by `['provider_number', 'measure_code']` ascending (as strings), and reset index."
            )
            reference = """
import pandas as pd

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    cols = ['provider_number', 'name', 'city', 'state', 'zip', 'measure_code', 'score', 'sample']
    out = df[cols].copy()
    for c in cols:
        s = out[c].fillna('').astype(str).str.strip()
        s = s.mask(s.str.lower().isin(['', 'empty', 'nan', 'none', 'null']), pd.NA)
        out[c] = s
    out['state'] = out['state'].str.upper()
    out['city'] = out['city'].str.title()
    out['score'] = pd.to_numeric(out['score'].astype(str).str.replace('%', '', regex=False).str.strip(), errors='coerce')
    out['sample'] = pd.to_numeric(out['sample'].astype(str).str.extract(r'(\\d+)')[0], errors='coerce')
    out = out[out['provider_number'].notna() & out['score'].notna() & out['sample'].notna()]
    out = out[out['state'].fillna('').str.match(r'^[A-Z]{2}$')]
    out = out.drop_duplicates(subset=['provider_number', 'measure_code'], keep='first')
    out = out.sort_values(['provider_number', 'measure_code'], ascending=True).reset_index(drop=True)
    return out
"""
            contract = {
                "no_null_cols": ["provider_number", "state", "score", "sample"],
                "unique_key_cols": [["provider_number", "measure_code"]],
                "regex_patterns": {"state": r"^[A-Z]{2}$"},
                "forbid_tokens": {"name": ["empty"], "city": ["empty"]},
            }
            tasks.append(
                save_task_artifacts(
                    out_root,
                    task_id,
                    "heldout_real",
                    "raha_hospital",
                    sample,
                    instruction,
                    reference,
                    contract,
                    True,
                    3,
                )
            )
        else:
            task_id = f"raha_hospital_summary_{slice_i}"
            instruction = (
                "1. Replace literal `'empty'` (case-insensitive) and blank strings with `NaN`.\n"
                "2. Parse `score` (strip `%`, convert to float) and `sample` (extract integer count from strings like `'28 patients'`, convert to float).\n"
                "3. Normalize `condition` (strip whitespace and lowercase) and `state` (strip and uppercase).\n"
                "4. Filter to rows where `condition`, `score`, and `sample` are non-null and `sample > 0`.\n"
                "5. Group by `condition` and compute:\n"
                "   - `n_measures`: row count (int)\n"
                "   - `mean_score`: mean of `score` rounded to 2 decimals (float)\n"
                "   - `total_patients`: sum of `sample` as int\n"
                "6. Return columns `['condition', 'n_measures', 'mean_score', 'total_patients']` sorted by `condition` ascending and reset index."
            )
            reference = """
import pandas as pd

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ('condition', 'score', 'sample'):
        s = out[c].fillna('').astype(str).str.strip()
        out[c] = s.mask(s.str.lower().isin(['', 'empty', 'nan', 'none', 'null']), pd.NA)
    out['condition'] = out['condition'].str.lower()
    out['score'] = pd.to_numeric(out['score'].astype(str).str.replace('%', '', regex=False).str.strip(), errors='coerce')
    out['sample'] = pd.to_numeric(out['sample'].astype(str).str.extract(r'(\\d+)')[0], errors='coerce')
    out = out[out['condition'].notna() & out['score'].notna() & out['sample'].notna() & (out['sample'] > 0)]
    agg = out.groupby('condition', as_index=False).agg(
        n_measures=('score', 'size'),
        mean_score=('score', lambda s: round(float(s.mean()), 2)),
        total_patients=('sample', lambda s: int(round(float(s.sum())))),
    )
    agg['n_measures'] = agg['n_measures'].astype(int)
    agg['total_patients'] = agg['total_patients'].astype(int)
    return agg.sort_values('condition', ascending=True).reset_index(drop=True)[['condition', 'n_measures', 'mean_score', 'total_patients']]
"""
            contract = {
                "no_null_cols": ["condition", "n_measures", "mean_score", "total_patients"],
                "unique_key_cols": ["condition"],
                "forbid_tokens": {"condition": ["empty"]},
            }
            tasks.append(
                save_task_artifacts(
                    out_root,
                    task_id,
                    "heldout_real",
                    "raha_hospital",
                    sample,
                    instruction,
                    reference,
                    contract,
                    True,
                    3,
                )
            )

    # --- 3. BigDaMa/raha: FLIGHTS (compound 'UA-664-ORD-PHL', '12/02/2011 6:55 a.m.', 'a.m./p.m.') ---
    flights_raw = pd.read_csv(
        os.path.join(raw_raha_dir, "flights", "dirty.csv"), dtype=str, keep_default_na=False
    )
    for slice_i, start in enumerate((0, 350, 700, 1100, 1500, 1900)):
        sample = flights_raw.iloc[start : start + 140].copy().reset_index(drop=True)
        task_id = f"raha_flights_parse_{slice_i}"
        if slice_i % 2 == 0:
            instruction = (
                "1. Split compound column `flight` (format `AIRLINE-NUM-ORIG-DEST`, e.g. `'UA-664-ORD-PHL'`) into 4 columns: `airline`, `flight_num`, `origin`, `dest` (strip & uppercase `airline`, `origin`, `dest`).\n"
                "2. Normalize `sched_dep_time` and `act_dep_time` to 24-hour `HH:MM` format (handling optional leading date like `'12/02/2011 6:55 a.m.'`, `'a.m.'`/`'p.m.'` with dots or without, and converting blanks/invalid to `NaN`).\n"
                "3. Keep only rows where `sched_dep_time` and `act_dep_time` are both non-null.\n"
                "4. Compute `dep_delay_min` (int): `(act_minutes - sched_minutes)` where minutes are since midnight; if `dep_delay_min < -720` add `1440`, if `dep_delay_min > 720` subtract `1440`.\n"
                "5. Return columns `['tuple_id', 'airline', 'origin', 'dest', 'sched_dep_time', 'act_dep_time', 'dep_delay_min']` sorted by `tuple_id` ascending (as integer) and reset index."
            )
            reference = """
import re
import pandas as pd

def _parse_hhmm(val):
    if pd.isna(val):
        return None
    s = str(val).strip().lower()
    if not s:
        return None
    m = re.search(r'(\\d{1,2}):(\\d{2})\\s*([ap])\\.?m\\.?', s)
    if not m:
        return None
    hh, mm, ap = int(m.group(1)), int(m.group(2)), m.group(3)
    if hh == 12:
        hh = 0 if ap == 'a' else 12
    elif ap == 'p':
        hh += 12
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return None
    return f'{hh:02d}:{mm:02d}'

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    parts = out['flight'].astype(str).str.strip().str.split('-', expand=True)
    out['airline'] = parts[0].str.strip().str.upper()
    out['flight_num'] = parts[1].str.strip()
    out['origin'] = parts[2].str.strip().str.upper()
    out['dest'] = parts[3].str.strip().str.upper()
    out['sched_dep_time'] = out['sched_dep_time'].map(_parse_hhmm)
    out['act_dep_time'] = out['act_dep_time'].map(_parse_hhmm)
    out = out[out['sched_dep_time'].notna() & out['act_dep_time'].notna()].copy()
    s_min = out['sched_dep_time'].str.slice(0, 2).astype(int) * 60 + out['sched_dep_time'].str.slice(3, 5).astype(int)
    a_min = out['act_dep_time'].str.slice(0, 2).astype(int) * 60 + out['act_dep_time'].str.slice(3, 5).astype(int)
    diff = a_min - s_min
    diff = diff.where(diff >= -720, diff + 1440)
    diff = diff.where(diff <= 720, diff - 1440)
    out['dep_delay_min'] = diff.astype(int)
    out['tuple_id'] = pd.to_numeric(out['tuple_id'], errors='coerce').astype(int)
    cols = ['tuple_id', 'airline', 'origin', 'dest', 'sched_dep_time', 'act_dep_time', 'dep_delay_min']
    return out[cols].sort_values('tuple_id', ascending=True).reset_index(drop=True)
"""
            contract = {
                "no_null_cols": [
                    "tuple_id",
                    "airline",
                    "origin",
                    "dest",
                    "sched_dep_time",
                    "act_dep_time",
                    "dep_delay_min",
                ],
                "unique_key_cols": ["tuple_id"],
                "regex_patterns": {
                    "sched_dep_time": r"^\d{2}:\d{2}$",
                    "act_dep_time": r"^\d{2}:\d{2}$",
                    "origin": r"^[A-Z]{3}$",
                    "dest": r"^[A-Z]{3}$",
                },
            }
            tasks.append(
                save_task_artifacts(
                    out_root,
                    task_id,
                    "heldout_real",
                    "raha_flights",
                    sample,
                    instruction,
                    reference,
                    contract,
                    True,
                    3,
                )
            )
        else:
            instruction = (
                "1. Extract `airline`, `origin`, and `dest` (all uppercase) from compound `flight` (`AIRLINE-NUM-ORIG-DEST`).\n"
                "2. Normalize `sched_arr_time` and `act_arr_time` to 24-hour `HH:MM` strings (stripping any leading date like `'12/02/2011 '` and converting `'a.m.'`/`'p.m.'`; blanks/unparseable -> `NaN`).\n"
                "3. Keep only rows where `sched_arr_time` is non-null.\n"
                "4. Deduplicate on `['flight', 'sched_arr_time']` keeping the row with the smallest integer `tuple_id`.\n"
                "5. Return columns `['tuple_id', 'flight', 'airline', 'origin', 'dest', 'sched_arr_time', 'act_arr_time']` sorted by `tuple_id` ascending and reset index."
            )
            reference = """
import re
import pandas as pd

def _parse_hhmm(val):
    if pd.isna(val):
        return None
    s = str(val).strip().lower()
    if not s:
        return None
    m = re.search(r'(\\d{1,2}):(\\d{2})\\s*([ap])\\.?m\\.?', s)
    if not m:
        return None
    hh, mm, ap = int(m.group(1)), int(m.group(2)), m.group(3)
    if hh == 12:
        hh = 0 if ap == 'a' else 12
    elif ap == 'p':
        hh += 12
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return None
    return f'{hh:02d}:{mm:02d}'

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out['tuple_id'] = pd.to_numeric(out['tuple_id'], errors='coerce').astype(int)
    parts = out['flight'].astype(str).str.strip().str.split('-', expand=True)
    out['airline'] = parts[0].str.strip().str.upper()
    out['origin'] = parts[2].str.strip().str.upper()
    out['dest'] = parts[3].str.strip().str.upper()
    out['sched_arr_time'] = out['sched_arr_time'].map(_parse_hhmm)
    out['act_arr_time'] = out['act_arr_time'].map(_parse_hhmm)
    out = out[out['sched_arr_time'].notna()].copy()
    out = out.sort_values('tuple_id', ascending=True).drop_duplicates(subset=['flight', 'sched_arr_time'], keep='first')
    cols = ['tuple_id', 'flight', 'airline', 'origin', 'dest', 'sched_arr_time', 'act_arr_time']
    return out[cols].reset_index(drop=True)
"""
            contract = {
                "no_null_cols": ["tuple_id", "flight", "airline", "origin", "dest", "sched_arr_time"],
                "unique_key_cols": [["flight", "sched_arr_time"]],
                "regex_patterns": {"sched_arr_time": r"^\d{2}:\d{2}$"},
            }
            tasks.append(
                save_task_artifacts(
                    out_root,
                    task_id,
                    "heldout_real",
                    "raha_flights",
                    sample,
                    instruction,
                    reference,
                    contract,
                    True,
                    3,
                )
            )

    # --- 4. BigDaMa/raha: MOVIES_1 ('90 min', '14 August 2015 (USA)', comma lists, numeric strings) ---
    movies_raw = pd.read_csv(
        os.path.join(raw_raha_dir, "movies_1", "dirty.csv"), dtype=str, keep_default_na=False
    )
    for slice_i, start in enumerate((0, 900, 1800, 2700, 3600, 4500)):
        sample = movies_raw.iloc[start : start + 120].copy().reset_index(drop=True)
        task_id = f"raha_movies_clean_{slice_i}"
        if slice_i % 2 == 0:
            instruction = (
                "1. Keep columns `['id', 'name', 'year', 'duration', 'rating_value', 'rating_count', 'country', 'genre']`.\n"
                "2. Parse `duration` into numeric minutes as float (e.g. `'90 min'` -> `90.0`; if formatted `'1 h 30 min'` convert to total minutes; blank/invalid -> `NaN`).\n"
                "3. Parse `year` (float/int), `rating_value` (float), and `rating_count` (strip commas before numeric conversion -> float).\n"
                "4. Extract `primary_country` as the first entry of `country` split by `','` (stripped, empty -> `NaN`), and `primary_genre` as the first entry of `genre` split by `','` (stripped, empty -> `NaN`).\n"
                "5. Drop rows where `duration`, `rating_value`, `year`, or `primary_genre` is null, cast `year` to int, and deduplicate by `id` keeping the first row.\n"
                "6. Return columns `['id', 'name', 'year', 'duration_min', 'rating_value', 'rating_count', 'primary_country', 'primary_genre']` (renaming `duration` -> `duration_min`), sorted by `id` ascending and reset index."
            )
            reference = """
import re
import pandas as pd

def _parse_dur(v):
    if pd.isna(v):
        return None
    s = str(v).strip().lower()
    if not s:
        return None
    mh = re.search(r'(\\d+)\\s*h', s)
    mm = re.search(r'(\\d+)\\s*min', s)
    if mh or mm:
        tot = (int(mh.group(1)) * 60 if mh else 0) + (int(mm.group(1)) if mm else 0)
        return float(tot)
    m = re.search(r'(\\d+(?:\\.\\d+)?)', s)
    return float(m.group(1)) if m else None

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[['id', 'name', 'year', 'duration', 'rating_value', 'rating_count', 'country', 'genre']].copy()
    out['id'] = out['id'].astype(str).str.strip()
    out['name'] = out['name'].astype(str).str.strip()
    out['year'] = pd.to_numeric(out['year'], errors='coerce')
    out['duration_min'] = out['duration'].map(_parse_dur)
    out['rating_value'] = pd.to_numeric(out['rating_value'], errors='coerce')
    out['rating_count'] = pd.to_numeric(out['rating_count'].astype(str).str.replace(',', '', regex=False).str.strip(), errors='coerce')
    pc = out['country'].fillna('').astype(str).str.split(',').str[0].str.strip()
    out['primary_country'] = pc.mask(pc == '', pd.NA)
    pg = out['genre'].fillna('').astype(str).str.split(',').str[0].str.strip()
    out['primary_genre'] = pg.mask(pg == '', pd.NA)
    out = out.dropna(subset=['duration_min', 'rating_value', 'year', 'primary_genre'])
    out['year'] = out['year'].astype(int)
    out = out.drop_duplicates(subset=['id'], keep='first')
    cols = ['id', 'name', 'year', 'duration_min', 'rating_value', 'rating_count', 'primary_country', 'primary_genre']
    return out[cols].sort_values('id', ascending=True).reset_index(drop=True)
"""
            contract = {
                "no_null_cols": ["id", "year", "duration_min", "rating_value", "primary_genre"],
                "unique_key_cols": ["id"],
                "value_ranges": {"rating_value": [0.0, 10.0], "duration_min": [1.0, 1000.0]},
            }
            tasks.append(
                save_task_artifacts(
                    out_root,
                    task_id,
                    "heldout_real",
                    "raha_movies",
                    sample,
                    instruction,
                    reference,
                    contract,
                    True,
                    3,
                )
            )
        else:
            instruction = (
                "1. From `release_date` (e.g. `'14 August 2015 (USA)'` or `'2016 (USA)'`), extract:\n"
                "   - `release_region`: the text inside parentheses `(...)` stripped (or `NaN` if absent)\n"
                "   - `release_year`: 4-digit year integer extracted from `release_date` (or `NaN` if absent)\n"
                "2. From `actors` (comma-separated actor names), compute `n_actors` (int): `0` if null/empty, else number of non-empty comma-separated names.\n"
                "3. Convert `rating_value` to float.\n"
                "4. Filter to rows where `release_region`, `release_year`, and `rating_value` are non-null, cast `release_year` to int, and deduplicate by `id` keeping first.\n"
                "5. Return columns `['id', 'name', 'release_year', 'release_region', 'n_actors', 'rating_value']` sorted by `id` ascending and reset index."
            )
            reference = """
import pandas as pd

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[['id', 'name', 'release_date', 'actors', 'rating_value']].copy()
    out['id'] = out['id'].astype(str).str.strip()
    out['name'] = out['name'].astype(str).str.strip()
    rd = out['release_date'].fillna('').astype(str)
    reg = rd.str.extract(r'\\(([^()]+)\\)')[0].str.strip()
    out['release_region'] = reg.mask(reg.fillna('') == '', pd.NA)
    out['release_year'] = pd.to_numeric(rd.str.extract(r'(\\d{4})')[0], errors='coerce')
    def _cnt_actors(x):
        if pd.isna(x) or not str(x).strip():
            return 0
        return len([p.strip() for p in str(x).split(',') if p.strip()])
    out['n_actors'] = out['actors'].map(_cnt_actors).astype(int)
    out['rating_value'] = pd.to_numeric(out['rating_value'], errors='coerce')
    out = out.dropna(subset=['release_region', 'release_year', 'rating_value'])
    out['release_year'] = out['release_year'].astype(int)
    out = out.drop_duplicates(subset=['id'], keep='first')
    cols = ['id', 'name', 'release_year', 'release_region', 'n_actors', 'rating_value']
    return out[cols].sort_values('id', ascending=True).reset_index(drop=True)
"""
            contract = {
                "no_null_cols": ["id", "release_year", "release_region", "n_actors", "rating_value"],
                "unique_key_cols": ["id"],
                "value_ranges": {"release_year": [1880, 2030], "n_actors": [0, 500]},
            }
            tasks.append(
                save_task_artifacts(
                    out_root,
                    task_id,
                    "heldout_real",
                    "raha_movies",
                    sample,
                    instruction,
                    reference,
                    contract,
                    True,
                    3,
                )
            )

    # --- 5. BigDaMa/raha: RAYYAN (typo headers, 'eng'/'ENG'/'English', PostgreSQL '{...}' author_list) ---
    rayyan_raw = pd.read_csv(
        os.path.join(raw_raha_dir, "rayyan", "dirty.csv"), dtype=str, keep_default_na=False
    )
    for slice_i, start in enumerate((0, 160, 320, 480, 640, 800)):
        sample = rayyan_raw.iloc[start : start + 120].copy().reset_index(drop=True)
        task_id = f"raha_rayyan_clean_{slice_i}"
        instruction = (
            "1. Rename typo columns: `jounral_abbreviation` -> `journal_abbreviation`, `article_jvolumn` -> `article_volume`, `article_jissue` -> `article_issue`.\n"
            "2. Normalize `article_language`: strip whitespace, map `'english'` / `'eng'` (any case) -> `'en'`, `'french'` / `'fre'` -> `'fr'`, `'german'` / `'ger'` -> `'de'`, `'spanish'` / `'spa'` -> `'es'`, other non-empty strings -> lowercase stripped, and blank/missing -> `NaN`.\n"
            "3. Parse `article_volume` and `article_issue` as float, replacing `'-1'`, `'0'`, or blank/non-numeric with `NaN`.\n"
            "4. From PostgreSQL-style `author_list` (e.g. `'{NULL}'` or `'{\"A. Smith\",\"B. Jones\"}'`), compute `n_authors` (int): `0` if null/empty/`'{NULL}'`, else count of quoted or comma-separated author entries inside `{...}`.\n"
            "5. Convert `id` to integer, drop duplicate `id` rows keeping first, keep columns `['id', 'article_language', 'journal_abbreviation', 'article_volume', 'article_issue', 'n_authors']`, sort by `id` ascending and reset index."
        )
        reference = """
import csv
import io
import pandas as pd

def _norm_lang(v):
    if pd.isna(v):
        return pd.NA
    s = str(v).strip().lower()
    if not s or s in ('nan', 'none', 'null'):
        return pd.NA
    mp = {'eng': 'en', 'english': 'en', 'fre': 'fr', 'french': 'fr', 'ger': 'de', 'german': 'de', 'spa': 'es', 'spanish': 'es'}
    return mp.get(s, s)

def _cnt_pg_authors(v):
    if pd.isna(v):
        return 0
    s = str(v).strip()
    if not s or s.upper() in ('{NULL}', '{}', 'NULL', 'NAN'):
        return 0
    if s.startswith('{') and s.endswith('}'):
        inner = s[1:-1].strip()
    else:
        inner = s
    if not inner or inner.upper() == 'NULL':
        return 0
    row = next(csv.reader(io.StringIO(inner)))
    return len([x for x in row if x.strip() and x.strip().upper() != 'NULL'])

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns={
        'jounral_abbreviation': 'journal_abbreviation',
        'article_jvolumn': 'article_volume',
        'article_jissue': 'article_issue',
    }).copy()
    out['id'] = pd.to_numeric(out['id'], errors='coerce')
    out = out.dropna(subset=['id'])
    out['id'] = out['id'].astype(int)
    out['article_language'] = out['article_language'].map(_norm_lang)
    ja = out['journal_abbreviation'].fillna('').astype(str).str.strip()
    out['journal_abbreviation'] = ja.mask(ja == '', pd.NA)
    for col in ('article_volume', 'article_issue'):
        v = pd.to_numeric(out[col], errors='coerce')
        out[col] = v.mask(v <= 0)
    out['n_authors'] = out['author_list'].map(_cnt_pg_authors).astype(int)
    out = out.drop_duplicates(subset=['id'], keep='first')
    cols = ['id', 'article_language', 'journal_abbreviation', 'article_volume', 'article_issue', 'n_authors']
    return out[cols].sort_values('id', ascending=True).reset_index(drop=True)
"""
        contract = {
            "no_null_cols": ["id", "n_authors"],
            "unique_key_cols": ["id"],
            "forbid_tokens": {"article_language": ["eng", "english"]},
            "value_ranges": {"n_authors": [0, 500]},
        }
        tasks.append(
            save_task_artifacts(
                out_root,
                task_id,
                "heldout_real",
                "raha_rayyan",
                sample,
                instruction,
                reference,
                contract,
                True,
                3,
            )
        )

    # --- 6. Focused Difficulty-1 Real-Table Tasks across all 5 BigDaMa/raha tables (15 tasks) ---
    for slice_i, start in enumerate((100, 900, 1700)):
        # D1 Beers: strip oz/ounce suffixes + drop null abv + sort
        beers_sample = beers_raw.iloc[start : start + 90].copy().reset_index(drop=True)
        beers_instruction = (
            "1. Keep only columns `['id', 'ounces', 'abv', 'state']`.\n"
            "2. Convert `ounces` to float by extracting the number (ignoring `'oz'`, `'oz.'`, `'ounce'`, etc.), and convert `abv` to float (`errors='coerce'`).\n"
            "3. Uppercase and strip `state`, drop rows with null `id`, `ounces`, or `abv`, cast `id` to int, sort by `id` ascending and reset index."
        )
        beers_reference = """
import pandas as pd
def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[['id', 'ounces', 'abv', 'state']].copy()
    out['id'] = pd.to_numeric(out['id'], errors='coerce')
    out['ounces'] = pd.to_numeric(out['ounces'].astype(str).str.extract(r'([-+]?\\d+(?:\\.\\d+)?)')[0], errors='coerce')
    out['abv'] = pd.to_numeric(out['abv'], errors='coerce')
    out['state'] = out['state'].fillna('').astype(str).str.strip().str.upper()
    out = out.dropna(subset=['id', 'ounces', 'abv'])
    out['id'] = out['id'].astype(int)
    return out.sort_values('id', ascending=True).reset_index(drop=True)
"""
        tasks.append(
            save_task_artifacts(
                out_root,
                f"raha_beers_d1_{slice_i}",
                "heldout_real",
                "raha_beers",
                beers_sample,
                beers_instruction,
                beers_reference,
                {"no_null_cols": ["id", "ounces", "abv"]},
                True,
                1,
            )
        )

        # D1 Hospital: replace 'empty' with NaN + strip '%' from score + sort
        h_st = slice_i * 250
        hospital_sample = hospital_raw.iloc[h_st : h_st + 90].copy().reset_index(drop=True)
        hospital_instruction = (
            "1. Keep only columns `['index', 'provider_number', 'state', 'score']`.\n"
            "2. Replace literal `'empty'` (case-insensitive) and blanks with `NaN`; strip `'%'` from `score` and convert to float (`errors='coerce'`).\n"
            "3. Uppercase and strip `state`, drop rows with null `score`, cast `index` to int, sort by `index` ascending and reset index."
        )
        hospital_reference = """
import pandas as pd
def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[['index', 'provider_number', 'state', 'score']].copy()
    for c in out.columns:
        s = out[c].fillna('').astype(str).str.strip()
        out[c] = s.mask(s.str.lower().isin(['', 'empty', 'nan', 'none', 'null']), pd.NA)
    out['index'] = pd.to_numeric(out['index'], errors='coerce')
    out['state'] = out['state'].str.upper()
    out['score'] = pd.to_numeric(out['score'].astype(str).str.replace('%', '', regex=False).str.strip(), errors='coerce')
    out = out.dropna(subset=['index', 'score'])
    out['index'] = out['index'].astype(int)
    return out.sort_values('index', ascending=True).reset_index(drop=True)
"""
        tasks.append(
            save_task_artifacts(
                out_root,
                f"raha_hospital_d1_{slice_i}",
                "heldout_real",
                "raha_hospital",
                hospital_sample,
                hospital_instruction,
                hospital_reference,
                {"no_null_cols": ["index", "score"]},
                True,
                1,
            )
        )

        # D1 Flights: split compound 'flight' into airline/origin/dest + sort by tuple_id
        f_st = slice_i * 600
        flights_sample = flights_raw.iloc[f_st : f_st + 90].copy().reset_index(drop=True)
        flights_instruction = (
            "1. Split column `flight` (`AIRLINE-NUM-ORIG-DEST`) on `'-'` into uppercase `airline`, `origin`, and `dest`.\n"
            "2. Convert `tuple_id` to int, keep columns `['tuple_id', 'airline', 'origin', 'dest']`, sort by `tuple_id` ascending and reset index."
        )
        flights_reference = """
import pandas as pd
def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out['tuple_id'] = pd.to_numeric(df['tuple_id'], errors='coerce').astype(int)
    parts = df['flight'].astype(str).str.strip().str.split('-', expand=True)
    out['airline'] = parts[0].str.strip().str.upper()
    out['origin'] = parts[2].str.strip().str.upper()
    out['dest'] = parts[3].str.strip().str.upper()
    return out.sort_values('tuple_id', ascending=True).reset_index(drop=True)
"""
        tasks.append(
            save_task_artifacts(
                out_root,
                f"raha_flights_d1_{slice_i}",
                "heldout_real",
                "raha_flights",
                flights_sample,
                flights_instruction,
                flights_reference,
                {"no_null_cols": ["tuple_id", "airline", "origin", "dest"]},
                False,
                1,
            )
        )

        # D1 Movies: extract duration minutes + float rating_value + dropna + sort
        m_st = slice_i * 1500
        movies_sample = movies_raw.iloc[m_st : m_st + 90].copy().reset_index(drop=True)
        movies_instruction = (
            "1. Keep only columns `['id', 'year', 'duration', 'rating_value']`.\n"
            "2. Extract numeric minutes as float from `duration` (e.g. `'90 min'` -> `90.0`; blanks -> `NaN`), and convert `year` and `rating_value` to numeric (`errors='coerce'`).\n"
            "3. Drop rows with null `duration`, `year`, or `rating_value`, cast `year` to int, sort by `id` ascending and reset index."
        )
        movies_reference = """
import pandas as pd
def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[['id', 'year', 'duration', 'rating_value']].copy()
    out['id'] = out['id'].astype(str).str.strip()
    out['year'] = pd.to_numeric(out['year'], errors='coerce')
    out['duration'] = pd.to_numeric(out['duration'].astype(str).str.extract(r'(\\d+(?:\\.\\d+)?)')[0], errors='coerce')
    out['rating_value'] = pd.to_numeric(out['rating_value'], errors='coerce')
    out = out.dropna(subset=['year', 'duration', 'rating_value'])
    out['year'] = out['year'].astype(int)
    return out.sort_values('id', ascending=True).reset_index(drop=True)
"""
        tasks.append(
            save_task_artifacts(
                out_root,
                f"raha_movies_d1_{slice_i}",
                "heldout_real",
                "raha_movies",
                movies_sample,
                movies_instruction,
                movies_reference,
                {"no_null_cols": ["id", "year", "duration", "rating_value"]},
                True,
                1,
            )
        )

        # D1 Rayyan: rename typo headers + lowercase language ('english'/'eng' -> 'en') + sort
        r_st = slice_i * 250
        rayyan_sample = rayyan_raw.iloc[r_st : r_st + 90].copy().reset_index(drop=True)
        rayyan_instruction = (
            "1. Rename `jounral_abbreviation` -> `journal_abbreviation` and `article_jvolumn` -> `article_volume`.\n"
            "2. Normalize `article_language`: strip & lowercase, map `'eng'` and `'english'` -> `'en'`, blanks -> `NaN`.\n"
            "3. Cast `id` to int, keep columns `['id', 'article_language', 'journal_abbreviation', 'article_volume']`, sort by `id` ascending and reset index."
        )
        rayyan_reference = """
import pandas as pd
def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns={'jounral_abbreviation': 'journal_abbreviation', 'article_jvolumn': 'article_volume'}).copy()
    out['id'] = pd.to_numeric(out['id'], errors='coerce').astype(int)
    lang = out['article_language'].fillna('').astype(str).str.strip().str.lower()
    lang = lang.replace({'eng': 'en', 'english': 'en'})
    out['article_language'] = lang.mask(lang == '', pd.NA)
    ja = out['journal_abbreviation'].fillna('').astype(str).str.strip()
    out['journal_abbreviation'] = ja.mask(ja == '', pd.NA)
    out['article_volume'] = pd.to_numeric(out['article_volume'], errors='coerce')
    return out[['id', 'article_language', 'journal_abbreviation', 'article_volume']].sort_values('id', ascending=True).reset_index(drop=True)
"""
        tasks.append(
            save_task_artifacts(
                out_root,
                f"raha_rayyan_d1_{slice_i}",
                "heldout_real",
                "raha_rayyan",
                rayyan_sample,
                rayyan_instruction,
                rayyan_reference,
                {"no_null_cols": ["id"]},
                True,
                1,
            )
        )

    return tasks
