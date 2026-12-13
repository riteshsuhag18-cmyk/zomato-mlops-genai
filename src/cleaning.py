"""Part A data cleaning, outlier flagging, and train-only imputation utilities."""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

MISSING_TRACK_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE_COLS = ["distance_km", "prep_time_min", "rider_load"]


def _count_missing(df: pd.DataFrame) -> int:
    return int(df[MISSING_TRACK_COLS].isna().sum().sum())


def clean_orders(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    """Apply the 4 required cleaning steps in exact order and return (cleaned_df, step_log)."""
    work = df.copy()
    log: List[Dict[str, object]] = [
        {
            "step": "Raw loaded (orders.csv)",
            "rows": len(work),
            "missing_cells": _count_missing(work),
            "notes": "Loaded with keep_default_na=False, na_values=['']",
        }
    ]

    # Step 1: Remove exact duplicate rows, keeping first occurrence
    before_dup = len(work)
    work = work.drop_duplicates(keep="first").reset_index(drop=True)
    log.append(
        {
            "step": "Step 1: Remove exact duplicates",
            "rows": len(work),
            "missing_cells": _count_missing(work),
            "notes": f"Removed {before_dup - len(work)} exact duplicate rows",
        }
    )

    # Step 2: Standardise strings
    work["city"] = (
        work["city"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    na_weather_count = int((work["weather"] == "NA").sum())
    work["weather"] = work["weather"].replace("NA", np.nan)
    log.append(
        {
            "step": "Step 2: Standardise strings",
            "rows": len(work),
            "missing_cells": _count_missing(work),
            "notes": f"Normalised city names; converted {na_weather_count} 'NA' weather strings to NaN",
        }
    )

    # Step 3: Correct types (order_value_inr -> float, order_ts -> datetime)
    work["order_value_inr"] = (
        work["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    ts_raw = work["order_ts"].astype(str).str.strip()
    is_day_first = ts_raw.str.contains("/", regex=False)
    parsed_ts = pd.Series(pd.NaT, index=work.index, dtype="datetime64[ns]")
    parsed_ts.loc[~is_day_first] = pd.to_datetime(
        ts_raw.loc[~is_day_first], format="%Y-%m-%d %H:%M"
    )
    parsed_ts.loc[is_day_first] = pd.to_datetime(
        ts_raw.loc[is_day_first], format="%d/%m/%Y %H:%M"
    )
    work["order_ts"] = parsed_ts

    for col in ["items", "distance_km", "prep_time_min", "rider_load", "delivery_time_min", "cancelled", "promo_used", "refund_issued"]:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    log.append(
        {
            "step": "Step 3: Correct data types",
            "rows": len(work),
            "missing_cells": _count_missing(work),
            "notes": "Parsed order_value_inr to float and both order_ts formats explicitly",
        }
    )

    # Step 4: Remove impossible values (items == 0 or distance_km < 0), preserving NaNs
    impossible_mask = (work["items"] == 0) | (work["distance_km"] < 0)
    n_impossible = int(impossible_mask.sum())
    work = work.loc[~impossible_mask].reset_index(drop=True)
    log.append(
        {
            "step": "Step 4: Remove impossible values",
            "rows": len(work),
            "missing_cells": _count_missing(work),
            "notes": f"Removed {n_impossible} rows with items == 0 or distance_km < 0",
        }
    )

    return work, log


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """Flag IQR outliers on order_value_inr using training-set fences only."""
    tr = train.copy()
    te = test.copy()

    q1 = float(tr["order_value_inr"].quantile(0.25))
    q3 = float(tr["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    tr["is_value_outlier"] = (
        (tr["order_value_inr"] < lower) | (tr["order_value_inr"] > upper)
    ).astype(int)
    te["is_value_outlier"] = (
        (te["order_value_inr"] < lower) | (te["order_value_inr"] > upper)
    ).astype(int)

    stats = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower": lower,
        "upper": upper,
        "train_flagged": int(tr["is_value_outlier"].sum()),
        "test_flagged": int(te["is_value_outlier"].sum()),
    }
    return tr, te, stats


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Impute numeric columns with training medians and weather with training mode."""
    tr = train.copy()
    te = test.copy()

    fill_values: Dict[str, object] = {}
    for col in NUMERIC_IMPUTE_COLS:
        med = float(tr[col].median())
        fill_values[col] = med
        tr[col] = tr[col].fillna(med)
        te[col] = te[col].fillna(med)

    weather_mode = str(tr["weather"].mode(dropna=True).iloc[0])
    fill_values["weather"] = weather_mode
    tr["weather"] = tr["weather"].fillna(weather_mode)
    te["weather"] = te["weather"].fillna(weather_mode)

    assert int(tr.isna().sum().sum()) == 0, "Training set still has missing values!"
    assert int(te.isna().sum().sum()) == 0, "Test set still has missing values!"

    return tr, te, fill_values