"""Shared feature engineering and preprocessing utilities for Part B and Part E."""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES: List[str] = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak",
    "hour_sin",
    "hour_cos",
    "rest_freq",
    "distance_x_rain",
]

CATEGORICAL_FEATURES: List[str] = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]

_RESTAURANTS_CACHE: pd.DataFrame | None = None


def _get_restaurants() -> pd.DataFrame:
    global _RESTAURANTS_CACHE
    if _RESTAURANTS_CACHE is None:
        _RESTAURANTS_CACHE = pd.read_csv("data/restaurants.csv")
    return _RESTAURANTS_CACHE


def build_features(df: pd.DataFrame, freq_counts: Dict[int, int]) -> pd.DataFrame:
    """Transform raw/cleaned order rows into model-ready features using training freq_counts."""
    work = df.copy()

    # (a) Join restaurants.csv if restaurant metadata is not already present
    rest_cols = ["cuisine", "rating", "avg_prep_min", "price_tier"]
    if not all(c in work.columns for c in rest_cols):
        rest = _get_restaurants()
        work = work.merge(rest, on="restaurant_id", how="left")

    # (b) Extract hour and peak-hour flag (19 to 21 inclusive) from order_ts
    ts = pd.to_datetime(work["order_ts"])
    work["hour"] = ts.dt.hour.astype(float)
    work["is_peak"] = ((work["hour"] >= 19) & (work["hour"] <= 21)).astype(float)

    # (c) Cyclical hour encoding
    work["hour_sin"] = np.sin(2.0 * np.pi * work["hour"] / 24.0)
    work["hour_cos"] = np.cos(2.0 * np.pi * work["hour"] / 24.0)

    # (d) Frequency encoding of restaurant_id from training-only freq_counts
    work["rest_freq"] = (
        work["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    )

    # (e) Interaction feature (distance_km x rain indicator) and binned distance feature
    is_rain = work["weather"].isin(["rain", "heavy_rain"]).astype(float)
    work["distance_x_rain"] = work["distance_km"].astype(float) * is_rain

    dist = pd.to_numeric(work["distance_km"], errors="coerce")
    band = pd.Series("missing", index=work.index, dtype="object")
    band.loc[dist <= 3.0] = "short"
    band.loc[(dist > 3.0) & (dist <= 7.0)] = "medium"
    band.loc[dist > 7.0] = "long"
    work["distance_band"] = band

    return work[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()


def make_preprocessor(linear: bool = True) -> ColumnTransformer:
    """Build ColumnTransformer; drop='first' for linear models to ensure full column rank."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    ohe = OneHotEncoder(
        drop="first" if linear else None,
        handle_unknown="ignore",
        sparse_output=False,
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", ohe),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )


def get_eta_val_split(
    train_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fixed 80/20 random validation split of train.csv (seed 42) for Stage 1."""
    tr_sub, val_sub = train_test_split(train_df, test_size=0.20, random_state=42)
    return tr_sub.reset_index(drop=True), val_sub.reset_index(drop=True)