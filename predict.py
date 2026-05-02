"""Submission interface — this is what Gobblecube's grader imports.

The grader will call `predict` once per held-out request. The signature below
is fixed; everything else (model type, preprocessing, etc.) is yours to change.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).parent
_MODEL_PATH = _ROOT / "model.pkl"
_FEATURES_PATH = _ROOT / "feature_columns.pkl"
_CATEGORY_PATH = _ROOT / "category_levels.pkl"

with open(_MODEL_PATH, "rb") as _f:
    _MODEL = pickle.load(_f)
with open(_FEATURES_PATH, "rb") as _f:
    _FEATURE_COLUMNS = pickle.load(_f)
with open(_CATEGORY_PATH, "rb") as _f:
    _CATEGORY_LEVELS = pickle.load(_f)

ZONE_DTYPE = np.int16
PASSENGER_DTYPE = np.int8
WEEKDAY_DTYPE = np.int8
WEEK_DTYPE = np.int8
MONTH_DTYPE = np.int8
HOUR_DTYPE = np.int8
MINSEC_DTYPE = np.int8
YEAR_DTYPE = np.int16
DATE_FEAT_DTYPE = np.int16


def _preprocess_request(request: dict) -> pd.DataFrame:
    """Convert a single request dict to the model's expected DataFrame."""
    df = pd.DataFrame([request])
    df["requested_at"] = pd.to_datetime(df["requested_at"])

    df["request_day"] = df["requested_at"].dt.day.astype(WEEK_DTYPE)
    df["request_weekday"] = df["requested_at"].dt.weekday.astype(WEEKDAY_DTYPE)
    df["request_week"] = df["requested_at"].dt.isocalendar().week.astype(WEEK_DTYPE)
    df["request_month"] = df["requested_at"].dt.month.astype(MONTH_DTYPE)
    df["request_hour"] = df["requested_at"].dt.hour.astype(HOUR_DTYPE)
    df["request_minute"] = df["requested_at"].dt.minute.astype(MINSEC_DTYPE)
    df["request_sec"] = df["requested_at"].dt.second.astype(MINSEC_DTYPE)
    df["request_year"] = df["requested_at"].dt.year.astype(YEAR_DTYPE)
    df["request_date_feat"] = (df["request_year"] * 12 + df["request_month"]).astype(DATE_FEAT_DTYPE)

    df["pickup_zone"] = df["pickup_zone"].astype(ZONE_DTYPE)
    df["dropoff_zone"] = df["dropoff_zone"].astype(ZONE_DTYPE)
    df["passenger_count"] = df["passenger_count"].astype(PASSENGER_DTYPE)

    df = df.reindex(columns=_FEATURE_COLUMNS, fill_value=0)

    pickup_dtype = pd.CategoricalDtype(
        categories=pd.Index(_CATEGORY_LEVELS["pickup_zone"], dtype=ZONE_DTYPE)
    )
    dropoff_dtype = pd.CategoricalDtype(
        categories=pd.Index(_CATEGORY_LEVELS["dropoff_zone"], dtype=ZONE_DTYPE)
    )
    df["pickup_zone"] = df["pickup_zone"].astype(pickup_dtype)
    df["dropoff_zone"] = df["dropoff_zone"].astype(dropoff_dtype)

    return df


def predict(request: dict) -> float:
    """Predict trip duration in seconds.

    Input schema:
        {
            "pickup_zone":     int,   # NYC taxi zone, 1-265
            "dropoff_zone":    int,
            "requested_at":    str,   # ISO 8601 datetime
            "passenger_count": int,
        }
    """
    x = _preprocess_request(request)
    pred = float(_MODEL.predict(x)[0])
    return max(200.0, pred)
