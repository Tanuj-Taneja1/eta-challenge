from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

DATA_DIR = Path(__file__).parent / "data"
MODEL_PATH = Path(__file__).parent / "model.pkl"
FEATURES_PATH = Path(__file__).parent / "feature_columns.pkl"
CATEGORY_PATH = Path(__file__).parent / "category_levels.pkl"

TARGET = "duration_seconds"

FEATURES = [
    "pickup_zone",
    "dropoff_zone",
    "passenger_count",
    "request_weekday",
    "request_week",
    "request_month",
    "request_hour",
    "request_minute",
    "request_sec",
    "request_year",
    "request_date_feat",
    "request_day",
]

# ---------------- OUTLIER CONFIG ----------------
REMOVE_OUTLIERS = True
MIN_PAIR_COUNT = 50
LOWER_PCT = 0.001
UPPER_PCT = 0.01
# ------------------------------------------------

# compact dtypes
ZONE_DTYPE = np.int16
PASSENGER_DTYPE = np.int8
WEEKDAY_DTYPE = np.int8
WEEK_DTYPE = np.int8
MONTH_DTYPE = np.int8
HOUR_DTYPE = np.int8
MINSEC_DTYPE = np.int8
YEAR_DTYPE = np.int16
DATE_FEAT_DTYPE = np.int16


# =========================================================
# FEATURE ENGINEERING
# =========================================================
def add_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["requested_at"] = pd.to_datetime(df["requested_at"])

    df["request_day"] = df["requested_at"].dt.day.astype(np.int8)
    df["request_weekday"] = df["requested_at"].dt.weekday.astype(WEEKDAY_DTYPE)
    df["request_week"] = df["requested_at"].dt.isocalendar().week.astype(WEEK_DTYPE)
    df["request_month"] = df["requested_at"].dt.month.astype(MONTH_DTYPE)
    df["request_hour"] = df["requested_at"].dt.hour.astype(HOUR_DTYPE)
    df["request_minute"] = df["requested_at"].dt.minute.astype(MINSEC_DTYPE)
    df["request_sec"] = df["requested_at"].dt.second.astype(MINSEC_DTYPE)
    df["request_year"] = df["requested_at"].dt.year.astype(YEAR_DTYPE)
    df["request_date_feat"] = (df["request_year"] * 12 + df["request_month"]).astype(DATE_FEAT_DTYPE)

    return df


def add_trip_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["pickup_zone"] = df["pickup_zone"].astype(ZONE_DTYPE).astype("category")
    df["dropoff_zone"] = df["dropoff_zone"].astype(ZONE_DTYPE).astype("category")
    df["passenger_count"] = df["passenger_count"].astype(PASSENGER_DTYPE)
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = add_datetime_features(df)
    df = add_trip_features(df)
    df = df.drop(columns=["requested_at"], errors="ignore")
    return df


# =========================================================
# OUTLIER REMOVAL (PAIRWISE)
# =========================================================
def remove_pairwise_outliers(
    X: pd.DataFrame,
    y: pd.Series,
    lower_pct: float,
    upper_pct: float,
    min_count: int,
) -> tuple[pd.DataFrame, pd.Series]:
    df = X.copy()
    df["y"] = y.values

    group_sizes = df.groupby(["pickup_zone", "dropoff_zone"]).size()
    valid_pairs = group_sizes[group_sizes >= min_count].index

    df["pair"] = list(zip(df["pickup_zone"], df["dropoff_zone"]))
    df["pair_valid"] = df["pair"].isin(valid_pairs)
    df["keep"] = True

    valid_df = df[df["pair_valid"]].copy()

    if len(valid_df) > 0:
        g = valid_df.groupby(["pickup_zone", "dropoff_zone"])["y"]

        lower = g.transform(lambda x: x.quantile(lower_pct))
        upper = g.transform(lambda x: x.quantile(1 - upper_pct))

        valid_df["keep"] = (valid_df["y"] >= lower) & (valid_df["y"] <= upper)

        df.loc[valid_df.index, "keep"] = valid_df["keep"]

    df_clean = df[df["keep"]].drop(columns=["y", "pair", "pair_valid", "keep"])
    y_clean = y.loc[df_clean.index]

    return df_clean, y_clean


def main() -> None:
    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    dev_df = pd.read_parquet(DATA_DIR / "dev.parquet")

    y_train = train_df[TARGET]
    X_train = preprocess(train_df.drop(columns=[TARGET]))[FEATURES]

    if REMOVE_OUTLIERS:
        before = len(X_train)

        X_train, y_train = remove_pairwise_outliers(
            X_train,
            y_train,
            LOWER_PCT,
            UPPER_PCT,
            MIN_PAIR_COUNT,
        )

        after = len(X_train)
        print(f"Outlier removal: {before - after} rows removed ({(before - after)/before:.2%})")

    category_levels = {
        "pickup_zone": X_train["pickup_zone"].cat.categories.astype(ZONE_DTYPE).tolist(),
        "dropoff_zone": X_train["dropoff_zone"].cat.categories.astype(ZONE_DTYPE).tolist(),
    }

    feature_columns = X_train.columns.tolist()

    y_val = dev_df[TARGET]
    X_val = preprocess(dev_df.drop(columns=[TARGET]))[FEATURES]

    model = XGBRegressor(
        objective="reg:absoluteerror",
        n_estimators=2000,
        learning_rate=0.05,
        n_jobs=-1,
        random_state=42,
        eval_metric="mae",
        early_stopping_rounds=30,
        enable_categorical=True,
        device="cuda",
    )

    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=True)

    preds = model.predict(X_val)
    print("MAE:", mean_absolute_error(y_val, preds))

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    with open(FEATURES_PATH, "wb") as f:
        pickle.dump(feature_columns, f)

    with open(CATEGORY_PATH, "wb") as f:
        pickle.dump(category_levels, f)

    print(f"Saved everything to {Path(__file__).parent}")


if __name__ == "__main__":
    main()
