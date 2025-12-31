"""
01_build_features.py

Turns the time series into a supervised ML dataset for XGBoost.
Creates lag/rolling/calendar features and saves train/val/test CSVs.

Input:
- data/processed/pjm_load_hourly_processed.csv  (columns: ds, y)

Outputs:
- data/processed/train_features.csv
- data/processed/val_features.csv
- data/processed/test_features.csv
"""

from pathlib import Path
import pandas as pd


IN_FILE = Path("data/processed/pjm_load_hourly_processed.csv")
OUT_DIR = Path("data/processed")

TRAIN_OUT = OUT_DIR / "train_features.csv"
VAL_OUT = OUT_DIR / "val_features.csv"
TEST_OUT = OUT_DIR / "test_features.csv"


def time_split(df: pd.DataFrame, train_ratio=0.7, val_ratio=0.15):
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()
    return train, val, test


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values("ds").reset_index(drop=True)

    # Calendar features
    df["hour"] = df["ds"].dt.hour
    df["dayofweek"] = df["ds"].dt.dayofweek
    df["month"] = df["ds"].dt.month
    df["day"] = df["ds"].dt.day

    # Lags (strong baseline features)
    lag_hours = [1, 2, 3, 24, 48, 72, 168]  # 168 = 7 days
    for lag in lag_hours:
        df[f"lag_{lag}"] = df["y"].shift(lag)

    # Rolling features (computed from past values only)
    # shift(1) ensures we don't leak current target into features
    df["roll_mean_24"] = df["y"].shift(1).rolling(24).mean()
    df["roll_std_24"] = df["y"].shift(1).rolling(24).std()

    df["roll_mean_168"] = df["y"].shift(1).rolling(168).mean()
    df["roll_std_168"] = df["y"].shift(1).rolling(168).std()

    # Drop rows with NaNs created by lags/rolling
    df = df.dropna().reset_index(drop=True)
    return df


def main():
    if not IN_FILE.exists():
        raise FileNotFoundError("Processed dataset not found. Run src/data/02_make_dataset.py first.")

    df = pd.read_csv(IN_FILE, parse_dates=["ds"])

    feat_df = build_features(df)

    train, val, test = time_split(feat_df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_OUT, index=False)
    val.to_csv(VAL_OUT, index=False)
    test.to_csv(TEST_OUT, index=False)

    print(f"[SUCCESS] Saved: {TRAIN_OUT} ({len(train):,} rows)")
    print(f"[SUCCESS] Saved: {VAL_OUT} ({len(val):,} rows)")
    print(f"[SUCCESS] Saved: {TEST_OUT} ({len(test):,} rows)")
    print(f"[INFO] Feature columns: {len(feat_df.columns) - 2} (excluding ds,y)")


if __name__ == "__main__":
    main()
