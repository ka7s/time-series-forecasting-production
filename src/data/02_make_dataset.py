"""
02_make_dataset.py

Loads raw PJM hourly load data, cleans it, parses timestamps,
and saves a processed CSV ready for feature engineering + modeling.

Output schema:
- ds: datetime (hourly)
- y : target value (load)
"""

from pathlib import Path
import pandas as pd

RAW_FILE = Path("data/raw/pjm_load_hourly.csv")
OUT_FILE = Path("data/processed/pjm_load_hourly_processed.csv")


def make_dataset() -> None:
    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Raw file not found: {RAW_FILE}. Run src/data/01_download_data.py first."
        )

    df = pd.read_csv(RAW_FILE)

    # The dataset usually has columns like: "Datetime", "PJM_Load_MW" (may vary slightly)
    # We'll detect them robustly:
    cols = [c.lower() for c in df.columns]

    # Find datetime column
    dt_col = None
    for c in df.columns:
        if c.lower() in ("datetime", "date", "timestamp"):
            dt_col = c
            break
    if dt_col is None:
        # fallback: pick the first column if it looks like datetime
        dt_col = df.columns[0]

    # Find target column (load)
    y_col = None
    for c in df.columns:
        if "mw" in c.lower() or "load" in c.lower():
            y_col = c
            break
    if y_col is None:
        # fallback: pick second column
        y_col = df.columns[1]

    df = df[[dt_col, y_col]].copy()
    df.rename(columns={dt_col: "ds", y_col: "y"}, inplace=True)

    # Parse time + sort
    df["ds"] = pd.to_datetime(df["ds"], errors="coerce", utc=False)
    df = df.dropna(subset=["ds", "y"])
    df = df.sort_values("ds").reset_index(drop=True)

    # Ensure numeric target
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["y"]).reset_index(drop=True)

    # Save
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False)

    # Summary (useful for debugging + HR)
    print(f"[SUCCESS] Saved processed dataset: {OUT_FILE}")
    print(f"[INFO] Rows: {len(df):,}")
    print(f"[INFO] Date range: {df['ds'].min()}  ->  {df['ds'].max()}")
    print(f"[INFO] Columns: {list(df.columns)}")


if __name__ == "__main__":
    make_dataset()
