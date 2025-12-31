"""
01_download_data.py

Downloads an hourly electricity demand dataset (PJM)
and saves it into data/raw/.

Safe to re-run.
"""

from pathlib import Path
import requests


DATA_URL = "https://raw.githubusercontent.com/panambY/Hourly_Energy_Consumption/master/data/PJM_Load_hourly.csv"

RAW_DIR = Path("data/raw")
OUTPUT_FILE = RAW_DIR / "pjm_load_hourly.csv"


def download_data() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_FILE.exists():
        print(f"[INFO] Dataset already exists: {OUTPUT_FILE}")
        return

    print("[INFO] Downloading dataset...")
    r = requests.get(DATA_URL, timeout=60)
    r.raise_for_status()

    OUTPUT_FILE.write_bytes(r.content)
    print(f"[SUCCESS] Dataset saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    download_data()
