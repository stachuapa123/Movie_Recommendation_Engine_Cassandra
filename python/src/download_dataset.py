"""Download the Kaggle 'Wikipedia Movie Plots' dataset into /data/raw.

Skips the download if the CSV is already there, so you can also drop the file in
./data/raw/ by hand (download it from the Kaggle page in your browser).
"""
import os
import shutil
import sys
from pathlib import Path

DATASET = "jrobischon/wikipedia-movie-plots"
CSV_NAME = "wiki_movie_plots_deduped.csv"
RAW_DIR = Path(os.getenv("RAW_DIR", "/data/raw"))
CSV_PATH = RAW_DIR / CSV_NAME


def _drop_empty_env(*names: str) -> None:
    # docker compose passes empty strings for unset vars; kagglehub would treat
    # them as (invalid) credentials, so remove them.
    for name in names:
        if not os.environ.get(name):
            os.environ.pop(name, None)


def download() -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if CSV_PATH.exists():
        print(f"[download] Found {CSV_PATH}, skipping download.")
        return CSV_PATH

    _drop_empty_env("KAGGLE_USERNAME", "KAGGLE_KEY")
    import kagglehub  # imported after env cleanup

    print(f"[download] Downloading Kaggle dataset '{DATASET}' ...")
    try:
        path = Path(kagglehub.dataset_download(DATASET))
    except Exception as exc:  # noqa: BLE001
        print(
            "\n[download] Download failed:\n"
            f"  {exc}\n\n"
            "Fix it with one of these:\n"
            "  1) Put KAGGLE_USERNAME and KAGGLE_KEY in .env\n"
            "     (kaggle.com -> Settings -> API -> Create New Token), or\n"
            f"  2) Download the CSV from https://www.kaggle.com/datasets/{DATASET}\n"
            f"     and save it as ./data/raw/{CSV_NAME}\n",
            file=sys.stderr,
        )
        raise SystemExit(1)

    matches = list(path.rglob(CSV_NAME)) or list(path.rglob("*.csv"))
    if not matches:
        raise SystemExit(f"[download] No CSV found in {path}")
    shutil.copy2(matches[0], CSV_PATH)
    print(f"[download] Saved {CSV_PATH} ({CSV_PATH.stat().st_size / 1e6:.1f} MB)")
    return CSV_PATH


if __name__ == "__main__":
    download()
