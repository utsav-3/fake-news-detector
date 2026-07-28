"""Download the Fake and Real News dataset from Kaggle.

Requires a Kaggle API token at ~/.kaggle/kaggle.json.
See: https://www.kaggle.com/docs/api
"""
from pathlib import Path

import kaggle

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATASET = "clmentbisaillon/fake-and-real-news-dataset"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(DATASET, path=str(DATA_DIR), unzip=True)
    print(f"Downloaded dataset to {DATA_DIR}")


if __name__ == "__main__":
    main()
