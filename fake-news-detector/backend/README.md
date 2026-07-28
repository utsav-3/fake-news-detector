# Fake News Detector — Backend

Flask REST API that classifies a news headline (+ optional author) as **Real**
or **Fake**, using a TF-IDF-fed Logistic Regression model and a
Bag-of-Words-fed Naive Bayes model trained on the
[Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset).

## Setup

```bash
cd projects/fake-news-detector/backend
python -m venv .venv
.venv/Scripts/activate        # .venv/bin/activate on macOS/Linux
pip install -r requirements-dev.txt
```

## Get the dataset

1. Create a Kaggle account and API token: Kaggle → profile → *Settings* →
   *API* → *Create New Token*. This downloads `kaggle.json`.
2. Place it at `~/.kaggle/kaggle.json` (`C:\Users\<you>\.kaggle\kaggle.json`
   on Windows).
3. Run:

   ```bash
   python scripts/download_data.py
   ```

   This drops `Fake.csv` and `True.csv` into `data/`.

## Train the models

```bash
python scripts/train.py
```

Prints accuracy/F1 for both models and saves the fitted vectorizers + models
to `models/` as `.joblib` files. Re-run any time you want to retrain.

## Run the API

```bash
python run.py
```

Starts the dev server on `http://localhost:5000`.

- `GET /api/health` → `{"status": "ok"}`
- `POST /api/analyze` with JSON `{"title": "...", "author": "..."}` →

  ```json
  {
    "verdict": "Likely Fake",
    "confidence": 87.3,
    "lrScore": 89.1,
    "nbScore": 85.5,
    "reason": "..."
  }
  ```

  Returns `400` if `title` is missing, `503` if the models haven't been
  trained yet (run `scripts/train.py` first).

## Tests

```bash
pytest
```

## Known limitation

The Kaggle dataset has no `author` column, so training only uses each
article's title. The API still accepts `author` for parity with the UI, but
it won't meaningfully change predictions since the models never saw author
text during training.
