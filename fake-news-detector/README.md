# Fake News Detector

Classifies a news headline (+ optional author) as **Real** or **Fake**, combining a
Flask REST API with scikit-learn text classifiers and a lightweight web UI.

## Architecture

```
frontend/  →  fetch(POST /api/analyze)  →  backend/  →  trained models
```

- **`frontend/`** — a single-page UI (Claude Design preview) that collects a
  headline/author and calls the backend API for a live prediction.
- **`backend/`** — a Flask API that preprocesses the input (clean → tokenize →
  POS-aware lemmatize), vectorizes it two ways (TF-IDF and Bag-of-Words), and
  runs it through two trained classifiers (Logistic Regression and Naive Bayes).

## Layout

```
fake-news-detector/
├── frontend/
│   ├── fake-news-detector.dc.html   UI: form + result display
│   └── support.js                    Claude Design component runtime
└── backend/
    ├── app/
    │   ├── __init__.py                Flask app factory (CORS, NLTK startup check)
    │   ├── routes.py                  GET /api/health, POST /api/analyze
    │   ├── preprocessing.py           text cleaning, tokenization, lemmatization
    │   └── inference.py               loads trained models, runs predictions
    ├── scripts/
    │   ├── download_data.py           pulls the Kaggle Fake/Real News dataset
    │   └── train.py                   trains + saves the vectorizers/models
    ├── tests/                         pytest suite
    ├── data/                          dataset CSVs (gitignored, generated)
    ├── models/                        trained .joblib artifacts (gitignored, generated)
    ├── requirements.txt / requirements-dev.txt
    ├── run.py                         dev server entrypoint
    └── README.md                      full backend setup instructions
```

## Quick start

```bash
cd backend
python -m venv .venv
.venv/Scripts/activate        # .venv/bin/activate on macOS/Linux
pip install -r requirements-dev.txt

python scripts/download_data.py   # requires ~/.kaggle/kaggle.json
python scripts/train.py
python run.py                     # serves http://localhost:5000
```

Then open `frontend/fake-news-detector.dc.html` in a browser and try a headline.
Full setup details (including how to get a Kaggle API token) are in
[`backend/README.md`](backend/README.md).

## Model performance

Trained on the Kaggle [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
(~44.9k articles):

| Model | Accuracy | F1 |
|---|---|---|
| Logistic Regression (TF-IDF) | 94.3% | 0.945 |
| Naive Bayes (Bag-of-Words) | 93.9% | 0.942 |

## Known limitation

The dataset has no `author` column, so training only uses each article's
title. The API still accepts `author` for parity with the UI, but it won't
meaningfully change predictions since the models never saw author text
during training.
