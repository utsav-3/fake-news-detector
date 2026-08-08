# Fake News Detector

Classifies a news headline (+ optional author) as Real or Fake, combining a Flask REST API with scikit-learn text classifiers and a lightweight web UI.

## Architecture

frontend/ -> fetch(POST /api/analyze) -> backend/ -> trained models

- frontend/ - a single-page UI that collects a headline/author and calls the backend API for a live prediction.
- backend/ - a Flask API that preprocesses the input (clean, tokenize, POS-aware lemmatize), vectorizes it two ways (TF-IDF and Bag-of-Words), and runs it through two trained classifiers (Logistic Regression and Naive Bayes).

## Layout

- fake-news-detector/
  - frontend/
      - fake-news-detector.dc.html (UI: form + result display)
          - support.js (UI component runtime)
            - backend/
                - app/ (init, routes, preprocessing, inference)
                    - scripts/ (download_data.py, train.py)
                        - tests/ (pytest suite)
                            - data/ (dataset CSVs, gitignored, generated)
                                - models/ (trained .joblib artifacts, gitignored, generated)
                                    - requirements.txt / requirements-dev.txt
                                        - run.py (dev server entrypoint)

                                        ## Quick start

                                        cd fake-news-detector/backend
                                        python -m venv .venv
                                        .venv/Scripts/activate (or .venv/bin/activate on macOS/Linux)
                                        pip install -r requirements-dev.txt

                                        python scripts/download_data.py (requires a Kaggle API token)
                                        python scripts/train.py
                                        python run.py (serves http://localhost:5000)

                                        Then open fake-news-detector/frontend/fake-news-detector.dc.html in a browser and try a headline. Full setup details are in fake-news-detector/backend/README.md.

                                        ## Model performance

                                        Trained on the Kaggle Fake and Real News Dataset (about 44.9k articles):

                                        | Model | Accuracy | F1 |
                                        |---|---|---|
                                        | Logistic Regression (TF-IDF) | 94.3% | 0.945 |
                                        | Naive Bayes (Bag-of-Words) | 93.9% | 0.942 |

                                        ## Known limitation

                                        The dataset has no author column, so training only uses each article's title. The API still accepts author for parity with the UI, but it will not meaningfully change predictions since the models never saw author text during training.
                                        
