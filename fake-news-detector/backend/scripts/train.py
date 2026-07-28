"""Train the Logistic Regression and Naive Bayes fake-news classifiers.

Expects data/Fake.csv and data/True.csv (run scripts/download_data.py first).
Saves fitted vectorizers and models to models/.

Note: the Kaggle dataset has no author column, so training only uses each
article's title. Author is still accepted at inference time for parity with
the UI, but since the models never saw author text during training it won't
move the prediction much.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.preprocessing import preprocess  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def load_dataset() -> pd.DataFrame:
    fake_path = DATA_DIR / "Fake.csv"
    real_path = DATA_DIR / "True.csv"
    if not fake_path.exists() or not real_path.exists():
        raise FileNotFoundError(
            f"Expected {fake_path} and {real_path}. Run scripts/download_data.py first."
        )

    fake = pd.read_csv(fake_path)
    real = pd.read_csv(real_path)
    fake["label"] = 1  # fake
    real["label"] = 0  # real

    df = pd.concat([fake, real], ignore_index=True)
    df = df.dropna(subset=["title"])
    return df[["title", "label"]].rename(columns={"title": "text_input"})


def main() -> None:
    print("Loading dataset...")
    df = load_dataset()

    print(f"Preprocessing {len(df)} rows...")
    df["processed"] = df["text_input"].apply(preprocess)

    x_train, x_test, y_train, y_test = train_test_split(
        df["processed"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    print("Fitting vectorizers...")
    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    count = CountVectorizer(max_features=20000, ngram_range=(1, 2))

    x_train_tfidf = tfidf.fit_transform(x_train)
    x_test_tfidf = tfidf.transform(x_test)
    x_train_count = count.fit_transform(x_train)
    x_test_count = count.transform(x_test)

    print("Training Logistic Regression (TF-IDF features)...")
    lr = LogisticRegression(max_iter=1000)
    lr.fit(x_train_tfidf, y_train)
    lr_preds = lr.predict(x_test_tfidf)
    print(f"  accuracy={accuracy_score(y_test, lr_preds):.3f} f1={f1_score(y_test, lr_preds):.3f}")

    print("Training Naive Bayes (Bag-of-Words features)...")
    nb = MultinomialNB()
    nb.fit(x_train_count, y_train)
    nb_preds = nb.predict(x_test_count)
    print(f"  accuracy={accuracy_score(y_test, nb_preds):.3f} f1={f1_score(y_test, nb_preds):.3f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(tfidf, MODEL_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(count, MODEL_DIR / "count_vectorizer.joblib")
    joblib.dump(lr, MODEL_DIR / "logistic_regression.joblib")
    joblib.dump(nb, MODEL_DIR / "naive_bayes.joblib")
    print(f"Saved model artifacts to {MODEL_DIR}")


if __name__ == "__main__":
    main()
