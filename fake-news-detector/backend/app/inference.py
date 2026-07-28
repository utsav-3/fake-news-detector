import threading
from dataclasses import dataclass
from pathlib import Path

import joblib

from .preprocessing import preprocess

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

REQUIRED_ARTIFACTS = [
    "tfidf_vectorizer.joblib",
    "count_vectorizer.joblib",
    "logistic_regression.joblib",
    "naive_bayes.joblib",
]


class ModelNotTrainedError(RuntimeError):
    pass


@dataclass
class Prediction:
    verdict: str
    confidence: float
    lr_score: float
    nb_score: float
    reason: str


_cache: dict = {}
_cache_lock = threading.Lock()


def _load():
    global _cache

    # Fast path: another thread already finished loading.
    if _cache:
        return _cache

    with _cache_lock:
        # Re-check inside the lock in case we raced another thread here.
        if _cache:
            return _cache

        missing = [name for name in REQUIRED_ARTIFACTS if not (MODEL_DIR / name).exists()]
        if missing:
            raise ModelNotTrainedError(
                f"Missing model artifacts {missing} in {MODEL_DIR}. Run scripts/train.py first."
            )

        # NOTE: joblib.load unpickles these files. Only ever load artifacts
        # produced locally by scripts/train.py — never load one from an
        # untrusted source, since unpickling can execute arbitrary code.
        loaded = {
            "tfidf": joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib"),
            "count": joblib.load(MODEL_DIR / "count_vectorizer.joblib"),
            "lr": joblib.load(MODEL_DIR / "logistic_regression.joblib"),
            "nb": joblib.load(MODEL_DIR / "naive_bayes.joblib"),
        }
        # Single dict-name rebind is atomic under the GIL, so concurrent
        # readers outside the lock never observe a partially-populated cache.
        _cache = loaded
        return _cache


def predict(title: str, author: str = "") -> Prediction:
    models = _load()
    processed = preprocess(f"{title} {author}".strip())

    tfidf_vec = models["tfidf"].transform([processed])
    count_vec = models["count"].transform([processed])

    lr_proba = models["lr"].predict_proba(tfidf_vec)[0]
    nb_proba = models["nb"].predict_proba(count_vec)[0]

    # label 1 = fake, label 0 = real (see scripts/train.py)
    avg_fake_proba = (lr_proba[1] + nb_proba[1]) / 2
    is_fake = avg_fake_proba >= 0.5
    label_idx = 1 if is_fake else 0

    confidence = avg_fake_proba if is_fake else 1 - avg_fake_proba
    lr_score = lr_proba[label_idx]
    nb_score = nb_proba[label_idx]

    if is_fake:
        verdict = "Likely Fake"
        reason = (
            "Sensational phrasing and term patterns in the headline matched signals "
            "the models learned from the fake-news training examples."
        )
    else:
        verdict = "Likely Real"
        reason = (
            "Neutral tone and term patterns align more closely with the real-news "
            "training examples."
        )

    return Prediction(
        verdict=verdict,
        confidence=round(confidence * 100, 1),
        lr_score=round(lr_score * 100, 1),
        nb_score=round(nb_score * 100, 1),
        reason=reason,
    )
