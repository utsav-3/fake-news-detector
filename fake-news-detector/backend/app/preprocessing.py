import re
import string
from functools import lru_cache

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

_NLTK_RESOURCES = {
    "tokenizers/punkt_tab": "punkt_tab",
    "taggers/averaged_perceptron_tagger_eng": "averaged_perceptron_tagger_eng",
    "corpora/stopwords": "stopwords",
    "corpora/wordnet": "wordnet",
    "corpora/omw-1.4": "omw-1.4",
}

_LEMMATIZER = WordNetLemmatizer()
_nltk_ready = False


def ensure_nltk_data() -> None:
    global _nltk_ready
    if _nltk_ready:
        return
    for path, package in _NLTK_RESOURCES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)
    _nltk_ready = True


@lru_cache(maxsize=1)
def _stopwords() -> set:
    return set(stopwords.words("english"))


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\d+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list:
    return word_tokenize(text)


def _wordnet_pos(tag: str) -> str:
    return {"J": wordnet.ADJ, "V": wordnet.VERB, "N": wordnet.NOUN, "R": wordnet.ADV}.get(
        tag[0], wordnet.NOUN
    )


def lemmatize(tokens: list) -> list:
    # Tag the full sequence first — the tagger needs neighboring words (e.g. "are")
    # to disambiguate a token's POS; tagging after stopword removal loses that context.
    stop = _stopwords()
    tagged = nltk.pos_tag(tokens)
    return [
        _LEMMATIZER.lemmatize(word, _wordnet_pos(tag))
        for word, tag in tagged
        if word.isalpha() and word not in stop and len(word) > 1
    ]


def preprocess(text: str) -> str:
    """Clean -> tokenize -> POS-aware lemmatize a raw headline/author string."""
    ensure_nltk_data()
    tokens = tokenize(clean_text(text))
    return " ".join(lemmatize(tokens))
