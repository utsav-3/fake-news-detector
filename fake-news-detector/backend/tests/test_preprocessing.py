from app.preprocessing import clean_text, preprocess


def test_clean_text_lowercases_and_strips_punctuation():
    assert clean_text("Shocking! Scientists Find CURE.") == "shocking scientists find cure"


def test_clean_text_removes_urls_and_numbers():
    assert clean_text("Visit http://example.com now, 2024!") == "visit now"


def test_preprocess_removes_stopwords_and_lemmatizes():
    result = preprocess("The scientists are running experiments").split()
    assert "the" not in result
    assert "are" not in result
    assert "scientist" in result
    assert "run" in result
