"""
feature_engineering.py
-----------------------
Converts cleaned text into numerical feature matrices using TF-IDF.

Why TF-IDF?
  - Fast and memory-efficient for large corpora (~54k samples).
  - Strong baseline for multi-class text classification.
  - No GPU required.

Key parameters (tunable):
  - max_features : vocabulary size cap (50 000 keeps top words)
  - ngram_range  : (1,2) captures unigrams + bigrams
  - sublinear_tf : applies log(1 + tf) to dampen high-frequency terms
"""

import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer


from sklearn.feature_extraction.text import TfidfVectorizer


def build_vectorizer(max_features=100000):
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        stop_words="english",
        min_df=2,  # remove rare noise
        max_df=0.9,  # remove overly common words
        sublinear_tf=True,  # improves performance
    )


def fit_transform(vectorizer: TfidfVectorizer, texts):
    """Fit the vectorizer on training texts and return the sparse matrix."""
    X = vectorizer.fit_transform(texts)
    print(f"[feature_engineering] Vocabulary size : {len(vectorizer.vocabulary_):,}")
    print(f"[feature_engineering] Feature matrix  : {X.shape}")
    return X


def transform(vectorizer: TfidfVectorizer, texts):
    """Transform new texts using an already-fitted vectorizer."""
    return vectorizer.transform(texts)


def save_vectorizer(
    vectorizer: TfidfVectorizer, path: str = "models/tfidf_vectorizer.pkl"
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(vectorizer, path)
    print(f"[feature_engineering] Vectorizer saved → {path}")


def load_vectorizer(path: str = "models/tfidf_vectorizer.pkl") -> TfidfVectorizer:
    vectorizer = joblib.load(path)
    print(f"[feature_engineering] Vectorizer loaded from {path}")
    return vectorizer
