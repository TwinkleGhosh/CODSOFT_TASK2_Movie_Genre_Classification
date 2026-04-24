"""
model.py
--------
Defines and persists the classification model.

Model choice: Logistic Regression (with optional Naive Bayes fallback)
  - Logistic Regression is the gold-standard TF-IDF classifier.
  - Handles multi-class natively via one-vs-rest.
  - Fast training: ~54k samples trains in seconds.
  - Regularisation (C) prevents overfitting on rare genres.

A LinearSVC alternative is also provided — often slightly more accurate
but does not return probability estimates.
"""

import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB


from sklearn.linear_model import LogisticRegression


def build_logistic_regression(C=10.0):
    return LogisticRegression(C=C, max_iter=1000, class_weight="balanced", n_jobs=-1)


def build_linear_svc(C: float = 0.5):
    """LinearSVC — faster alternative, no predict_proba support."""
    return LinearSVC(C=C, max_iter=2000)


def build_naive_bayes(alpha: float = 0.1):
    """Multinomial Naive Bayes — extremely fast, good for baseline."""
    return MultinomialNB(alpha=alpha)


def save_model(model, path: str = "models/genre_classifier.pkl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"[model] Model saved → {path}")


def load_model(path: str = "models/genre_classifier.pkl"):
    model = joblib.load(path)
    print(f"[model] Model loaded from {path}")
    return model
