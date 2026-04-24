import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB


def build_logistic_regression(C: float = 5.0, max_iter: int = 1000):

    return LogisticRegression(
        C=C,
        solver="saga",
        multi_class="multinomial",
        max_iter=max_iter,
        n_jobs=-1,
        verbose=0,
    )


def build_linear_svc(C: float = 0.5):
    return LinearSVC(C=C, max_iter=2000)


def build_naive_bayes(alpha: float = 0.1):
    return MultinomialNB(alpha=alpha)


def save_model(model, path: str = "models/genre_classifier.pkl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"[model] Model saved → {path}")


def load_model(path: str = "models/genre_classifier.pkl"):
    model = joblib.load(path)
    print(f"[model] Model loaded from {path}")
    return model
