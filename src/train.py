import os
import sys
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.dirname(__file__))

from data_loader import load_train
from preprocessing import preprocess_dataframe
from feature_engineering import build_vectorizer, fit_transform
from model import build_logistic_regression
from evaluate import classification_report_df, print_report


def train(
    train_path: str = "data/train_data.txt",
    model_dir: str = "models/",
    val_size: float = 0.1,
    random_state: int = 42,
    C: float = 5.0,
    max_features: int = 50000,
):
    os.makedirs(model_dir, exist_ok=True)

    # 1. Load
    print("\n=== Step 1: Loading data ===")
    df = load_train(train_path)

    # 2. Preprocess
    print("\n=== Step 2: Preprocessing ===")
    df = preprocess_dataframe(df)

    # 3. Encode labels
    print("\n=== Step 3: Encoding labels ===")
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["genre"])
    joblib.dump(le, os.path.join(model_dir, "label_encoder.pkl"))

    # 4. Features
    print("\n=== Step 4: TF-IDF ===")
    vectorizer = build_vectorizer(max_features=max_features)

    X_train, X_val, y_train, y_val = train_test_split(
        df["clean_description"],
        df["label"],
        test_size=val_size,
        stratify=df["label"],
        random_state=random_state,
    )

    X_train_tfidf = fit_transform(vectorizer, X_train)
    X_val_tfidf = vectorizer.transform(X_val)

    joblib.dump(vectorizer, os.path.join(model_dir, "tfidf_vectorizer.pkl"))

    # 5. Train
    print("\n=== Step 5: Training ===")
    model = build_logistic_regression(C=C)
    model.fit(X_train_tfidf, y_train)

    joblib.dump(model, os.path.join(model_dir, "genre_classifier.pkl"))

    # 6. Evaluate
    print("\n=== Step 6: Evaluation ===")
    y_pred = model.predict(X_val_tfidf)
    report = classification_report_df(y_val, y_pred, le)
    print_report(report)

    print("\n✅ Training complete")
    return model, vectorizer, le


if __name__ == "__main__":
    train()
