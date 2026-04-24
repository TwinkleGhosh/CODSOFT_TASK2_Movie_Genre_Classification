"""
evaluate.py
-----------
Evaluation utilities:
  - classification_report_df  : per-genre precision / recall / F1
  - print_report              : pretty console table
  - evaluate_on_test          : loads test set + ground truth and scores
  - plot_confusion_matrix     : saves a heatmap PNG to outputs/

Run standalone to score on the test set (requires trained artefacts):
    python src/evaluate.py
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # non-interactive backend for servers
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
)

sys.path.insert(0, os.path.dirname(__file__))


def classification_report_df(y_true, y_pred, label_encoder):
    """Return per-class metrics as a sorted DataFrame."""
    report = classification_report(
        y_true,
        y_pred,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )
    df = pd.DataFrame(report).T
    # Keep only per-class rows (drop avg rows)
    df = df[df.index.isin(label_encoder.classes_)]
    df = df.sort_values("f1-score", ascending=False)
    df["support"] = df["support"].astype(int)
    return df


def print_report(report_df: pd.DataFrame):
    acc = (report_df["f1-score"] * report_df["support"]).sum() / report_df[
        "support"
    ].sum()
    print(
        f"\n{'Genre':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}"
    )
    print("-" * 64)
    for genre, row in report_df.iterrows():
        print(
            f"{genre:<20} {row['precision']:>10.3f} {row['recall']:>10.3f} "
            f"{row['f1-score']:>10.3f} {row['support']:>10,}"
        )
    print("-" * 64)
    print(f"{'Weighted avg':<20} {'':>10} {'':>10} {acc:>10.3f}")


def plot_confusion_matrix(y_true, y_pred, label_encoder, output_dir: str = "outputs/"):
    os.makedirs(output_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    classes = label_encoder.classes_

    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(
        cm,
        annot=False,
        fmt="d",
        xticklabels=classes,
        yticklabels=classes,
        cmap="Blues",
        ax=ax,
    )
    ax.set_xlabel("Predicted Genre", fontsize=12)
    ax.set_ylabel("True Genre", fontsize=12)
    ax.set_title("Confusion Matrix – Movie Genre Classification", fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[evaluate] Confusion matrix saved → {path}")


def evaluate_on_test(
    test_path: str = "data/test_data.txt",
    solution_path: str = "data/test_data_solution.txt",
    model_dir: str = "models/",
    output_dir: str = "outputs/",
):
    from data_loader import load_test, load_solution
    from preprocessing import preprocess_dataframe
    from feature_engineering import load_vectorizer

    print("\n=== Evaluating on Test Set ===")

    # Load artefacts
    clf = joblib.load(os.path.join(model_dir, "genre_classifier.pkl"))
    vectorizer = load_vectorizer(os.path.join(model_dir, "tfidf_vectorizer.pkl"))
    le = joblib.load(os.path.join(model_dir, "label_encoder.pkl"))

    # Load & preprocess test data
    test_df = load_test(test_path)
    solution_df = load_solution(solution_path)
    test_df = preprocess_dataframe(test_df)

    X_test = vectorizer.transform(test_df["clean_description"])
    y_pred = clf.predict(X_test)

    # Map solution genres → encoded labels
    y_true = le.transform(solution_df["genre"].str.lower())

    # Report
    acc = accuracy_score(y_true, y_pred)
    print(f"\nTest Accuracy: {acc:.4f} ({acc*100:.2f}%)")

    report = classification_report_df(y_true, y_pred, le)
    print_report(report)
    report.to_csv(os.path.join(output_dir, "test_report.csv"))
    print(f"[evaluate] Per-genre report saved → {output_dir}test_report.csv")

    plot_confusion_matrix(y_true, y_pred, le, output_dir)

    # Save predictions
    os.makedirs(output_dir, exist_ok=True)
    test_df["predicted_genre"] = le.inverse_transform(y_pred)
    test_df[["id", "title", "predicted_genre"]].to_csv(
        os.path.join(output_dir, "predictions.csv"), index=False
    )
    print(f"[evaluate] Predictions saved → {output_dir}predictions.csv")


if __name__ == "__main__":
    evaluate_on_test()
