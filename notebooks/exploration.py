"""
notebooks/exploration.py
------------------------
Exploratory Data Analysis (EDA) for the Movie Genre Classification dataset.
Run this script to generate charts saved in outputs/.

Insights generated:
  1. Genre distribution bar chart
  2. Description length distribution
  3. Top TF-IDF keywords per genre (top 5 genres)
"""

import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

from data_loader import load_train
from preprocessing import preprocess_dataframe

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading & preprocessing training data …")
df = load_train("data/train_data.txt")
df = preprocess_dataframe(df)
df["desc_length"] = df["description"].apply(lambda x: len(x.split()))

# ── 1. Genre distribution ────────────────────────────────────────────────────
genre_counts = df["genre"].value_counts()
fig, ax = plt.subplots(figsize=(14, 6))
genre_counts.plot(kind="bar", ax=ax, color="steelblue", edgecolor="white")
ax.set_title("Movie Genre Distribution", fontsize=14)
ax.set_xlabel("Genre")
ax.set_ylabel("Number of Movies")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
path = os.path.join(OUTPUT_DIR, "genre_distribution.png")
plt.savefig(path, dpi=150)
plt.close()
print(f"Saved → {path}")

# ── 2. Description length ────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(df["desc_length"], bins=60, color="teal", edgecolor="white")
ax.set_title("Description Length Distribution (word count)", fontsize=14)
ax.set_xlabel("Words in description")
ax.set_ylabel("Frequency")
plt.tight_layout()
path = os.path.join(OUTPUT_DIR, "desc_length_distribution.png")
plt.savefig(path, dpi=150)
plt.close()
print(f"Saved → {path}")

# ── 3. Top TF-IDF keywords per genre ─────────────────────────────────────────
TOP_GENRES = genre_counts.head(5).index.tolist()
fig, axes = plt.subplots(1, len(TOP_GENRES), figsize=(18, 5), sharey=False)

for ax, genre in zip(axes, TOP_GENRES):
    corpus = df[df["genre"] == genre]["clean_description"].tolist()
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 1))
    tfidf.fit_transform(corpus)
    scores = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_))
    top_words = sorted(scores, key=scores.get)[:15]  # lowest IDF = most genre-specific
    top_scores = [scores[w] for w in top_words]
    ax.barh(top_words, top_scores, color="coral")
    ax.set_title(genre.capitalize(), fontsize=11)
    ax.set_xlabel("IDF score")
    ax.invert_xaxis()

plt.suptitle("Top Genre-Specific Words (TF-IDF, top 5 genres)", fontsize=13)
plt.tight_layout()
path = os.path.join(OUTPUT_DIR, "top_keywords_per_genre.png")
plt.savefig(path, dpi=150)
plt.close()
print(f"Saved → {path}")

print("\nEDA complete. Check the outputs/ directory for charts.")
print(df.describe(include="all"))
