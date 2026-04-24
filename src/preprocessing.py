"""
preprocessing.py
----------------
Cleans raw movie description text before feature extraction.
Steps applied:
  1. Lowercase
  2. Remove HTML tags
  3. Remove special characters / punctuation
  4. Tokenise
  5. Remove stopwords
  6. Lemmatise

Call `clean_text(text)` for a single string.
Call `preprocess_dataframe(df)` to add a 'clean_description' column.
"""

import re
import nltk

# Download required NLTK resources (safe to call multiple times)
for pkg in ["stopwords", "wordnet", "punkt", "punkt_tab"]:
    nltk.download(pkg, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """Full cleaning pipeline for a single description string."""
    if not isinstance(text, str):
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Strip HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # 3. Keep only alphabetic characters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)

    # 4. Tokenise
    tokens = word_tokenize(text)

    # 5. Remove stopwords and single-character tokens
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]

    # 6. Lemmatise
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]

    return " ".join(tokens)


def preprocess_dataframe(df, text_col: str = "description"):
    """
    Add a 'clean_description' column to the DataFrame.
    Leaves the original column untouched.
    """
    import pandas as pd
    from tqdm import tqdm

    tqdm.pandas(desc="Cleaning text")

    df = df.copy()
    df["clean_description"] = df[text_col].progress_apply(clean_text)
    return df


if __name__ == "__main__":
    sample = (
        "A young girl discovers a magical world hidden beneath her town. "
        "She embarks on a thrilling adventure full of dragons, sorcerers, and mystery!"
    )
    print("Original:", sample)
    print("Cleaned :", clean_text(sample))
