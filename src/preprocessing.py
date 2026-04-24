import re
import nltk

for pkg in ["stopwords", "wordnet", "punkt", "punkt_tab"]:
    nltk.download(pkg, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.lower()

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(r"[^a-z\s]", " ", text)

    tokens = word_tokenize(text)

    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]

    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]

    return " ".join(tokens)


def preprocess_dataframe(df, text_col: str = "description"):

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
