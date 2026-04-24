import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


def load_train(path: str = None) -> pd.DataFrame:
    if path is None:
        path = os.path.join(DATA_DIR, "train_data.txt")

    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    records = []
    skipped = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(" ::: ")

            if len(parts) == 4:
                try:
                    record_id = int(parts[0])
                except ValueError:
                    skipped += 1
                    continue

                records.append(
                    {
                        "id": record_id,
                        "title": parts[1].strip(),
                        "genre": parts[2].strip().lower(),
                        "description": parts[3].strip(),
                    }
                )
            else:
                skipped += 1

    df = pd.DataFrame(records)
    print(f"[data_loader] Loaded {len(df):,} rows | Skipped: {skipped}")
    return df


def load_test(path: str = None) -> pd.DataFrame:
    if path is None:
        path = os.path.join(DATA_DIR, "test_data.txt")

    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    records = []
    skipped = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(" ::: ")

            if len(parts) == 3:
                try:
                    record_id = int(parts[0])
                except ValueError:
                    skipped += 1
                    continue

                records.append(
                    {
                        "id": record_id,
                        "title": parts[1].strip(),
                        "description": parts[2].strip(),
                    }
                )
            else:
                skipped += 1

    df = pd.DataFrame(records)
    print(f"[data_loader] Loaded {len(df):,} rows | Skipped: {skipped}")
    return df


def load_solution(path: str = None) -> pd.DataFrame:
    if path is None:
        path = os.path.join(DATA_DIR, "test_data_solution.txt")
    return load_train(path)
