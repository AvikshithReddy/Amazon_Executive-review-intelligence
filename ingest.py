import argparse
import hashlib
from pathlib import Path

import pandas as pd

try:
    from datasets import load_dataset
except Exception:
    load_dataset = None

DEFAULT_DATA_PATH = Path("data/all_beauty.parquet")
OUTPUT_PATH = Path("data/clean_reviews.parquet")


def _hash_review(asin: str, user_id: str, timestamp: str) -> str:
    raw = f"{asin}|{user_id}|{timestamp}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]


def load_reviews(data_path: Path) -> pd.DataFrame:
    if data_path.exists():
        return pd.read_parquet(data_path)

    if load_dataset is None:
        raise RuntimeError("datasets is not installed. Install requirements first.")

    ds = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        "raw_review_All_Beauty",
        split="full",
    )
    return ds.to_pandas()


def clean_reviews(df: pd.DataFrame, min_words: int = 50) -> pd.DataFrame:
    df = df.copy()

    df["title"] = df["title"].fillna("")
    df["text"] = df["text"].fillna("")
    df["review_text"] = (df["title"].str.strip() + " " + df["text"].str.strip()).str.strip()

    df["word_count"] = df["review_text"].str.split().apply(len)
    df = df[df["word_count"] > min_words]

    df["rating"] = df["rating"].astype(float)
    df["helpful_vote"] = df["helpful_vote"].fillna(0).astype(int)
    df["verified_purchase"] = df["verified_purchase"].fillna(False).astype(bool)

    df["review_id"] = [
        _hash_review(str(a), str(u), str(t))
        for a, u, t in zip(df["asin"], df["user_id"], df["timestamp"])
    ]

    df["date"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True, errors="coerce")

    cols = [
        "review_id",
        "asin",
        "parent_asin",
        "user_id",
        "rating",
        "helpful_vote",
        "verified_purchase",
        "timestamp",
        "date",
        "title",
        "text",
        "review_text",
        "word_count",
    ]
    return df[cols]


def main():
    parser = argparse.ArgumentParser(description="Ingest and clean Amazon All_Beauty reviews")
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--min-words", type=int, default=50)
    parser.add_argument("--output", default=str(OUTPUT_PATH))
    args = parser.parse_args()

    data_path = Path(args.data_path)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_reviews(data_path)
    clean_df = clean_reviews(df, min_words=args.min_words)
    clean_df.to_parquet(output_path, index=False)

    print(f"Saved {len(clean_df):,} cleaned reviews to {output_path}")


if __name__ == "__main__":
    main()
