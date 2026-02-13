import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from engine import ExecutiveReviewIntelligenceSystem


def extract_keyphrases(texts, top_n=6):
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 3), min_df=2)
    X = vec.fit_transform(texts)
    scores = np.asarray(X.mean(axis=0)).ravel()
    terms = np.array(vec.get_feature_names_out())
    top_idx = scores.argsort()[-top_n:][::-1]
    return terms[top_idx].tolist()


def main():
    system = ExecutiveReviewIntelligenceSystem()
    df = system.df.copy()

    # Focus on recent 1-star reviews for trend detection
    max_date = df["date"].max()
    cutoff = max_date - pd.DateOffset(weeks=8)
    recent = df[(df["date"] >= cutoff) & (df["rating"] == 1.0)].copy()

    if recent.empty:
        print("No recent 1-star reviews found in the last 8 weeks.")
        return

    texts = recent["review_text"].tolist()
    embeddings = system.embed_model.get_text_embedding_batch(texts)
    embeddings = np.asarray(embeddings, dtype=float)

    k = min(10, max(2, len(texts) // 50))
    km = KMeans(n_clusters=k, random_state=42, n_init="auto")
    labels = km.fit_predict(embeddings)
    recent["cluster"] = labels
    recent["week"] = recent["date"].dt.to_period("W").dt.to_timestamp()

    counts = recent.groupby(["cluster", "week"]).size().reset_index(name="count")
    latest_weeks = sorted(counts["week"].unique())[-2:]
    if len(latest_weeks) < 2:
        print("Not enough weeks of data for growth calculation.")
        return

    w_prev, w_curr = latest_weeks[0], latest_weeks[1]
    report = []

    for cluster_id in sorted(recent["cluster"].unique()):
        prev_count = counts[(counts["cluster"] == cluster_id) & (counts["week"] == w_prev)]["count"].sum()
        curr_count = counts[(counts["cluster"] == cluster_id) & (counts["week"] == w_curr)]["count"].sum()
        if prev_count == 0:
            continue
        growth = (curr_count - prev_count) / prev_count
        if growth >= 0.2 and curr_count >= 10:
            cluster_texts = recent[recent["cluster"] == cluster_id]["review_text"].tolist()
            phrases = extract_keyphrases(cluster_texts)
            report.append((cluster_id, growth, curr_count, phrases))

    if not report:
        print("No clusters exceeded 20% week-over-week growth.")
        return

    print("Quality Issue Alerts (WoW growth > 20%):")
    for cid, growth, count, phrases in report:
        print(f"- Cluster {cid}: +{growth:.0%} WoW, count={count}, key_phrases={phrases}")


if __name__ == "__main__":
    main()
