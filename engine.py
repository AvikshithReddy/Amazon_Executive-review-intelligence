import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

try:
    from llama_index.llms.openai import OpenAI
except Exception:
    OpenAI = None

import chromadb

DATA_PATH = Path("data/clean_reviews.parquet")
CHROMA_DIR = Path("data/chroma")
BRAND_MAP_PATH = Path("data/brand_map.csv")

ACTION_TEMPLATES = {
    r"leak|leaking|spill|spillage|broken cap|broken bottle": "Review packaging seal integrity and transit testing; tighten closure specs.",
    r"pump|dispenser|spray nozzle|nozzle": "Audit pump/dispenser quality; review supplier QC and failure rates.",
    r"rash|burn|irritat|allergic": "Investigate formula irritants; update warnings and conduct dermatology testing.",
    r"smell|scent|fragrance|odor": "Evaluate fragrance strength/notes; consider reformulation or clearer scent labeling.",
    r"texture|sticky|greasy|oily|dry": "Adjust formulation for texture/absorption; update usage guidance.",
    r"not as described|misleading|different": "Align product page claims with actual performance; refresh copy and images.",
    r"damaged|expired|old": "Strengthen inbound QC and shelf-life monitoring; audit storage conditions.",
}


@dataclass
class ReviewResult:
    review_id: str
    review_text: str
    rating: float
    helpful_vote: int
    verified_purchase: bool
    asin: str
    parent_asin: str
    date: str
    semantic_score: float
    reliability_score: float


class ExecutiveReviewIntelligenceSystem:
    def __init__(
        self,
        data_path: Path = DATA_PATH,
        chroma_dir: Path = CHROMA_DIR,
        embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model: Optional[str] = None,
    ):
        if load_dotenv:
            load_dotenv()
        self.data_path = data_path
        self.chroma_dir = chroma_dir
        self.embed_model = HuggingFaceEmbedding(model_name=embed_model_name)
        self.llm = self._load_llm(llm_model)
        self.df = self._load_data()
        self.index = self._build_or_load_index()

    def _load_llm(self, model_name: Optional[str]):
        api_key = os.getenv("OPENAI_API_KEY")
        if OpenAI is None or not api_key:
            return None
        model = model_name or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return OpenAI(model=model, temperature=0.2)

    def _load_data(self) -> pd.DataFrame:
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Missing {self.data_path}. Run ingest.py first to create cleaned data."
            )
        df = pd.read_parquet(self.data_path)
        df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
        return df

    def _build_or_load_index(self) -> VectorStoreIndex:
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.chroma_dir))
        collection = client.get_or_create_collection("reviews")
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        if collection.count() > 0:
            return VectorStoreIndex.from_vector_store(
                vector_store=vector_store,
                storage_context=storage_context,
                embed_model=self.embed_model,
            )

        documents = []
        for _, row in self.df.iterrows():
            metadata = {
                "review_id": row["review_id"],
                "rating": float(row["rating"]),
                "helpful_vote": int(row["helpful_vote"]),
                "verified_purchase": bool(row["verified_purchase"]),
                "asin": str(row["asin"]),
                "parent_asin": str(row["parent_asin"]),
                "date": row["date"].isoformat() if pd.notnull(row["date"]) else None,
            }
            documents.append(Document(text=row["review_text"], metadata=metadata))

        return VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            embed_model=self.embed_model,
        )

    def _parse_time_window(self, query: str, default_months: int = 6) -> int:
        m = re.search(r"last\s+(\d+)\s+months", query.lower())
        if m:
            return int(m.group(1))
        return default_months

    def _parse_star_rating(self, query: str, default_rating: int = 1) -> int:
        if re.search(r"\b1[- ]star\b|\bone star\b", query.lower()):
            return 1
        if re.search(r"\b2[- ]star\b|\btwo star\b", query.lower()):
            return 2
        if re.search(r"\b3[- ]star\b|\bthree star\b", query.lower()):
            return 3
        if re.search(r"\b4[- ]star\b|\bfour star\b", query.lower()):
            return 4
        if re.search(r"\b5[- ]star\b|\bfive star\b", query.lower()):
            return 5
        return default_rating

    def _load_brand_map(self) -> Dict[str, List[str]]:
        if not BRAND_MAP_PATH.exists():
            return {}
        df = pd.read_csv(BRAND_MAP_PATH)
        brand_map = {}
        for _, row in df.iterrows():
            brand = str(row["brand"]).strip().lower()
            asin = str(row.get("asin", "")).strip()
            parent_asin = str(row.get("parent_asin", "")).strip()
            brand_map.setdefault(brand, [])
            if asin:
                brand_map[brand].append(asin)
            if parent_asin:
                brand_map[brand].append(parent_asin)
        return brand_map

    def _filter_by_query(self, df: pd.DataFrame, query: str, brand: Optional[str]) -> pd.DataFrame:
        months = self._parse_time_window(query)
        rating = self._parse_star_rating(query)

        max_date = df["date"].max()
        cutoff = max_date - pd.DateOffset(months=months)

        mask = (df["date"] >= cutoff) & (df["rating"] == float(rating))

        if brand:
            brand_map = self._load_brand_map()
            brand_key = brand.strip().lower()
            if brand_key in brand_map:
                allowed = set(brand_map[brand_key])
                mask &= df["parent_asin"].isin(allowed) | df["asin"].isin(allowed)

        return df[mask]

    def _rerank(self, results: List[ReviewResult]) -> List[ReviewResult]:
        if not results:
            return []

        semantic_scores = np.array([r.semantic_score for r in results], dtype=float)
        min_s, max_s = semantic_scores.min(), semantic_scores.max()
        if max_s - min_s > 1e-6:
            semantic_norm = (semantic_scores - min_s) / (max_s - min_s)
        else:
            semantic_norm = np.ones_like(semantic_scores)

        helpful_logs = np.log1p([r.helpful_vote for r in results])
        max_h = helpful_logs.max() if helpful_logs.size else 1.0
        helpful_norm = helpful_logs / max_h if max_h > 0 else np.zeros_like(helpful_logs)

        for i, r in enumerate(results):
            reliability = (semantic_norm[i] * 0.5) + (helpful_norm[i] * 0.3) + (int(r.verified_purchase) * 0.2)
            r.reliability_score = float(reliability)

        return sorted(results, key=lambda x: x.reliability_score, reverse=True)

    def retrieve(self, query: str, brand: Optional[str] = None, top_k: int = 200) -> List[ReviewResult]:
        retriever = self.index.as_retriever(similarity_top_k=top_k)
        nodes = retriever.retrieve(query)

        filtered_df = self._filter_by_query(self.df, query, brand)
        allowed_ids = set(filtered_df["review_id"].tolist())

        results: List[ReviewResult] = []
        for n in nodes:
            meta = n.node.metadata
            review_id = meta.get("review_id")
            if review_id not in allowed_ids:
                continue

            results.append(
                ReviewResult(
                    review_id=review_id,
                    review_text=n.node.text,
                    rating=float(meta.get("rating", 0)),
                    helpful_vote=int(meta.get("helpful_vote", 0)),
                    verified_purchase=bool(meta.get("verified_purchase", False)),
                    asin=str(meta.get("asin", "")),
                    parent_asin=str(meta.get("parent_asin", "")),
                    date=str(meta.get("date", "")),
                    semantic_score=float(n.score or 0.0),
                    reliability_score=0.0,
                )
            )

        return self._rerank(results)

    def _cluster_reviews(self, reviews: List[ReviewResult], n_clusters: int = 3):
        texts = [r.review_text for r in reviews]
        if not texts:
            return []

        embeddings = self.embed_model.get_text_embedding_batch(texts)
        embeddings = np.asarray(embeddings, dtype=float)

        k = min(n_clusters, max(1, len(texts) // 10))
        k = max(1, k)

        km = KMeans(n_clusters=k, random_state=42, n_init="auto")
        labels = km.fit_predict(embeddings)

        clusters = []
        for label in range(k):
            idxs = [i for i, l in enumerate(labels) if l == label]
            cluster_reviews = [reviews[i] for i in idxs]
            clusters.append(cluster_reviews)

        clusters.sort(key=len, reverse=True)
        return clusters[:n_clusters]

    def _extract_keyphrases(self, texts: List[str], top_n: int = 6) -> List[str]:
        if not texts:
            return []
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 3), min_df=2)
        X = vec.fit_transform(texts)
        scores = np.asarray(X.mean(axis=0)).ravel()
        terms = np.array(vec.get_feature_names_out())
        top_idx = scores.argsort()[-top_n:][::-1]
        return terms[top_idx].tolist()

    def _template_actions(self, phrases: List[str], examples: List[str]) -> List[str]:
        actions = []
        combined = " ".join(phrases + examples).lower()
        for pattern, action in ACTION_TEMPLATES.items():
            if re.search(pattern, combined):
                actions.append(action)
        return list(dict.fromkeys(actions))

    def _llm_summary(self, query: str, cluster_payload: List[Dict]) -> Optional[Dict]:
        if not self.llm:
            return None

        prompt = f"""
You are an executive product insights analyst. Generate a JSON response.

Query: {query}

For each cluster, use the evidence below. Every bullet MUST cite review_id(s).
Provide Root Cause Synthesis (recursive why) and recommended actions.
Use provided template actions if relevant; add LLM actions only for novel issues.

Return JSON with this schema:
{{
  "top_issues": [
    {{
      "issue": "...",
      "root_cause": "...",
      "evidence_review_ids": ["id1", "id2"],
      "evidence_quotes": ["quote1", "quote2"],
      "recommended_actions": ["action1", "action2"]
    }}
  ]
}}

Evidence:
{json.dumps(cluster_payload, indent=2)}
""".strip()

        response = self.llm.complete(prompt)
        text = response.text.strip()
        try:
            return json.loads(text)
        except Exception:
            return None

    def _heuristic_summary(self, clusters: List[List[ReviewResult]]) -> Dict:
        issues = []
        for cluster in clusters:
            texts = [r.review_text for r in cluster]
            phrases = self._extract_keyphrases(texts)
            top = sorted(cluster, key=lambda r: r.helpful_vote, reverse=True)[:2]
            quotes = [t.review_text[:300] for t in top]
            ids = [t.review_id for t in top]
            actions = self._template_actions(phrases, quotes)
            issues.append(
                {
                    "issue": ", ".join(phrases[:3]) or "General dissatisfaction",
                    "root_cause": "Likely related to repeated negative experiences in the cluster evidence.",
                    "evidence_review_ids": ids,
                    "evidence_quotes": quotes,
                    "recommended_actions": actions[:3],
                }
            )
        return {"top_issues": issues}

    def answer_query(self, query: str, brand: Optional[str] = None, top_k: int = 200) -> Dict:
        retrieved = self.retrieve(query, brand=brand, top_k=top_k)
        clusters = self._cluster_reviews(retrieved, n_clusters=3)

        cluster_payload = []
        for cluster in clusters:
            phrases = self._extract_keyphrases([r.review_text for r in cluster])
            top = sorted(cluster, key=lambda r: r.helpful_vote, reverse=True)[:3]
            cluster_payload.append(
                {
                    "cluster_size": len(cluster),
                    "key_phrases": phrases,
                    "top_evidence": [
                        {
                            "review_id": r.review_id,
                            "rating": r.rating,
                            "helpful_vote": r.helpful_vote,
                            "verified_purchase": r.verified_purchase,
                            "text": r.review_text[:350],
                        }
                        for r in top
                    ],
                    "template_actions": self._template_actions(phrases, [r.review_text for r in top]),
                }
            )

        llm_summary = self._llm_summary(query, cluster_payload)
        summary = llm_summary or self._heuristic_summary(clusters)

        return {
            "query": query,
            "retrieved_count": len(retrieved),
            "top_issues": summary.get("top_issues", []),
            "evidence_weighting": "Reliability Score = (semantic_score * 0.5) + (helpful_votes_log * 0.3) + (verified_purchase_flag * 0.2)",
        }


def main():
    system = ExecutiveReviewIntelligenceSystem()
    query = "What are the top 3 reasons for 1-star reviews in the last 6 months?"
    result = system.answer_query(query)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
