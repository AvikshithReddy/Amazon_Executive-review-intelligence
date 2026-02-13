import json
import os
from typing import List

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy

from engine import ExecutiveReviewIntelligenceSystem


def build_eval_dataset(queries: List[str]):
    system = ExecutiveReviewIntelligenceSystem()

    data = {
        "question": [],
        "answer": [],
        "contexts": [],
    }

    for q in queries:
        retrieved = system.retrieve(q, top_k=50)
        contexts = [r.review_text for r in retrieved[:10]]
        result = system.answer_query(q)
        answer = json.dumps(result, indent=2)

        data["question"].append(q)
        data["answer"].append(answer)
        data["contexts"].append(contexts)

    return Dataset.from_dict(data)


def main():
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set. RAGAS evaluation requires an LLM.")
        return

    queries = [
        "What are the top 3 reasons for 1-star reviews in the last 6 months?",
        "Summarize the most common complaints in recent negative reviews.",
    ]

    ds = build_eval_dataset(queries)
    results = evaluate(ds, metrics=[faithfulness, answer_relevancy])
    print(results)


if __name__ == "__main__":
    main()
