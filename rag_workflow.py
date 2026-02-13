import argparse
import json

from engine import ExecutiveReviewIntelligenceSystem


def run_query(query: str, brand: str | None = None, top_k: int = 200):
    system = ExecutiveReviewIntelligenceSystem()
    result = system.answer_query(query, brand=brand, top_k=top_k)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description="RAG workflow for executive review summaries")
    parser.add_argument("--query", required=True, help="Natural language query for the system")
    parser.add_argument("--brand", default=None, help="Brand name (optional, requires brand_map.csv)")
    parser.add_argument("--top-k", type=int, default=200)
    args = parser.parse_args()

    run_query(args.query, brand=args.brand, top_k=args.top_k)


if __name__ == "__main__":
    main()
