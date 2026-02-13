# Executive Review Intelligence System (Amazon Reviews 2023)

A production‑ready NLP/RAG system that helps product owners quickly understand **what customers are saying**, backed by **evidence**, and tied to **actionable recommendations**.

## What It Does
**Query example:**
> "What are the top 3 reasons for 1‑star reviews for [Brand X] in the last 6 months?"

**System output:**
- Top 3 issue clusters
- Root cause synthesis (recursive “why”)
- Evidence attribution (review_id + quotes)
- Recommended actions (template + LLM)

## Architecture Overview
**Ingestion**
- Loads `McAuley-Lab/Amazon-Reviews-2023`
- Filters reviews with > 50 words
- Adds `review_id`, `date`, and core metadata

**Retrieval (RAG)**
- LlamaIndex + ChromaDB vector store
- Heuristic reranker with Reliability Score:
  - `Reliability = (semantic_score * 0.5) + (helpful_votes_log * 0.3) + (verified_purchase_flag * 0.2)`

**Executive Summarizer**
- LLM generates structured summary with citations and root cause analysis
- Hybrid Action Engine:
  - Template‑based for known issues
  - LLM‑based for novel issues

**Delivery Layer**
- Streamlit dashboard visualizes sentiment over time and allows PM queries

**Evaluation**
- RAGAS metrics: `faithfulness`, `answer_relevancy`

## Production Story
**Slack Bot delivery**: An automated alert posts to `#product-dev` when a "Quality Issue" cluster grows by **>20% week‑over‑week**. Each alert includes the top issue, evidence review IDs, and recommended action.

## Success Metric (Loop‑Closure)
**Time to Insight**: manual review takes ~4 hours. This system reduces it to minutes, making VOC adoption higher and faster in product decisions.

---

## Project Structure
- `ingest.py` – data ingestion and cleaning
- `engine.py` – RAG engine + reranking + summarizer
- `rag_workflow.py` – CLI entrypoint for RAG queries
- `app.py` – Streamlit dashboard
- `eval.py` – RAGAS evaluation
- `monitor.py` – issue growth detection (feeds Slack bot)
- `requirements.txt`

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## LLM Configuration
Create a `.env` file with:
```
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini
```

## Run Ingestion
```bash
python ingest.py --data-path data/all_beauty.parquet --min-words 50
```

## Build Index + Run Query (CLI)
```bash
python engine.py
```

## RAG Workflow (CLI)
```bash
python rag_workflow.py --query "What are the top 3 reasons for 1-star reviews in the last 6 months?"
```

## Streamlit Dashboard
```bash
streamlit run app.py
```

## Evaluation (RAGAS)
```bash
export OPENAI_API_KEY=your_key
python eval.py
```

## Issue Trend Monitor (Slack Bot Trigger)
```bash
python monitor.py
```

---

## Notes
- **Brand filtering** requires a mapping file: `data/brand_map.csv` with columns `brand`, `asin`, and/or `parent_asin`.
- **Price data** is not in the dataset. The Streamlit app supports a user‑uploaded CSV with columns `date` and `price`.

## Interview‑Ready Nuances
1. **Evidence Weighting** ensures high‑impact reviews are prioritized, not just semantically similar ones.
2. **Recursive “Why” Analysis** surfaces likely root cause patterns rather than surface‑level complaints.
3. **Loop‑Closure Metric** links NLP output to business value: time‑to‑insight.
