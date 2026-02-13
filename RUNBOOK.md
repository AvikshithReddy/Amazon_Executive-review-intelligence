# Runbook: Executive Review Intelligence System

This runbook walks you through a clean, minimal path to verify the system is working end‑to‑end.

## 1) Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) LLM Configuration
Edit `.env` and set your key:
```
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini
```

## 3) Data Ingestion
If you already downloaded `data/all_beauty.parquet`, run:
```bash
python ingest.py --data-path data/all_beauty.parquet --min-words 50
```
Expected: `data/clean_reviews.parquet` created.

## 4) Build Index + Run a Test Query (CLI)
```bash
python rag_workflow.py --query "What are the top 3 reasons for 1-star reviews in the last 6 months?"
```
Expected: JSON output with `top_issues`, evidence review IDs, and recommended actions.

## 5) Run the Dashboard
```bash
streamlit run app.py
```
- Enter your query in the sidebar
- Validate the executive summary renders
- Check the sentiment chart

## 6) Evaluate (Optional)
```bash
python eval.py
```
Expected: RAGAS metrics (`faithfulness`, `answer_relevancy`) printed.

## 7) Monitor Trends (Optional)
```bash
python monitor.py
```
Expected: Either “No clusters exceeded 20%” or a list of flagged clusters.

---

## Troubleshooting
- **No space left on device** during `pip install`:
  - Run: `pip cache purge`
  - Re‑install: `pip install -r requirements.txt`
  - Optional: `pip install "pyarrow==15.0.2" --only-binary=:all:`
- **LLM not used**:
  - Ensure `.env` has `OPENAI_API_KEY`
  - Restart your terminal / re‑activate `.venv`

