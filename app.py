import pandas as pd
import streamlit as st
import altair as alt

from engine import ExecutiveReviewIntelligenceSystem

st.set_page_config(page_title="Executive Review Intelligence", layout="wide")

st.title("Executive Review Intelligence System")

@st.cache_resource
def load_system():
    return ExecutiveReviewIntelligenceSystem()

system = load_system()

st.sidebar.header("Query Settings")
brand = st.sidebar.text_input("Brand (optional)", value="")
query = st.sidebar.text_area(
    "Query",
    value="What are the top 3 reasons for 1-star reviews in the last 6 months?",
    height=100,
)
run = st.sidebar.button("Run Query")

st.sidebar.header("Price Data (Optional)")
price_file = st.sidebar.file_uploader("Upload price CSV", type=["csv"])

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Executive Summary")
    if run:
        result = system.answer_query(query, brand=brand or None)
        st.write(f"Retrieved reviews: {result['retrieved_count']}")
        for idx, issue in enumerate(result["top_issues"], 1):
            st.markdown(f"**{idx}. {issue['issue']}**")
            st.write(f"Root cause: {issue['root_cause']}")
            st.write("Evidence review IDs:", issue["evidence_review_ids"])
            for q in issue["evidence_quotes"]:
                st.markdown(f"> {q}")
            if issue["recommended_actions"]:
                st.write("Recommended actions:")
                for a in issue["recommended_actions"]:
                    st.markdown(f"- {a}")

with col2:
    st.subheader("Evidence Weighting")
    st.write(
        "Reliability Score = (semantic_score * 0.5) + (helpful_votes_log * 0.3) + (verified_purchase_flag * 0.2)"
    )

st.subheader("Sentiment vs. Price Over Time")

reviews = system.df.copy()
reviews["month"] = reviews["date"].dt.to_period("M").dt.to_timestamp()

sentiment = reviews.groupby("month")["rating"].mean().reset_index()

if price_file is not None:
    price_df = pd.read_csv(price_file)
    price_df["date"] = pd.to_datetime(price_df["date"], errors="coerce")
    price_df = price_df.dropna(subset=["date"])
    price_df["month"] = price_df["date"].dt.to_period("M").dt.to_timestamp()
    price_df = price_df.groupby("month")["price"].mean().reset_index()

    merged = sentiment.merge(price_df, on="month", how="left")

    base = alt.Chart(merged).encode(x="month:T")
    sentiment_line = base.mark_line(color="#1f77b4").encode(y=alt.Y("rating:Q", axis=alt.Axis(title="Avg Rating")))
    price_line = base.mark_line(color="#ff7f0e").encode(y=alt.Y("price:Q", axis=alt.Axis(title="Avg Price")))

    chart = alt.layer(sentiment_line, price_line).resolve_scale(y="independent")
    st.altair_chart(chart, use_container_width=True)
else:
    st.line_chart(sentiment.set_index("month")["rating"], height=300)
    st.caption("Upload a price CSV with columns: date, price to overlay pricing trends.")
