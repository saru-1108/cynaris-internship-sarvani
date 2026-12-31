
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="RetailSense Sentiment Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("RetailSense - Product Review Sentiment Analysis")
st.write("Explore customer sentiment across product categories.")

# Load dataset
df = pd.read_csv("data/p102_product_reviews.csv")

# Dashboard filters
st.sidebar.header("Filters")

categories = st.sidebar.multiselect(
    "Select Product Categories",
    options=sorted(df["category"].dropna().unique()),
    default=sorted(df["category"].dropna().unique())
)

filtered_df = df[df["category"].isin(categories)].copy()

# Summary metrics
st.subheader("Review Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Reviews", len(filtered_df))
col2.metric("Positive", (filtered_df["sentiment"] == "positive").sum())
col3.metric("Negative", (filtered_df["sentiment"] == "negative").sum())
col4.metric("Neutral", (filtered_df["sentiment"] == "neutral").sum())

# Sentiment distribution
st.subheader("Sentiment Distribution")

sentiment_counts = (
    filtered_df["sentiment"]
    .value_counts()
    .reset_index()
)
sentiment_counts.columns = ["Sentiment", "Reviews"]

fig1 = px.pie(
    sentiment_counts,
    names="Sentiment",
    values="Reviews",
    title="Overall Sentiment Distribution"
)

st.plotly_chart(fig1, use_container_width=True)

# Category breakdown
st.subheader("Sentiment by Product Category")

category_counts = (
    filtered_df.groupby(["category", "sentiment"])
    .size()
    .reset_index(name="Reviews")
)

fig2 = px.bar(
    category_counts,
    x="category",
    y="Reviews",
    color="sentiment",
    barmode="group",
    title="Sentiment Breakdown by Category"
)

st.plotly_chart(fig2, use_container_width=True)

# Sentiment trends over time
st.subheader("Sentiment Trends Over Time")

filtered_df["review_date"] = pd.to_datetime(
    filtered_df["review_date"],
    errors="coerce"
)

trend_df = (
    filtered_df.dropna(subset=["review_date"])
    .groupby([
        pd.Grouper(key="review_date", freq="ME"),
        "sentiment"
    ])
    .size()
    .reset_index(name="Reviews")
)

fig3 = px.line(
    trend_df,
    x="review_date",
    y="Reviews",
    color="sentiment",
    markers=True,
    title="Monthly Sentiment Trends"
)

st.plotly_chart(fig3, use_container_width=True)

# Review data table
st.subheader("Product Reviews")
st.dataframe(filtered_df, use_container_width=True)
