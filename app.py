import streamlit as st
import pandas as pd
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification


# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Sephora Customer Review Intelligence App",
    page_icon="💄",
    layout="wide"
)


# -----------------------------
# Load models
# -----------------------------
@st.cache_resource
def load_pipelines():
    sentiment_model_path = "./sephora_sentiment_distilbert"
    issue_model_path = "./sephora_issue_distilbert"

    sentiment_tokenizer = AutoTokenizer.from_pretrained(sentiment_model_path)
    sentiment_tokenizer.model_input_names = ["input_ids", "attention_mask"]
    sentiment_model = AutoModelForSequenceClassification.from_pretrained(sentiment_model_path)

    issue_tokenizer = AutoTokenizer.from_pretrained(issue_model_path)
    issue_tokenizer.model_input_names = ["input_ids", "attention_mask"]
    issue_model = AutoModelForSequenceClassification.from_pretrained(issue_model_path)

    sentiment_pipe = pipeline(
        "text-classification",
        model=sentiment_model,
        tokenizer=sentiment_tokenizer
    )

    issue_pipe = pipeline(
        "text-classification",
        model=issue_model,
        tokenizer=issue_tokenizer
    )

    return sentiment_pipe, issue_pipe


sentiment_pipeline, issue_pipeline = load_pipelines()


# -----------------------------
# Business suggestion function
# -----------------------------
def format_label(label):
    return label.replace("_", " ").title()
def generate_business_suggestion(sentiment, issue_category):
    if sentiment == "positive":
        return (
            "This review reflects a positive customer experience. "
            "Sephora can highlight similar product features in marketing and product recommendation."
        )

    if issue_category == "skin_reaction":
        return (
            "Sephora should monitor skin reaction complaints and consider flagging the product "
            "for ingredient review, safety monitoring, or clearer product warnings."
        )

    if issue_category == "packaging":
        return (
            "Sephora should review packaging quality and discuss improvements with suppliers, "
            "especially for pumps, bottles, lids, and leakage issues."
        )

    if issue_category == "price":
        return (
            "Sephora may consider promotional discounts, value bundles, or clearer value communication "
            "to address price-related concerns."
        )

    if issue_category == "delivery":
        return (
            "Sephora should investigate logistics issues and improve delivery monitoring, "
            "especially for late, damaged, or poorly handled orders."
        )

    if issue_category == "customer_service":
        return (
            "Sephora should review customer service processes, especially returns, refunds, "
            "exchanges, and staff support."
        )

    if issue_category == "product_quality":
        return (
            "Sephora should monitor product quality feedback related to texture, scent, formula, "
            "effectiveness, and overall customer satisfaction."
        )

    return "Sephora should further review this customer feedback manually."


# -----------------------------
# Prediction function
# -----------------------------
def analyze_review(review_text):
    sentiment_result = sentiment_pipeline(review_text)[0]
    issue_result = issue_pipeline(review_text)[0]

    sentiment_label = sentiment_result["label"]
    sentiment_score = sentiment_result["score"]

    issue_label = issue_result["label"]
    issue_score = issue_result["score"]

    suggestion = generate_business_suggestion(sentiment_label, issue_label)

    return {
        "review_text": review_text,
        "sentiment": sentiment_label,
        "sentiment_score": sentiment_score,
        "issue_category": issue_label,
        "issue_score": issue_score,
        "business_suggestion": suggestion
    }


# -----------------------------
# App interface
# -----------------------------
st.title("💄 Sephora Customer Review Intelligence App")

st.write(
    "This application uses two fine-tuned DistilBERT models to analyze Sephora customer reviews. "
    "It predicts customer sentiment and identifies the main issue category to support business decision-making."
)

st.divider()

tab1, tab2 = st.tabs(["Single Review Analysis", "Batch CSV Analysis"])


# -----------------------------
# Tab 1: Single review
# -----------------------------
with tab1:
    st.subheader("Single Review Analysis")

    review_text = st.text_area(
        "Enter a Sephora customer review:",
        height=160,
        placeholder="Example: The product caused irritation and made my skin break out."
    )

    if st.button("Analyze Review"):
        if review_text.strip() == "":
            st.warning("Please enter a review before analysis.")
        else:
            result = analyze_review(review_text)

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Sentiment Analysis")
                st.metric("Predicted Sentiment", result["sentiment"])
                st.write(f"Confidence Score: {result['sentiment_score']:.2%}")

            with col2:
                st.subheader("Issue Category")
                st.metric("Predicted Issue", result["issue_category"])
                st.write(f"Confidence Score: {result['issue_score']:.2%}")

            st.subheader("Business Suggestion")
            st.info(result["business_suggestion"])


# -----------------------------
# Tab 2: Batch CSV analysis
# -----------------------------
with tab2:
    st.subheader("Batch CSV Analysis")

    st.write(
        "Upload a CSV file containing a column named `review_text`. "
        "The app will predict sentiment and issue category for each review."
    )

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)

            if "review_text" not in df.columns:
                st.error("The uploaded CSV must contain a column named `review_text`.")
            else:
                st.success("CSV uploaded successfully.")
                st.write("Preview of uploaded data:")
                st.dataframe(df.head())

                if st.button("Analyze CSV"):
                    results = []

                    for review in df["review_text"].dropna().astype(str):
                        results.append(analyze_review(review))

                    results_df = pd.DataFrame(results)

                    st.subheader("Analysis Results")
                    st.dataframe(results_df)

                    st.subheader("Summary Charts")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.write("Sentiment Distribution")
                        sentiment_counts = results_df["sentiment"].value_counts()
                        st.bar_chart(sentiment_counts)

                    with col2:
                        st.write("Issue Category Distribution")
                        issue_counts = results_df["issue_category"].value_counts()
                        st.bar_chart(issue_counts)

                    csv_output = results_df.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        label="Download Analysis Results",
                        data=csv_output,
                        file_name="sephora_review_analysis_results.csv",
                        mime="text/csv"
                    )

        except Exception as e:
            st.error(f"Error reading or analyzing the file: {e}")


# -----------------------------
# Footer
# -----------------------------
st.divider()

st.caption(
    "Model 1: Fine-tuned DistilBERT for sentiment analysis. "
    "Model 2: Fine-tuned DistilBERT for issue category classification."
)