import re
import string

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="NeuroNLP | Sentiment Studio",
    page_icon="🧠",
    layout="wide"
)


st.markdown(
    """
    <style>
    .main-title {
        font-size: 42px;
        font-weight: 800;
        text-align: center;
    }
    .subtitle {
        text-align: center;
        color: gray;
        font-size: 17px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


@st.cache_resource
def load_model():
    return joblib.load("/content/sentiment_pipeline.joblib")


pipeline = load_model()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def sentiment_name(label):
    # Week 1/2 encoded negative as 0 and positive as 1.
    return "Positive" if int(label) == 1 else "Negative"


def predict_reviews(reviews):
    cleaned_reviews = [clean_text(review) for review in reviews]
    predictions = pipeline.predict(cleaned_reviews)
    probabilities = pipeline.predict_proba(cleaned_reviews)

    class_positions = {
        label: index for index, label in enumerate(pipeline.classes_)
    }

    confidence_scores = []
    for prediction, probability_row in zip(predictions, probabilities):
        confidence_scores.append(
            float(probability_row[class_positions[prediction]]) * 100
        )

    return cleaned_reviews, predictions, confidence_scores


st.markdown(
    '<div class="main-title">🧠 NeuroNLP</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Semantic Text Intelligence & Sentiment Studio</div>',
    unsafe_allow_html=True
)

st.divider()

single_tab, csv_tab = st.tabs(
    ["🎬 Single Review", "📁 CSV Analysis"]
)


with single_tab:
    st.header("Single Review Sentiment Analysis")
    st.write(
        "Enter a movie or product review to discover whether "
        "its sentiment is Positive or Negative."
    )

    review = st.text_area(
        "Enter your review:",
        placeholder="Example: This movie was absolutely amazing...",
        height=160
    )

    if st.button(
        "🔍 Analyze Sentiment",
        use_container_width=True,
        key="analyze_single"
    ):
        if not review.strip():
            st.warning("Please enter a review before analyzing.")
        elif len(review.split()) < 3:
            st.warning("Please enter a review containing at least 3 words.")
        else:
            cleaned, predictions, confidences = predict_reviews([review])
            prediction = predictions[0]
            sentiment = sentiment_name(prediction)
            confidence = confidences[0]

            if sentiment == "Positive":
                st.success("😊 Positive Sentiment")
            else:
                st.error("😞 Negative Sentiment")

            col1, col2 = st.columns(2)
            col1.metric("Predicted Sentiment", sentiment)
            col2.metric("Confidence Score", f"{confidence:.2f}%")
            st.progress(max(0, min(100, int(round(confidence)))))
            st.caption("Confidence is the model's estimated probability for the predicted class.")


with csv_tab:
    st.header("Bulk CSV Sentiment Analysis")
    st.write(
        "Upload a CSV file containing a column named `review`. "
        "The app will analyze each review and let you download the results."
    )

    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"],
        key="review_csv"
    )

    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)

            if "review" not in uploaded_df.columns:
                st.error(
                    "The CSV must contain a column named 'review'. "
                    "Please check the column heading and upload again."
                )
            elif uploaded_df.empty:
                st.warning("The uploaded CSV contains no rows.")
            else:
                st.write("Preview of uploaded data:")
                st.dataframe(uploaded_df.head(), use_container_width=True)

                if st.button(
                    "Analyze CSV",
                    use_container_width=True,
                    key="analyze_csv"
                ):
                    valid_mask = uploaded_df["review"].notna()
                    result_df = uploaded_df.copy()
                    result_df["cleaned_review"] = ""
                    result_df["predicted_sentiment"] = "Not analyzed"
                    result_df["confidence"] = None

                    valid_reviews = uploaded_df.loc[valid_mask, "review"].astype(str).tolist()

                    if not valid_reviews:
                        st.warning("There are no non-empty reviews to analyze.")
                    else:
                        cleaned, predictions, confidences = predict_reviews(valid_reviews)
                        result_df.loc[valid_mask, "cleaned_review"] = cleaned
                        result_df.loc[valid_mask, "predicted_sentiment"] = [
                            sentiment_name(label) for label in predictions
                        ]
                        result_df.loc[valid_mask, "confidence"] = [
                            round(score, 2) for score in confidences
                        ]

                        st.success(f"Analyzed {len(valid_reviews)} reviews.")
                        st.dataframe(result_df, use_container_width=True)

                        csv_data = result_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "⬇️ Download predictions CSV",
                            data=csv_data,
                            file_name="neuronlp_sentiment_results.csv",
                            mime="text/csv",
                            use_container_width=True
                        )

        except Exception as error:
            st.error(f"Could not read or analyze this CSV: {error}")


st.divider()
st.caption("NeuroNLP | Built with Python, Scikit-learn, Pandas & Streamlit")
