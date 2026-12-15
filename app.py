import os
import joblib
import streamlit as st

st.set_page_config(page_title="Flipkart Sentiment Analyzer", page_icon="🛍️", layout="centered")

st.title("🛍️ Flipkart Product Review Sentiment Analyzer")
st.write("Enter a product review below to predict whether customer sentiment is **Positive**, **Neutral**, or **Negative**.")

@st.cache_resource
def load_assets():
    vectorizer = joblib.load("tfidf_vectorizer.joblib")
    svm = joblib.load("svm_model.joblib")
    rf = joblib.load("rf_model.joblib") if os.path.exists("rf_model.joblib") else None
    return vectorizer, svm, rf

vectorizer, svm_model, rf_model = load_assets()

if rf_model is not None:
    model_choice = st.selectbox("Choose Model", ["LinearSVC (SVM)", "Random Forest"])
else:
    model_choice = "LinearSVC (SVM)"

summary_input = st.text_input("Review Headline / Summary", placeholder="e.g., Great battery backup and display")
review_input = st.text_area("Detailed Review", placeholder="e.g., Using this phone for a week, camera quality is awesome for the price.")

if st.button("Analyze Sentiment", type="primary"):
    combined_text = f"{summary_input} {review_input}".strip()

    if not combined_text:
        st.warning("Please enter a review headline or description first.")
    else:
        text_vector = vectorizer.transform([combined_text])
        active_model = rf_model if model_choice == "Random Forest" else svm_model
        prediction = str(active_model.predict(text_vector)[0]).lower()

        st.subheader("Prediction Result")
        if "pos" in prediction:
            st.success(f"**Sentiment: POSITIVE** ({model_choice})")
        elif "neg" in prediction:
            st.error(f"**Sentiment: NEGATIVE** ({model_choice})")
        else:
            st.warning(f"**Sentiment: NEUTRAL** ({model_choice})")