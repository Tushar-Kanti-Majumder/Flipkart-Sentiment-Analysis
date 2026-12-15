# Flipkart Product Review Sentiment Analysis

An end-to-end Natural Language Processing (NLP) and Machine Learning web application that automatically classifies customer product reviews from Flipkart into **Positive**, **Negative**, and **Neutral** sentiments in real time.

---

## Business Problem & Objective
E-commerce platforms generate hundreds of thousands of customer reviews daily, making manual feedback monitoring impractical. This project builds an automated text-classification pipeline capable of processing large-scale product reviews, identifying customer satisfaction trends, and providing an interactive interface for instant sentiment prediction.

---

## Tech Stack
- **Language:** Python
- **Data Processing & NLP:** Pandas, NumPy, Scikit-Learn (`TfidfVectorizer`)
- **Machine Learning Models:** Linear Support Vector Classifier (`LinearSVC`), Random Forest Classifier (`RandomForestClassifier`)
- **Model Serialization:** Joblib
- **Web Application:** Streamlit

---

## End-to-End Workflow
1. **Data Cleaning & Feature Engineering:**
   - Cleaned a dataset of **154,000+ Flipkart product reviews** by handling missing values and removing duplicate records.
   - Combined the `Review` and `Summary` text columns into a unified feature representation and mapped customer ratings into three sentiment classes (**Positive**, **Negative**, and **Neutral**).
2. **Text Vectorization (TF-IDF):**
   - Converted raw customer text into numerical feature vectors using `TfidfVectorizer(max_features=5000, stop_words='english')` to highlight informative terms while filtering out common noise words.
3. **Model Training & Comparison:**
   - **LinearSVC (`C=1.0`):** Trained a linear Support Vector Machine optimized for high-dimensional sparse text data.
   - **Random Forest (`n_estimators=50`):** Trained an ensemble decision-tree classifier to benchmark non-linear performance against `LinearSVC`.
4. **Model Evaluation:**
   - Evaluated both classifiers on unseen test data using **Training & Testing Accuracy**, **Precision**, **Recall**, **F1-Score** (macro and weighted averages), and **Confusion Matrices**.
5. **Interactive Deployment (`Streamlit`):**
   - Exported the trained vectorizer and models with `joblib` and built a local web interface (`app.py`) where users can enter any product review and receive instant sentiment predictions.

---

## Repository Structure
```text
Flipkart-Sentiment-Analysis/
├── Flipkart_Sentiment_Analysis.ipynb   # Data cleaning, TF-IDF preprocessing, model training & evaluation
├── app.py                              # Streamlit web application for real-time sentiment prediction
├── tfidf_vectorizer.joblib             # Saved TF-IDF vectorizer
├── svm_model.joblib                    # Trained LinearSVC classification model
├── rf_model.joblib                     # Trained Random Forest model (available in repo or Releases)
├── requirements.txt                    # Python dependencies
└── README.md                           # Project documentation
