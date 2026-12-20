# NeuroNLP – Week 3: Sentiment Analyzer Web App

## 🎯 Overview

Week 3 focuses on converting the machine learning pipeline developed in the previous weeks into an interactive web application using **Streamlit**.

The application allows users to analyze individual movie reviews or upload a CSV file containing multiple reviews to predict their sentiment as **Positive** or **Negative**.

The trained machine learning pipeline is loaded using Joblib, allowing predictions without retraining the model every time the application starts.

---

## 🚀 Features

### 1. Single Review Analysis
- Enter an individual movie review.
- Preprocess and clean the input text.
- Predict whether the review is Positive or Negative.
- Display the prediction confidence score.

### 2. Bulk CSV Analysis
- Upload a CSV file containing multiple movie reviews.
- Automatically process the uploaded reviews.
- Generate sentiment predictions for each review.
- Display cleaned review text and prediction confidence.
- Download the analyzed results as a CSV file.

### 3. Input Validation and Error Handling
- Detect empty review submissions.
- Validate minimum review length.
- Check whether uploaded CSV files contain the required `review` column.
- Handle invalid or empty inputs without crashing the application.

---

## 🧠 How It Works

The application follows this workflow:

1. User enters a review or uploads a CSV file.
2. Input validation checks the submitted data.
3. Text preprocessing cleans the review.
4. The saved TF-IDF and Logistic Regression pipeline processes the text.
5. The model predicts the sentiment.
6. The application displays the prediction and confidence score.
7. For CSV uploads, the results can be downloaded as a new CSV file.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Streamlit | Interactive web interface |
| Scikit-learn | Machine learning predictions |
| Pandas | CSV processing |
| Joblib | Loading the trained model |
| Regular Expressions | Text cleaning |

---

## 📂 Project Structure

```text
week-3-streamlit-app/
│
├── app.py
├── sentiment_pipeline.joblib
├── requirements.txt
├── README.md
│
└── screenshots/
    ├── single_review.png
    └── csv_analysis.png
```

---

## ⚙️ Installation and Setup

### Prerequisites
- Python 3.10 or later
- pip package manager

### Step 1: Navigate to the project directory

```bash
cd week-3-streamlit-app
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit application

```bash
streamlit run app.py
```

The application will generally open at:

`http://localhost:8501`

---

## 📄 CSV Input Format

For bulk analysis, upload a CSV file containing a column named exactly `review`.

Example:

| review |
|---|
| This movie was amazing and entertaining. |
| The film was boring and disappointing. |
| Excellent acting and a wonderful story. |
| I did not enjoy this movie at all. |

The application processes each review and generates its predicted sentiment.

---

## 📊 Output

The bulk analysis produces the following columns:

| Column | Description |
|---|---|
| `review` | Original movie review |
| `cleaned_review` | Preprocessed review text |
| `predicted_sentiment` | Positive or Negative prediction |
| `confidence` | Model confidence percentage |

---

## 🧪 Testing and Validation

The application was tested with:

- Positive individual movie reviews.
- Negative individual movie reviews.
- Multiple reviews through CSV upload.
- Empty input validation.
- Short review validation.
- CSV files with invalid or missing required columns.
- Downloading analyzed CSV results.

The application successfully performed individual and bulk sentiment predictions during testing.

---

## ⚠️ Limitations

- Prediction confidence does not guarantee that a classification is correct.
- Sarcasm and complex contextual meaning may be difficult to identify.
- The application is designed for English movie reviews.
- Model predictions depend on the quality and characteristics of the training data.

---

## 🔮 Future Improvements

- Deploy the application online using Streamlit Community Cloud.
- Add visualizations for positive and negative review distributions.
- Support additional languages.
- Experiment with advanced NLP models such as BERT.
- Add sentiment analytics and review summaries.

---

## 📌 Project Information

**Project:** NeuroNLP – Sentiment Analyzer Web App  
**Week:** 3  
**Domain:** Machine Learning | Natural Language Processing  
**Framework:** Streamlit  
**Model:** TF-IDF + Logistic Regression  
**Task:** Single Review and Bulk CSV Sentiment Analysis

---

**Week 3 Status: Completed** ✅

Developed and tested an interactive Streamlit application using the trained sentiment analysis pipeline.
