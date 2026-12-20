# 🎬 NeuroNLP – IMDB Movie Review Sentiment Analyzer

A Machine Learning-powered web application that analyzes movie reviews and classifies them as **Positive** or **Negative** using Natural Language Processing (NLP).

NeuroNLP allows users to analyze individual movie reviews or upload CSV files containing multiple reviews for bulk sentiment prediction.

---

## 🚀 Features

- **Single Review Analysis:** Enter a movie review and instantly predict its sentiment.
- **Bulk CSV Analysis:** Upload a CSV file to analyze multiple movie reviews simultaneously.
- **Text Preprocessing:** Cleans text by removing HTML tags, punctuation and unnecessary whitespace.
- **Sentiment Classification:** Predicts whether a review is Positive or Negative.
- **Confidence Score:** Displays the model's prediction confidence.
- **CSV Export:** Download analyzed reviews and their predictions as a CSV file.
- **Input Validation:** Handles empty inputs, short reviews and invalid CSV files.
- **Interactive Interface:** User-friendly web interface built with Streamlit.

---

## 🧠 Machine Learning Approach

This project follows a traditional supervised Machine Learning workflow.

### 1. Dataset
- IMDB Movie Reviews Dataset
- 50,000 movie reviews
- Binary sentiment classification:
  - `0` – Negative
  - `1` – Positive

### 2. Text Preprocessing
The reviews are cleaned before being passed to the machine learning model.

Preprocessing includes:
- Lowercasing text
- Removing HTML tags
- Removing punctuation
- Removing unnecessary whitespace

### 3. Feature Extraction
**TF-IDF (Term Frequency–Inverse Document Frequency)** is used to convert textual reviews into numerical features that machine learning algorithms can understand.

### 4. Model Training and Comparison
Different machine learning approaches were explored, including:
- TF-IDF with Logistic Regression
- TF-IDF with bigrams
- Multinomial Naive Bayes

Hyperparameter tuning was performed using **GridSearchCV** to improve model performance.

### 5. Final Model
The selected model uses:
- TF-IDF Vectorization
- Logistic Regression
- Optimized hyperparameters

The complete trained pipeline is saved using Joblib.

---

## 📊 Model Performance

| Metric | Test Result |
|---|---:|
| Accuracy | 91.90% |
| F1 Score | 91.94% |

The results are based on the held-out test dataset after hyperparameter tuning.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning and evaluation |
| TF-IDF | Text feature extraction |
| Logistic Regression | Sentiment classification |
| Matplotlib / Seaborn | Data visualization |
| Joblib | Model serialization |
| Streamlit | Web application |

---

## 📂 Project Structure

```text
NeuroNLP-Sentiment-Analyzer/
│
├── app.py
├── sentiment_pipeline.joblib
├── requirements.txt
├── IMDB_Sentiment_Analysis.ipynb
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

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd NeuroNLP-Sentiment-Analyzer
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

`http://localhost:8501`

---

## 📄 CSV Input Format

For bulk sentiment analysis, upload a CSV file containing a column named `review`.

Example:

| review |
|---|
| This movie was absolutely fantastic! |
| The film was boring and disappointing. |
| Excellent acting and a wonderful story. |

The application generates predictions and confidence scores for the uploaded reviews.

---

## 📈 Sample Output

| Review | Predicted Sentiment |
|---|---|
| This movie was amazing! | Positive |
| The film was a waste of time. | Negative |
| Excellent acting and storyline. | Positive |

---

## ⚠️ Limitations

- The model may struggle with sarcasm and complex contextual meaning.
- Mixed sentiments within a single review can be difficult to classify.
- Confidence scores represent model probabilities and do not guarantee prediction correctness.
- The model is trained for binary movie-review sentiment classification and may not generalize to every type of text.

---

## 🔮 Future Improvements

- Experiment with advanced NLP models such as BERT.
- Add sentiment visualization and analytics dashboards.
- Support additional datasets and languages.
- Deploy the application to a cloud hosting platform.
- Improve handling of sarcasm and mixed sentiment.

---

## 👨‍💻 Project Information

**Project:** NeuroNLP – IMDB Movie Review Sentiment Analyzer  
**Domain:** Machine Learning | Natural Language Processing  
**Application Framework:** Streamlit  
**Classification Type:** Binary Sentiment Classification

---

⭐ If you find this project useful, consider giving the repository a star!
