# 🧠 NeuroNLP – IMDB Movie Review Sentiment Analyzer

A Machine Learning-powered web application that analyzes movie reviews and classifies them as **Positive** or **Negative** using Natural Language Processing (NLP).

NeuroNLP combines traditional Machine Learning techniques with Transformer-based models to perform sentiment analysis. Users can analyze individual movie reviews, upload CSV files for bulk sentiment prediction, and compare predictions from different models through an interactive Streamlit application.

---

## 🚀 Features

- **Single Review Analysis:** Enter a movie review and predict its sentiment.
- **Bulk CSV Analysis:** Upload a CSV file to analyze multiple movie reviews simultaneously.
- **Text Preprocessing:** Cleans text by removing HTML tags, punctuation and unnecessary whitespace.
- **Sentiment Classification:** Predicts whether a review is Positive or Negative.
- **Confidence Score:** Displays the model's prediction confidence.
- **CSV Export:** Download analyzed reviews and their predictions as a CSV file.
- **Input Validation:** Handles empty inputs, short reviews and invalid CSV files.
- **Transformer Integration:** Uses a pre-trained DistilBERT model for sentiment prediction.
- **Model Comparison:** Compare traditional Machine Learning and Transformer predictions.
- **Interactive Interface:** User-friendly web application built with Streamlit.

---

## 🧠 Machine Learning Approach

This project follows a supervised Machine Learning workflow, gradually extending from traditional NLP techniques to Transformer-based sentiment analysis.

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

**TF-IDF (Term Frequency–Inverse Document Frequency)** is used to convert textual reviews into numerical features that traditional machine learning algorithms can understand.

### 4. Model Training and Comparison

Different machine learning approaches were explored, including:

- TF-IDF with Logistic Regression
- TF-IDF with bigrams
- Multinomial Naive Bayes

Hyperparameter tuning was performed using **GridSearchCV** to improve model performance.

### 5. Final Traditional ML Model

The selected traditional machine learning model uses:

- TF-IDF Vectorization
- Logistic Regression
- Optimized hyperparameters

The complete trained pipeline is saved using Joblib.

### 6. Transformer-Based Sentiment Analysis

As part of Week 4, a pre-trained **DistilBERT** model was integrated using Hugging Face Transformers.

Model used:

`distilbert/distilbert-base-uncased-finetuned-sst-2-english`

DistilBERT performs sentiment classification using contextual language representations and returns a sentiment label with a confidence score.

Both the traditional ML model and DistilBERT are evaluated on the same 300 held-out reviews to compare their performance.

---

## 📊 Model Performance

### Traditional ML Model – Full Test Dataset

| Metric | Test Result |
|---|---:|
| Accuracy | 91.90% |
| F1 Score | 91.94% |

The results are based on the held-out test dataset after hyperparameter tuning.

### Week 4 – 300-Review Benchmark

| Model | Accuracy | F1 Score |
|---|---:|---:|
| TF-IDF + Logistic Regression | 93.33% | 93.51% |
| Hugging Face DistilBERT | 91.33% | 91.03% |

These results are from a separate benchmark using 300 reviews selected from the held-out test set. They should not be directly interpreted as full-test-set results.

**Note:** The inference-time comparison is still being validated. Final speed results will be added after a successful benchmark rerun.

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
| Multinomial Naive Bayes | Model experimentation |
| GridSearchCV | Hyperparameter tuning |
| Hugging Face Transformers | Transformer model integration |
| DistilBERT | Pre-trained sentiment classification |
| PyTorch | Deep Learning framework |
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
├── Week-4/
│   └── README.md
│
└── screenshots/
    ├── single_review.png
    ├── csv_analysis.png
    ├── model_comparison.png
    └── benchmark_results.png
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

The requirements should include the libraries needed by the upgraded application, including:

- streamlit
- pandas
- scikit-learn
- joblib
- transformers
- torch

### Step 4: Run the application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

`http://localhost:8501`

**Note:** The trained model file `sentiment_pipeline.joblib` must be available at the path configured in `app.py`. DistilBERT may need an internet connection for its first download.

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

The model comparison feature also allows users to view predictions from the traditional ML model and DistilBERT side by side.

---

## ⚠️ Limitations

- The models may struggle with sarcasm and complex contextual meaning.
- Mixed sentiments within a single review can be difficult to classify.
- Confidence scores represent model probabilities or prediction confidence and do not guarantee correctness.
- The traditional ML model is based on TF-IDF features and may not capture deeper contextual relationships.
- DistilBERT inference speed depends on available hardware and configuration.
- The models are trained or fine-tuned for binary movie-review sentiment classification and may not generalize to every type of text.

---

## 🔮 Future Improvements

- Experiment with additional Transformer architectures such as BERT.
- Add sentiment visualization and analytics dashboards.
- Support additional datasets and languages.
- Deploy the application to a cloud hosting platform.
- Improve handling of sarcasm and mixed sentiment.
- Optimize Transformer inference time.
- Explore model explainability and prediction analysis.

---

## 👨‍💻 Project Information

**Project:** NeuroNLP – IMDB Movie Review Sentiment Analyzer  
**Domain:** Machine Learning | Natural Language Processing  
**Application Framework:** Streamlit  
**Classification Type:** Binary Sentiment Classification  
**Models:** TF-IDF + Logistic Regression, DistilBERT

---

## 📚 Development Progress

| Phase | Description |
|---|---|
| Week 1 | Exploratory Data Analysis and baseline Machine Learning |
| Week 2 | Model comparison, TF-IDF optimization and hyperparameter tuning |
| Week 3 | Streamlit application development |
| Week 4 | Transformer integration, model benchmarking and application upgrade |

For detailed Week 4 implementation and results, see [`Week 4 README`](Week-4/README.md).

---

⭐ If you find this project useful, consider giving the repository a star!
