# 🧠 NeuroNLP – Week 4: Transformer-Based Sentiment Analysis

**Project:** IMDB Movie Review Sentiment Analyzer  
**Phase:** Week 4  
**Focus:** Transformer Integration and Model Performance Comparison

---

## 🚀 Overview

Week 4 focuses on extending NeuroNLP with Transformer-based sentiment analysis.

In the previous phases, traditional Machine Learning techniques such as TF-IDF and Logistic Regression were used to classify movie reviews.

This phase introduces **DistilBERT**, a pre-trained Transformer model, and compares its performance with the optimized Scikit-learn model.

The objective is to evaluate both approaches using the same test reviews and understand their differences in classification performance and inference speed.

---

## 🎯 Objectives

- Understand the fundamentals of Transformer-based NLP.
- Integrate a pre-trained DistilBERT model using Hugging Face.
- Perform sentiment predictions on movie reviews.
- Benchmark traditional ML and Transformer models on the same dataset.
- Compare Accuracy, F1 Score and inference time.
- Upgrade the existing Streamlit application.
- Provide an interactive model comparison interface.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep Learning framework |
| Hugging Face Transformers | Pre-trained model integration |
| DistilBERT | Transformer sentiment classification |
| Scikit-learn | Traditional ML model |
| Pandas | Data handling |
| Matplotlib | Result visualization |
| Streamlit | Interactive application |
| Google Colab | Development environment |

---

## 1. Pre-trained Transformer Model

### DistilBERT

The project uses the following Hugging Face model:

`distilbert/distilbert-base-uncased-finetuned-sst-2-english`

DistilBERT is a smaller, distilled version of BERT designed to provide efficient language understanding.

The selected model is already fine-tuned for binary sentiment classification using the SST-2 dataset.

It returns:
- A predicted sentiment label (`POSITIVE` or `NEGATIVE`).
- A confidence score associated with the prediction.

### Model Loading

```python
from transformers import pipeline as hf_pipeline

TRANSFORMER_MODEL_NAME = (
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

device = 0 if torch.cuda.is_available() else -1

sentiment_transformer = hf_pipeline(
    task="sentiment-analysis",
    model=TRANSFORMER_MODEL_NAME,
    tokenizer=TRANSFORMER_MODEL_NAME,
    device=device
)
```

---

## 2. Benchmark Methodology

Both models are evaluated on the same **300 held-out reviews** selected from the existing test dataset.

| Model | Input |
|---|---|
| TF-IDF + Logistic Regression | Cleaned review text |
| Hugging Face DistilBERT | Original review text |

The benchmark evaluates:

### Accuracy

Measures the percentage of correctly classified reviews.

### F1 Score

Combines precision and recall into a single performance metric.

### Total Inference Time

Measures the total time required to process the benchmark reviews.

### Average Inference Time

Measures the average time required to process one review.

The Transformer benchmark uses a batch size of 16 and enables truncation for long reviews.

---

## 3. Benchmark Results

### Results on 300 Reviews

| Model | Accuracy | F1 Score |
|---|---:|---:|
| TF-IDF + Logistic Regression | 93.33% | 93.51% |
| Hugging Face DistilBERT | 91.33% | 91.03% |

These values represent the latest recorded benchmark results in the notebook.

**Important:** This is a 300-review benchmark, not a full test-dataset evaluation.

### Inference Time

The latest recorded notebook output has a missing (`NaN`) DistilBERT inference-time value.

Therefore, a valid speed comparison cannot yet be reported. The benchmark should be rerun before adding total or average inference-time figures.

---

## 4. Performance Analysis

Based on the recorded 300-review benchmark:

- TF-IDF + Logistic Regression achieved higher accuracy.
- TF-IDF + Logistic Regression also achieved a higher F1 Score.
- DistilBERT provides a contextual Transformer-based alternative.
- A reliable speed comparison is pending the corrected timing measurement.

The results demonstrate that traditional Machine Learning can remain competitive with a pre-trained Transformer for this particular sentiment classification task.

The results should be interpreted in the context of the dataset, sample size, preprocessing and hardware configuration.

---

## 5. Visualization

The benchmark results are visualized using Matplotlib.

The notebook includes:

1. **Accuracy and F1 Score Comparison:** Compares the classification performance of both models.
2. **Average Inference Time Comparison:** Intended to compare the processing speed of both models after valid timing results are obtained.

These visualizations help communicate the performance trade-offs between traditional Machine Learning and Transformer-based approaches.

---

## 6. Streamlit Application Upgrade

The existing NeuroNLP Streamlit application was extended with Transformer integration.

### Application Features

#### 1. Single Review Analysis

- Enter a movie review.
- Generate a sentiment prediction.
- View the predicted sentiment and confidence score.

#### 2. CSV Analysis

- Upload a CSV file containing a `review` column.
- Process multiple movie reviews.
- View sentiment predictions.
- Download the prediction results.

#### 3. Compare Models

- Submit the same review to both models.
- View predictions side by side.
- Compare their confidence scores.
- Identify whether both models agree or disagree.

### Model Caching

The application uses Streamlit's `@st.cache_resource` to reuse loaded models and avoid unnecessary repeated initialization.

### Long Review Handling

DistilBERT uses truncation with a maximum sequence length of 512 tokens to handle long reviews within the model's supported input length.

---

## 7. Installation and Execution

### Prerequisites

- Python 3.10 or later
- pip
- Internet connection for the initial Transformer model download

### Install Dependencies

```bash
pip install streamlit transformers torch pandas scikit-learn joblib
```

### Required Files

The application requires:

```text
Week-4/
│
├── README.md
├── app.py
└── sentiment_pipeline.joblib
```

The trained Scikit-learn pipeline is generated during Week 2 and reused in this phase.

### Launch the Application

```bash
streamlit run app.py
```

**Google Colab:** Run the application launch cell in the notebook to expose the Streamlit interface.

**Local execution:** Ensure the model file is available at the path configured in `app.py`. Update the Colab-specific `/content/` path if necessary.

---

## 8. Key Learnings

- Understanding Transformer-based NLP.
- Working with pre-trained models through Hugging Face.
- Loading and using DistilBERT for sentiment analysis.
- Comparing traditional Machine Learning and Transformers.
- Evaluating models using Accuracy and F1 Score.
- Measuring inference time.
- Integrating multiple models into a single Streamlit application.
- Using caching to improve application performance.

---

## 9. Future Improvements

- Complete and validate inference-time benchmarking.
- Evaluate both models on a larger independent dataset.
- Experiment with additional Transformer architectures.
- Compare CPU and GPU inference performance.
- Improve handling of sarcasm and context-dependent language.
- Add detailed error analysis and model explainability.
- Deploy the upgraded application.

---

## 10. Conclusion

Week 4 extends NeuroNLP from a traditional Machine Learning sentiment analyzer into an application that supports both traditional and Transformer-based approaches.

By integrating DistilBERT alongside the tuned TF-IDF + Logistic Regression model, this phase demonstrates how different NLP techniques can be evaluated and compared within a single interactive application.

---

**NeuroNLP | Week 4 – Transformer-Based Sentiment Analysis**
