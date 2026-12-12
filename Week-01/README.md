# Week 1 - IMDB Sentiment Analysis

## Internship
SkillMe - Machine Learning Internship

## Objective
Build a machine learning model to classify IMDB movie reviews
as positive or negative.

## Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Google Colab

## Algorithms
- Bag of Words (CountVectorizer)
- Logistic Regression

## Dataset

**Dataset:** IMDB Dataset of 50K Movie Reviews

**Source:** [Kaggle – IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

- Total reviews: 50,000
- Features: Review, Sentiment
- Classes: Positive and Negative
- File format: CSV

### Dataset Setup

The dataset is not included in this repository due to its file size.

1. Download `IMDB Dataset.csv` from the Kaggle link above.
2. Upload the CSV file to Google Colab when prompted.
3. Load the dataset using Pandas:

```python
from google.colab import files
import pandas as pd

uploaded = files.upload()

df = pd.read_csv("IMDB Dataset.csv")

print("Dataset shape:", df.shape)
```

**Expected shape:** `(50000, 2)`

## Model Accuracy
To be updated after evaluation.
