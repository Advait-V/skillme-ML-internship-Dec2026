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

## Model Performance

- Algorithm: Logistic Regression
- Feature Extraction: CountVectorizer (Bag of Words)
- Maximum Features: 10,000
- Training Samples: 40,000
- Testing Samples: 10,000
- Test Accuracy: **88.10%**

### Classification Results

| Metric | Negative | Positive |
|---|---:|---:|
| Precision | 0.88 | 0.88 |
| Recall | 0.88 | 0.88 |
| F1-score | 0.88 | 0.88 |

### Stretch Goal: Stop Word Removal

| Experiment | Accuracy |
|---|---:|
| Without stop word removal | 88.10% |
| With stop word removal | 87.61% |

Removing English stop words resulted in a slight decrease in accuracy.

### Conclusion

The Logistic Regression model achieved 88.10% test accuracy on 10,000 unseen IMDB reviews. The experiment demonstrated how Bag of Words converts text into numerical features and how traditional machine learning can perform sentiment classification.

The model also struggled with contextual expressions such as "not bad at all", highlighting a limitation of the Bag of Words approach.
