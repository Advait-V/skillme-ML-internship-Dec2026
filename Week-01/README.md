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
Source: Kaggle – IMDB Dataset of 50K Movie Reviews

Total reviews: 50,000

Features: Review, Sentiment

Classes: Positive and Negative

File format: CSV

Dataset Setup

The dataset is not included in this repository due to its file size.

Download IMDB Dataset.csv from the Kaggle link above.

Upload the CSV file to Google Colab when prompted.

Load the dataset using Pandas:

from google.colab import files
import pandas as pd

uploaded = files.upload()

df = pd.read_csv("IMDB Dataset.csv")

print("Dataset shape:", df.shape)

Expected shape: (50000, 2)

## Model Accuracy
To be updated after evaluation.
