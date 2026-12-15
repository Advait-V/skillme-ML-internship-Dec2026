# Week-02 – TF-IDF and Model Optimization

## Overview
In Week 2, the IMDB Movie Review Sentiment Analysis project was enhanced using TF-IDF vectorization and different machine learning algorithms. The objective was to improve upon the Week 1 baseline model and explore model evaluation and hyperparameter tuning.

## Objectives
- Implement TF-IDF vectorization.
- Experiment with unigrams and bigrams.
- Compare Logistic Regression and Multinomial Naive Bayes.
- Evaluate models using accuracy, precision, recall and F1-score.
- Analyze model predictions using a confusion matrix.
- Identify important positive and negative sentiment features.
- Perform error analysis.
- Optimize model hyperparameters using GridSearchCV.

## Models Implemented

| Model | Accuracy |
|---|---:|
| TF-IDF + Logistic Regression | 89.99% |
| TF-IDF + Bigrams + Logistic Regression | 90.04% |
| TF-IDF + Multinomial Naive Bayes | 86.56% |
| Tuned TF-IDF + Logistic Regression | **91.90%** |

## Hyperparameter Tuning
GridSearchCV was used with 3-fold cross-validation to tune:

- `C`: Regularization strength parameter of Logistic Regression.
- `min_df`: Minimum document frequency for TF-IDF features.

The search evaluated six parameter combinations using F1-score as the selection metric.

## Results
The best tuned model achieved:

- Accuracy: **91.90%**
- F1-score: **91.94%**

Compared with the Week 1 baseline accuracy of 88.10%, the tuned model improved accuracy by 3.80 percentage points.

## Evaluation and Analysis
The project includes:
- Classification report
- Confusion matrix
- Top 15 positive and negative features
- Incorrect prediction analysis
- Model comparison

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF
- Logistic Regression
- Multinomial Naive Bayes
- GridSearchCV
- Matplotlib
- Joblib

## Files
- `Week2_TFIDF_Optimization.ipynb` – Complete Week 2 implementation and experiments.

## Key Learning Outcomes
Learned how TF-IDF represents text, how n-grams capture word combinations, how different classifiers perform on text data, and how hyperparameter tuning can improve model performance.

---
**Project:** IMDB Movie Review Sentiment Analysis  
**Week:** 2 – TF-IDF and Model Optimization
