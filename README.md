# Text Classification of Customer Reviews

**Georgetown MSBA — OPAN 6609: Text Analytics**

## Overview

This project trains and evaluates supervised machine learning models to classify hotel customer reviews as positive or negative. Using a dataset of 2,500 reviews, it compares two text vectorization approaches (Bag-of-Words and TF-IDF) paired with three classification algorithms to determine the best-performing combination.

## Dataset

- **Source:** `customer_reviews.csv` — 2,500 hotel customer reviews with star ratings (1–5)
- **Target:** Binary label `pos_rev` — positive (rating ≥ 4) or negative (rating < 4)
- **Train/Test Split:** 80/20

## Methods

### Text Vectorization
| Method | Description |
|---|---|
| `CountVectorizer` | Bag-of-words: counts raw word occurrences per document |
| `TfidfVectorizer` | TF-IDF: weights words by frequency in a document relative to their frequency across all documents |

### Classification Algorithms
- **Logistic Regression**
- **Naive Bayes** (Multinomial)
- **SGD Classifier** (log-loss)

## Results

### CountVectorizer

| Model | Accuracy | F1 | Precision | Recall |
|---|---|---|---|---|
| Logistic Regression | 0.80 | 0.84 | 0.82 | 0.86 |
| **Naive Bayes** | **0.80** | **0.85** | **0.80** | **0.90** |
| SGD Classifier | 0.78 | 0.83 | 0.83 | 0.82 |

### TfidfVectorizer

| Model | Accuracy | F1 | Precision | Recall |
|---|---|---|---|---|
| Logistic Regression | 0.78 | 0.84 | 0.78 | 0.92 |
| Naive Bayes | 0.64 | 0.78 | 0.64 | 1.00 |
| SGD Classifier | 0.79 | 0.84 | 0.81 | 0.88 |

**Best model: Naive Bayes + CountVectorizer** — highest F1 score (0.85) with a strong balance of precision and recall.

## Key Findings

- `CountVectorizer` outperformed `TfidfVectorizer` across nearly all model/metric combinations for this dataset.
- Naive Bayes is particularly well-suited for bag-of-words text classification due to its conditional independence assumption aligning well with word count features.
- TF-IDF Naive Bayes degraded significantly (accuracy: 0.64), likely because the IDF weighting suppresses the frequency signals that Naive Bayes relies on.

## Prediction Function

The notebook defines a `textclass_pred()` function that accepts any open-ended text string and returns a sentiment prediction with confidence score using the best-performing model:

```python
textclass_pred("Good coffee!")
# → 'This review is predicted to be POSITIVE with 70.4% confidence.'

textclass_pred("The service was terrible!")
# → 'This review is predicted to be NEGATIVE with 81.9% confidence.'
```

## Potential Improvements

- N-gram features (bigrams, trigrams) to capture phrases
- Text preprocessing: lemmatization, stemming, stopword removal
- Additional engineered features: review length, punctuation counts
- Class imbalance handling
- Hyperparameter tuning via cross-validation

## Tech Stack

- Python, Jupyter Notebook
- pandas, NumPy
- scikit-learn (`CountVectorizer`, `TfidfVectorizer`, `LogisticRegression`, `MultinomialNB`, `SGDClassifier`)
- seaborn, matplotlib

## Files

| File | Description |
|---|---|
| `assignment_3.ipynb` | Main notebook with full analysis |
| `assignment_3.html` | Rendered HTML export of the notebook |
| `customer_reviews.csv` | Dataset of 2,500 hotel customer reviews |

---

*README written with the assistance of [Claude Code](https://claude.ai/code) by Anthropic.*
