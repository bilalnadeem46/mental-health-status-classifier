# Mental Health Status Classifier

A multiclass NLP text classification model that predicts a person's mental-health status from what they write, deployed as a Streamlit web application.

**Live app:** https://mental-health-status-classifier.streamlit.app

> **Disclaimer:** This is an academic project for learning purposes. It is **not** a clinical or diagnostic tool. If you or someone you know is struggling, please contact a mental-health professional or a local helpline ([findahelpline.com](https://findahelpline.com)).

---

## Overview

The model takes a piece of text as input and predicts one of **7 classes** together with a confidence score:

`Normal` · `Depression` · `Suicidal` · `Anxiety` · `Stress` · `Bipolar` · `Personality disorder`

The project covers the full NLP pipeline:

1. Data-quality checks and cleaning
2. Text preprocessing
3. TF-IDF feature extraction
4. Training and comparing three classification models
5. Evaluation with accuracy, precision, recall, F1-score and confusion matrices
6. Handling class imbalance
7. Data augmentation for short-text robustness
8. Deployment as a web application

---

## Dataset

| | |
|---|---|
| Source | [Kaggle: Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health) |
| Input | `statement`: the text of the post |
| Target | `status`: one of 7 classes |
| Samples | 53,043 raw, **50,354 after cleaning** |
| Class imbalance | The largest class (Normal, 16,351) is 13.6× the smallest (Personality disorder, 1,201) |

![Class distribution](figures/01_class_distribution_raw.png)

The dataset is not included in this repository because of its size. Download it from Kaggle and place it at `data/Combined Data.csv` to re-run the notebook.

---

## Methodology

### 1. Data cleaning
- Removed 362 missing texts and 1,588 duplicate rows.
- Removed 18 texts with conflicting labels.
- Removed rows that became empty or duplicated after preprocessing.
- Removed 51 length outliers.

### 2. Text preprocessing
Lowercasing, URL and @mention removal, contraction expansion, removal of numbers, punctuation and emojis, normalisation of elongated words and slang, stop-word removal (**keeping negations and pronouns** such as *not*, *I*, *my*), and lemmatisation.

| Before | After |
|---|---|
| I can’t sleep AGAIN 😩... my exam’s tomorrow & I’m sooo worried!! @sara #anxiety | i not sleep my exam tomorrow i soo worry anxiety |

### 3. Feature extraction
TF-IDF vectorisation with unigrams and bigrams (50,000 features), fitted on the training data only. The data is split 80/20 into training and test sets with a stratified split (40,283 training / 10,071 test samples).

### 4. Models
- Multinomial Naive Bayes
- Logistic Regression (balanced class weights)
- Linear SVM (calibrated to output probabilities)

---

## Results

Results on the held-out test set. Precision, recall and F1 are macro averages, so every class counts equally.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Multinomial Naive Bayes | 0.672 | 0.738 | 0.515 | 0.550 |
| **Logistic Regression** | **0.741** | 0.685 | **0.705** | **0.693** |
| Linear SVM | 0.746 | 0.754 | 0.651 | 0.688 |

Logistic Regression was selected because it has the best macro F1-score and the highest recall on the minority classes.

![Confusion matrices](figures/06_confusion_matrices.png)

**Class imbalance:** balanced class weights raised recall for the minority classes:
- Personality disorder: 41% → 60%
- Stress: 37% → 57%
- Bipolar: 64% → 72%

**Short-text robustness:** Normal texts in the dataset are much shorter than the other classes (a median of 6 words versus 50–78), so the model learned that short text means Normal. To fix this, we augmented the training data with 41,196 sentence chunks taken from the longer posts.

| Evaluation | Original model | Augmented model (deployed) |
|---|---|---|
| Full test set accuracy | 0.741 | 0.733 |
| Short-text test accuracy | 0.590 | 0.612 |
| New unseen sentences | 4 / 10 | 7 / 10 |

---

## Web application

The Streamlit app lets users:
- enter text or pick an example;
- see the predicted class with a confidence score;
- see a probability chart for all 7 classes;
- see the key words that influenced the prediction;
- get a warning when confidence is below 50%, and a helpline message for Suicidal predictions.

---

## Project structure

```
├── app.py                                  # Streamlit web application
├── preprocessing.py                        # Text cleaning function (shared by notebook and app)
├── requirements.txt                        # Pinned library versions
├── Mental_Health_Status_Classifier.ipynb   # Full notebook: EDA, training, evaluation
├── models/
│   ├── model.pkl                           # Trained classification model
│   ├── vectorizer.pkl                      # Fitted TF-IDF vectorizer
│   └── meta.json                           # Model name and metrics
└── figures/                                # Charts used in the report
```

---

## Run locally

```bash
git clone https://github.com/<your-username>/mental-health-status-classifier.git
cd mental-health-status-classifier
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. Use Python 3.13, the version the model was trained with.

---

## Limitations and future work

**Limitations**
- Negation: *"I am not depressed"* can still be predicted as Depression.
- Sarcasm and idioms.
- English only.
- Labels come from online communities, not clinicians.

**Future work**
- Contextual embeddings and transformer models such as BERT.
- Multilingual support, including Urdu.

---

## Author

Muhammad Bilal

NLP Semester Project, December 2026

