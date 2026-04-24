# 🎬 Movie Genre Classification using Machine Learning

## Overview

This project is an end-to-end Machine Learning application that predicts the genre of a movie based on its title and description. It uses Natural Language Processing (NLP) techniques and a Logistic Regression model to classify movies into different genres.

The project includes:

* Data preprocessing pipeline
* Feature engineering using TF-IDF
* Model training and evaluation
* Interactive web app using Streamlit

---

## Features

* Predict movie genre from text input
* Displays confidence score
* Shows top 5 predicted genres
* Interactive and user-friendly UI
* Modular and production-style code structure

---

## Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* NLP (TF-IDF)
* Streamlit (for UI)
* Joblib (model saving/loading)

---

## Project Structure

```

movie_genre_classification/
├── data/
│   ├── train_data.txt          # 54 215 labelled movies
│   ├── test_data.txt           # 54 200 unlabelled movies
│   └── test_data_solution.txt  # Ground-truth labels for test set
│
├── notebooks/
│   └── exploration.py          # EDA: genre distribution, length, keywords
│
├── src/
│   ├── data_loader.py          # Parse raw .txt → pandas DataFrames
│   ├── preprocessing.py        # Clean & normalise description text
│   ├── feature_engineering.py  # TF-IDF vectorisation
│   ├── model.py                # Model definitions (LR / SVC / NB)
│   ├── train.py                # Full training pipeline
│   └── evaluate.py             # Metrics, confusion matrix, predictions CSV
│
├── app/
│   └── app.py                  # Flask REST API for live inference
│
├── models/                     # Saved artefacts (auto-created by train.py)
├── outputs/                    # Charts & prediction CSVs
├── requirements.txt
└── README.md


```

---

## Installation

### 1. Clone the repository

```
git clone https://github.com/TwinkleGhosh/CODSOFT_TASK2_Movie_Genre_Classification.git
cd movie-genre-classification
```

### 2. Create virtual environment

```
python -m venv venv
venv\Scripts\activate   # Windows
```

### 3. Install dependencies

```
pip install -r requirements.txt
```

---

## Train the Model

```
python src/train.py
```

This will:

* Train the model
* Save artifacts in `/models` folder

---

## Run the App

### Streamlit App 

```
streamlit run app/streamlit_app.py
```

Then open:

```
http://localhost:8501
```

---

## Example Input

```
Title: Interstellar  
Description: A team travels through a wormhole in space to save humanity.
```

### Output:

* Genre: Sci-Fi
* Confidence: ~63%
* Top Predictions: Sci-Fi, Documentary, Drama...

---

## How It Works

| Step | File | What happens |
|------|------|--------------|
| 1 | `data_loader.py` | Parse ` ::: ` delimited files into DataFrames |
| 2 | `preprocessing.py` | Lowercase → strip HTML → remove punctuation → tokenise → remove stopwords → lemmatise |
| 3 | `feature_engineering.py` | TF-IDF (50k features, unigrams + bigrams, sublinear TF) |
| 4 | `model.py` | Logistic Regression (C=5, saga solver, multinomial) |
| 5 | `train.py` | Orchestrates steps 1-4, saves artefacts |
| 6 | `evaluate.py` | Accuracy, per-genre F1, confusion matrix |
| 7 | `app.py` | Flask API: `/predict`, `/predict_batch`, `/health` |

---

## Model Details

* Algorithm: Logistic Regression
* Feature Extraction: TF-IDF (max_features=50,000)
* Evaluation Metrics:

  * Accuracy
  * Precision
  * Recall
  * F1-score

---

## Future Improvements

* Use advanced NLP models (BERT, Transformers)
* Improve accuracy with hyperparameter tuning
* Add multi-label classification
* Deploy on cloud (Streamlit Cloud / AWS)
* Enhance UI with better design

---

## Author

Twinkle Ghosh

---

## ⭐ If you like this project

