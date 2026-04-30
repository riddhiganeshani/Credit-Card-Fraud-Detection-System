# 🛡 FraudShield — Credit Card Fraud Detection System

> End-to-end ML pipeline: synthetic data → SMOTE rebalancing → ensemble models → Flask web dashboard with live scoring.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)](https://flask.palletsprojects.com)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange.svg)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-red.svg)](https://xgboost.readthedocs.io)

---

## 📌 Problem Statement

Credit card fraud costs the global economy **$32 billion+ per year**. Banks need systems that:
- Detect fraud **in real time** with high recall
- Handle extreme **class imbalance** (fraud < 1–2 % of transactions)
- Provide **explainability** to analysts

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate data + train models (run once)
python main.py

# 3. Launch web dashboard
python app.py

# 4. Open browser
# http://127.0.0.1:5000
```

---

## 🗂 Project Structure

```
Credit-Card-Fraud-Detection/
├── data/                  # Generated synthetic dataset
├── src/
│   ├── generate_data.py   # Synthetic data generator
│   └── train_model.py     # Training pipeline + charts
├── models/                # Saved models (pkl files)
├── outputs/               # metrics.json, sample_predictions.json
├── images/                # All generated charts (PNG)
├── templates/
│   └── index.html         # Web dashboard
├── static/
│   └── images/            # (symlink → images/)
├── app.py                 # Flask web server
├── main.py                # One-shot: generate + train
└── requirements.txt
```

---

## 🧠 ML Pipeline

| Step | Detail |
|------|--------|
| Dataset | 10,000 synthetic transactions, ~2% fraud |
| Preprocessing | StandardScaler on continuous features |
| Imbalance handling | **SMOTE** (Synthetic Minority Over-sampling) |
| Models | Logistic Regression · Random Forest · **XGBoost** |
| Evaluation | ROC-AUC, Avg Precision, F1, Confusion Matrix |

---

## 📊 Dashboard Features

- **Overview stats** — total, fraud count, amounts
- **Model metrics** — ROC-AUC, precision, recall, F1 for all 3 models
- **8 analysis charts** — viewable in a lightbox gallery
- **Live feed** — simulated real-time transaction scoring
- **Single-transaction scorer** — enter values → instant prediction
- **Transaction table** — filterable by status

---

## 📈 Results (typical)

| Model | ROC-AUC | Avg Precision | F1 (Fraud) |
|-------|---------|---------------|------------|
| Logistic Regression | ~0.96 | ~0.82 | ~0.80 |
| Random Forest | ~0.99 | ~0.96 | ~0.93 |
| **XGBoost** | **~0.99** | **~0.97** | **~0.94** |

---

## 🔑 Key Concepts Demonstrated

- **Class imbalance** with SMOTE
- **Precision-recall trade-off** analysis
- **Feature importance** explainability
- **REST API** for model serving (Flask)
- **Interactive dashboard** with live simulation

---

## 💼 Interview Talking Points

1. Why SMOTE over random oversampling?
2. Why use ROC-AUC AND Avg Precision? (hint: imbalanced data)
3. What features are most predictive of fraud?
4. How would you deploy this at scale? (hint: Kafka + Redis)
5. How do you handle concept drift?

---

## 🛠 Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `XGBoost` · `imbalanced-learn` · `Matplotlib` · `Seaborn` · `Flask` · `HTML/CSS/JS`

---

*Built for placement portfolio — demonstrates DS/ML/MLOps skills end-to-end.*
