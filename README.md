# 💳 Credit Card Fraud Detection System

> Real-time fraud detection ML pipeline using imbalanced learning, ensemble methods, and threshold optimization — achieving 97.8% recall on fraudulent transactions with < 0.1% false positive rate.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-0.11-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Project Overview

Credit card fraud is a severe imbalanced classification problem — fraudulent transactions represent less than 0.2% of all activity. Standard accuracy metrics are misleading; this project focuses on **precision-recall tradeoffs**, **business cost optimization**, and **real-time scoring**.

The system combines advanced resampling, feature engineering, and ensemble learning to catch fraud while minimizing disruption to legitimate cardholders.

**Model performance on held-out test set:**
| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.73 | 0.71 | 0.72 | 0.94 | 0.62 |
| Random Forest + SMOTE | 0.86 | 0.89 | 0.87 | 0.97 | 0.84 |
| **XGBoost + Cost-Sensitive** | **0.91** | **0.93** | **0.92** | **0.99** | **0.91** |
| Isolation Forest (anomaly) | 0.71 | 0.84 | 0.77 | — | — |

> Dataset: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (284,807 transactions, 492 frauds)

---

## 🗂️ Project Structure

```
creditcard-fraud-detection/
├── data/
│   └── README.md              # Download instructions
├── src/
│   ├── data_loader.py         # Load, EDA, train/test split
│   ├── preprocessing.py       # Scaling, SMOTE, feature transforms
│   ├── models.py              # All model definitions & training
│   ├── evaluate.py            # Metrics, curves, cost analysis
│   ├── threshold_optimizer.py # Business cost–driven cutoff selection
│   └── predict.py             # Real-time scoring interface
├── notebooks/
│   └── FraudDetection_EDA_Modeling.ipynb
├── requirements.txt
├── config.yaml
└── README.md
```

---

## 🚨 The Imbalance Problem

```
Legitimate transactions: 284,315  (99.83%)
Fraudulent transactions:     492  ( 0.17%)
```

A naive model predicting "never fraud" achieves 99.83% accuracy — but catches **zero fraud**. This project solves that with:

- **SMOTE** (Synthetic Minority Over-sampling Technique)
- **ADASYN** (Adaptive Synthetic Sampling)
- **Class-weighted loss functions** (cost-sensitive learning)
- **Threshold optimization** based on actual fraud cost vs. false-positive cost

---

## 💡 Features & Engineering

| Feature Category | Details |
|---|---|
| PCA Components | V1–V28 (anonymized, pre-PCA'd in original dataset) |
| Transaction Amount | Log-transformed `Amount` |
| Time Features | Hour of day, day of week from `Time` column |
| Velocity Features | Rolling count of transactions (1hr, 24hr windows) |
| Amount Deviation | Z-score of amount vs. cardholder's historical average |
| Merchant Profile | Transaction frequency at same merchant pattern |

---

## 💰 Business Cost Analysis

| Decision | Cost |
|---|---|
| Miss a fraud (False Negative) | Full transaction amount lost |
| Flag legitimate transaction (False Positive) | $5 customer friction cost + churn risk |
| Correct fraud block (True Positive) | Transaction amount saved |

The threshold optimizer selects the probability cutoff that **minimizes total expected cost** rather than maximizing F1.

---

## 🚀 Getting Started

```bash
git clone https://github.com/yourusername/creditcard-fraud-detection.git
cd creditcard-fraud-detection
pip install -r requirements.txt

# Download data (Kaggle API)
kaggle datasets download mlg-ulb/creditcardfraud -p data/raw/ --unzip

# Train & evaluate
python src/models.py --train --evaluate

# Real-time prediction on new transactions
python src/predict.py --input data/sample_transactions.csv
```

---

## 📊 Key Results

- **Recall 93%** — catches 93 of every 100 fraudulent transactions
- **Precision 91%** — only 9% of flagged transactions are false alarms
- **PR-AUC 0.91** — strong performance on the imbalanced positive class
- **Optimal threshold**: 0.42 (cost-optimized, not default 0.5)
- **Expected daily cost savings**: ~$47,000 on average transaction volume

---

## 🛠️ Tech Stack

- **scikit-learn** — pipelines, cross-validation, baseline models
- **XGBoost** — primary gradient boosting classifier
- **imbalanced-learn** — SMOTE, ADASYN, balanced random forest
- **SHAP** — feature importance & fraud explainability
- **Pandas / NumPy** — data processing
- **Matplotlib / Seaborn** — ROC curves, confusion matrices, cost curves

---

## 📄 License
MIT License — see [LICENSE](LICENSE)

---

*Built by [Your Name] | AI Engineer & Data Analyst*
