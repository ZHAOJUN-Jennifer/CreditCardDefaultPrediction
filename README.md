# Credit Card Default Prediction

This project builds a machine learning model to predict whether a credit card client will default on their payment next month. It is a typical **credit risk** problem faced by banks and financial institutions.

## 1. Project Overview

- **Goal**: Predict the probability that a customer will default on their credit card payment next month.
- **Business Context**: Early identification of high-risk customers helps banks:
  - Adjust credit limits
  - Design targeted collections strategies
  - Improve overall portfolio risk management
- **ML Techniques**: Logistic Regression baseline with a clear, interpretable pipeline (later extend to tree-based models such as Random Forest / XGBoost).

## 2. Dataset

- **Source**: Default of Credit Card Clients Dataset (publicly available on Kaggle).
    -https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset
- **Rows**: ~30,000 customers  
- **Target variable**: `default` (1 = default next month, 0 = no default)
- **Features examples**:
  - Demographics: age, sex, education, marital status
  - Credit info: credit limit, history of payment
  - Billing & payment history: past 6 months

> Note: Raw data is **not** committed to this repo. Please download the CSV file from Kaggle and place it under `data/raw/`.

## 3. Methodology

### 3.1 Data Preprocessing

- Drop ID-like columns that do not carry predictive power (e.g. `ID`)
- Rename target column to `default`
- Handle missing values
- Basic sanity checks and type conversions
- Train / validation / test split with stratification

### 3.2 Modeling

- Baseline model:
  - **Logistic Regression**
  - `class_weight="balanced"` to handle class imbalance
  - Standardization of numeric features
- Evaluation metrics:
  - Accuracy
  - Precision, Recall, F1-score
  - ROC AUC
- Error analysis on misclassified cases (especially false negatives).

## 4. Results (to be updated)

This section will summarize the performance of different models:

| Model               | Accuracy | F1-score | ROC AUC |
|---------------------|----------|----------|---------|
| Logistic Regression |   ...    |   ...    |   ...   |

Example plots (stored under `reports/figures/`):

- ROC curve
- Confusion matrix
- Feature importance / coefficients

## 5. How to Run

### 5.1 Environment

```bash
git clone https://github.com/<your-username>/credit-card-default-prediction.git
cd credit-card-default-prediction

pip install -r requirements.txt
