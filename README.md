# ChurnGuard: Predicting Telecom Customer Churn

A supervised machine learning project that predicts which telecom customers are likely to leave, so the company can act before they do.

## Problem

Customer churn is costly: losing a customer usually costs more than retaining one. Given a customer's profile and service usage, the goal is to predict whether they will churn (`Yes` / `No`).

This is a **binary classification** problem with moderately imbalanced classes (73.5% stay, 26.5% churn).

## Dataset

- **Source:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/denisexpsito/telco-customer-churn-ibm)
- **Size:** 7,032 customers
- **Target:** `Churn`
- **Features:** demographics, services (internet, phone, streaming...), contract type, payment method, monthly and total charges, tenure, and ticket counts (`numAdminTickets`, `numTechTickets`)

## Methodology

1. **Data loading** with `kagglehub` and `pandas`
2. **Exploratory data analysis (EDA)**: churn by contract, tenure, charges, internet service
3. **Cleaning**: `TotalCharges` converted to numeric, `customerID` dropped, target encoded as 0/1
4. **Stratified train/test split** (80/20) to keep the 73/27 class ratio
5. **Scikit-learn Pipeline**: `StandardScaler` for numeric columns and `OneHotEncoder` for categorical columns, which avoids data leakage
6. **Model comparison**: Logistic Regression, Random Forest, Gradient Boosting
7. **Class imbalance handling**: class weights (no synthetic data, so evaluation is on real customers only)
8. **Hyperparameter tuning**: `GridSearchCV` (5-fold, F1 score) on Gradient Boosting
9. **Evaluation** on the held-out test set, then feature importance analysis

## Results

| Model | Recall | Precision | F1 | AUC |
|---|---|---|---|---|
| Logistic Regression | 0.86 | 0.61 | 0.71 | 0.920 |
| Random Forest | 0.67 | 0.74 | 0.71 | 0.916 |
| Gradient Boosting (baseline) | 0.70 | 0.74 | 0.72 | 0.926 |
| **Gradient Boosting (tuned + class weights)** | **0.88** | 0.64 | **0.74** | **0.927** |

*Metrics are for the churn class (1) on the test set (1,407 customers). A model that always predicts "No" would reach 73.5% accuracy and detect no churner.*

**Final model:** Gradient Boosting with `learning_rate=0.05`, `max_depth=4`, `n_estimators=200`, trained with balanced sample weights.

**Confusion matrix (test set):** it detects 328 of 374 churners and misses 46. It also raises 187 false alarms, an acceptable trade-off since contacting a loyal customer costs far less than losing one.

## Key insights

The most important predictors of churn are:

1. **Number of technical tickets**: repeated technical problems are the strongest warning signal
2. **Tenure**: new customers are the most at risk
3. **Contract type**: one- and two-year contracts are associated with much lower churn than month-to-month
4. **Total and monthly charges**
5. **Fiber optic service** and **electronic check payment** are associated with higher churn

**Business recommendations:**
- Proactively contact customers after their 2nd technical ticket
- Set up an onboarding program for new customers
- Offer incentives to move month-to-month customers to longer contracts
- Investigate service quality on fiber optic

## Limitations

- Precision is about 0.64: some customers flagged as at risk would not actually leave
- Some churn drivers (competitor offers, life events) are not in the data
- Feature importance shows association, not causation
- The decision threshold (0.5) could be tuned to match the company's retention budget

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, joblib, Google Colab

## How to run

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install pandas numpy matplotlib scikit-learn joblib kagglehub openpyxl
jupyter notebook churn_prediction.ipynb
```

### Use the saved model

```python
import joblib
import pandas as pd

model = joblib.load("churn_model.pkl")

# new_customer: a DataFrame with the same raw columns as the training data
# (without customerID and Churn)
proba = model.predict_proba(new_customer)[:, 1]
print("Churn probability:", proba)
```

The saved pipeline includes preprocessing, so raw data can be passed directly.

## Project structure

```
├── churn_prediction.ipynb   # full notebook (EDA, modeling, evaluation)
├── churn_model.pkl          # trained pipeline (preprocessing + model)
└── README.md
```

## Author

<Mohamed Rahmani> | [GitHub](https://github.com/Ra7mani) | [LinkedIn](https://www.linkedin.com/in/mohamed-rahmani-4947b3258/)
    