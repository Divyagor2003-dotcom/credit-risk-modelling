# 💳 Credit Risk Modelling using Logistic Regression

This project aims to build a **Credit Risk Classification Model** that predicts whether a loan applicant is likely to be a *good* or *bad* credit risk.  
Using logistic regression, we analyze various customer and financial attributes from the **German Credit Dataset** to estimate the probability of loan default.



## Project Structure

credit_risk_modelling/
│
├── Data/
│ └── german_credit_data.csv # Original dataset
│
├── Notebook/
│ └── credit_risk_model.ipynb # Main analysis and model building
│
├── Results/
│ ├── confusion_matrix.png # Confusion matrix visualization
│ ├── feature_coefficients.png # Feature importance chart
│ └── evaluation_metrics.txt # Accuracy and classification report
│
└── README.md # Project documentation


---

## Objective

#Banks and financial institutions face the challenge of assessing credit risk — determining whether a borrower is likely to default on a loan.  
#This project demonstrates a **data-driven approach** using logistic regression to:

- Identify key factors that influence creditworthiness.  
- Quantify the relationship between customer attributes and loan repayment.  
- Predict the probability of default (bad credit) or repayment (good credit).

---

##Dataset Overview

The dataset contains information about **1,000 loan applicants** and includes attributes such as:

| Feature | Description |
|----------|-------------|
| `checking_status` | Checking account status |
| `duration` | Duration of credit in months |
| `credit_history` | Credit history quality |
| `purpose` | Purpose of loan (e.g., car, education, business) |
| `credit_amount` | Loan amount requested |
| `savings_status` | Savings account status |
| `employment` | Employment duration |
| `age` | Age of applicant |
| `housing` | Type of housing (own, rent, etc.) |
| `job` | Job type |
| `class` | Target variable: **good** (1) or **bad** (0) credit risk |

---

## Data Preprocessing Steps

1. **Encoding Categorical Variables:**  
   Label encoding and one-hot encoding were used to convert non-numeric columns into numeric format suitable for modelling.

2. **Feature Scaling:**  
   Standardization (`StandardScaler`) was applied to numerical columns like `age`, `duration`, and `credit_amount` to normalize ranges.

3. **Train-Test Split:**  
   The dataset was split into **80% training** and **20% testing** while maintaining class proportions (`stratify=y`).

---

## Model Building

A **Logistic Regression** model was trained using scikit-learn:

```python
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

| Metric           | Value |
| ---------------- | ----- |
| Precision (Good) | 0.78  |
| Recall (Good)    | 0.81  |
| F1-score (Good)  | 0.80  |


|                 | Predicted Bad | Predicted Good |
| --------------- | ------------- | -------------- |
| **Actual Bad**  | 28            | 32             |
| **Actual Good** | 26            | 114            |

The model performs well at identifying good credit applicants, though there’s moderate overlap between classes.

Feature Interpretation

Feature coefficients from logistic regression show which factors increase or decrease the likelihood of good credit:

Positive coefficients → increase probability of good credit

Negative coefficients → decrease probability of good credit

For example:

Higher checking account balance and stable employment positively influence creditworthiness.

Certain loan purposes (like education) had a negative coefficient, possibly due to higher risk associated with student borrowers.

Logistic regression provides an interpretable baseline for credit scoring.

Financial behavior and employment stability are strong indicators of repayment ability.

The model achieves decent accuracy with relatively simple preprocessing — ideal as a first-stage risk classifier.

Author

Divya Gor
This project was built as part of my learning and portfolio development in applied data analytics for finance.