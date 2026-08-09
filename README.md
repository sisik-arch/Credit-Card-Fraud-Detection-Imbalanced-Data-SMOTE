# Credit-Card-Fraud-Detection-Imbalanced-Data-SMOTE
Handling extreme class imbalance in credit card fraud detection using Random Undersampling and SMOTE. Logistic Regression &amp; Decision Tree models with detailed evaluation on the classic Kaggle credit card fraud dataset.


# Credit Card Fraud Detection – Handling Imbalanced Data with SMOTE & Undersampling

## Project Overview
This repository demonstrates practical techniques to handle **extreme class imbalance** in credit card fraud detection.  
We use the famous Kaggle Credit Card Fraud Detection dataset and apply:

- Random Undersampling
- SMOTE (Synthetic Minority Over-sampling Technique)

Models evaluated:
- Logistic Regression
- Decision Tree Classifier

## Dataset
- **Source**: [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Shape**: 284,807 rows × 31 columns
- **Target**: `Class` (0 = Legitimate, 1 = Fraud)
- **Class Distribution**:
  - Legitimate: 284,315
  - Fraud: 492 (≈ 0.172%)

> Note: Features V1–V28 are the result of PCA transformation. `Time` column was dropped as it does not contribute meaningfully to the prediction.

## Techniques Used
1. **Random Undersampling** of the majority class
2. **SMOTE** oversampling of the minority class (applied only on training data)
3. Feature Scaling using `StandardScaler`
4. Train-Test Split (70:30)

## Models & Results Summary

| Technique              | Model               | Accuracy | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) |
|------------------------|---------------------|----------|-------------------|----------------|------------|
| Undersampling          | Logistic Regression | ~0.93    | High              | High           | High       |
| SMOTE                  | Logistic Regression | ~0.98    | Low               | High (~0.92)   | Low        |
| SMOTE                  | Decision Tree       | ~0.997   | Moderate          | ~0.77          | Moderate   |

> Key Insight: SMOTE significantly improves recall of the minority (fraud) class, which is critical in fraud detection.

## Project Structure
