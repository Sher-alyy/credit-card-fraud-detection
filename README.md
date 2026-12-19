# Credit Card Fraud Detection

## Project Overview and Objectives
This project detects fraudulent credit card transactions using machine learning. Fraud is extremely rare (about 0.17% of transactions), so the main objective is to build a model that catches fraud while keeping false alarms low.

## Features and Technologies
- Data exploration and preprocessing (feature scaling)
- Class imbalance handling with SMOTE
- Model comparison: Logistic Regression vs Random Forest
- Evaluation with precision, recall, F1, ROC-AUC and PR-AUC
- Streamlit web app to upload transactions and flag fraud

Technologies: Python, pandas, NumPy, scikit-learn, imbalanced-learn, matplotlib, seaborn, joblib, Streamlit

## Dataset
Credit Card Fraud Detection dataset (ULB) from Kaggle: 284,807 transactions, 492 frauds. The dataset file is not included in this repository because of its size.

## Installation and Setup
```bash
git clone https://github.com/Sher-alyy/credit-card-fraud-detection.git
cd credit-card-fraud-detection
pip install -r requirements.txt
streamlit run app.py
```

## Usage
1. Run the app with `streamlit run app.py`.
2. Upload `sample_transactions.csv` (or any CSV in the same format).
3. The app shows total transactions, number flagged as fraud, the fraud rate and a table of flagged transactions.

**Live Demo:** https://credit-card-fraud-detection-sgdvgbp7jsthyeakas2wrp.streamlit.app/

![App Home](app_home.png)

![App Results](app_results.png)

## System Workflow
Dataset → Scaling (Amount, Time) → Train/Test split (80/20, stratified) → SMOTE on training data → Train models → Evaluate on untouched test set → Save best model → Streamlit app

## Testing and Results
Evaluated on 56,962 test transactions (98 frauds):

| Model | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.058 | 0.918 | 0.109 | 0.970 | 0.725 |
| Random Forest | 0.845 | 0.837 | 0.841 | 0.973 | 0.875 |

Random Forest is the final model: 82 of 98 frauds caught with only 15 false alarms, while Logistic Regression raised 1,458 false alarms.

![Class Distribution](class_distribution.png)
![Confusion Matrices](confusion_matrices.png)
![ROC Curve](roc_curve.png)
![PR Curve](pr_curve.png)

## Challenges and Future Improvements
- Severe class imbalance: accuracy is misleading, so precision, recall and PR-AUC were used.
- SMOTE was applied only to training data to avoid leakage.
- Future work: threshold tuning, XGBoost/LightGBM, model explainability with SHAP, real-time scoring API.

## Conclusion
A Random Forest model trained with SMOTE detects fraud with an F1 score of 0.84 and PR-AUC of 0.875, and is available through a simple Streamlit app.

## References
- Kaggle: Credit Card Fraud Detection (ULB Machine Learning Group)
- scikit-learn documentation
- imbalanced-learn documentation
- Streamlit documentation
