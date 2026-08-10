# Lending Club Interest Rate Prediction

A machine learning project that predicts Lending Club loan interest rates based on borrower, user and loan information available when a loan is issued.

This project follows an end-to-end data science workflow, including data cleaning, exploratory data analysis (EDA), feature engineering, data leakage prevention, model training, evaluation, model interpretation, and sensitivity analysis.

## Project Overview

The main question of this project is:

> **Can we predict a borrower's loan interest rate using their financial, credit, and loan information?**

The project builds and compares several machine learning models. It also uses SHAP to explain model predictions and identify which features have the strongest influence on predicted interest rates.

## Dataset

The project uses historical **Lending Club loan data**, with `int_rate` as the target variable.

Important features include:

* FICO score and credit history
* Annual income
* Debt-to-income ratio (DTI)
* Revolving credit utilization
* Loan amount and term
* Credit inquiries and delinquencies
* Employment length
* Home ownership
* Loan purpose
* Verification status
* Credit capacity, depth, activity, delinquency, and exposure variables
* Loan issuance time

The data cleaning process checks missing values, invalid values, duplicate loan IDs, dates, and categorical variables.  

Variables that contain information after a loan was issued, or directly reveal Lending Club's pricing decision, are removed to prevent **data leakage**.

## Methodology

The project follows these main steps:

1. **Data Cleaning** — clean missing values, check important fields, remove duplicate loan IDs, and prepare date and categorical variables.  
2. **Exploratory Data Analysis** — examine data distributions, missing values, loan volume over time, and relationships between important features and interest rates.  
3. **Feature Engineering** — create useful features from borrower, credit, loan, and time information.
4. **Data Leakage Prevention** — remove variables that would not be available when a loan is issued.
5. **Temporal Data Split** — split the data chronologically into training, validation, and test sets.
6. **Model Training** — train and compare a mean baseline, Ridge Regression, XGBoost, CatBoost, and LightGBM.  
7. **Model Selection** — select the best model based on validation RMSE.
8. **Holdout Evaluation** — evaluate the selected model on an untouched chronological test set.
9. **Residual Analysis** — examine prediction errors across different interest-rate ranges.
10. **Model Interpretation** — use SHAP to understand how different features affect predictions.
11. **Sensitive Analysis** — examine how predictions change under different borrower profiles

## Models and Results

Five approaches are compared:

| Model            | Validation MAE | Validation RMSE | Validation R² |
| ---------------- | -------------: | --------------: | ------------: |
| CatBoost         |          2.732 |           3.611 |         0.484 |
| LightGBM         |          2.733 |           3.613 |         0.483 |
| XGBoost          |          2.729 |           3.617 |         0.482 |
| Ridge Regression |          3.096 |           4.101 |         0.334    |
| Mean Baseline    |          4.087 |           5.035 |        -0.003 |

**CatBoost** achieved the best validation performance and was selected as the final model.

On the chronological holdout test set, LightGBM achieved:

* **MAE:** 2.909 percentage points
* **RMSE:** 3.831 percentage points
* **R²:** 0.413

The results show that the tree-based models perform better than Ridge Regression and the mean baseline

## Residual Analysis

Residual analysis is used to examine where the final model performs well and where larger prediction errors occur.

The results show that the model tends to:

- overestimate interest rates for lower-rate loans;
- underestimate interest rates for higher-rate loans; and
- produce larger errors for loans with very high interest rates.

Around 17% of holdout predictions have an absolute error greater than five percentage points.  

These results help show model limitations that may not be clear from overall performance metrics alone.  

## Model Interpretation

SHAP is used to explain the predictions from the CatBoost model and identify the features that have the greatest influence on predicted interest rates.  

The five most important features based on mean absolute SHAP values are:  

1. Loan term
2. FICO score
3. Loan issuance time
4. Debt-to-income ratio
5. Loan purpose

The SHAP analysis also helps show how changes in important numeric features are related to changes in model predictions.  

Feature importance describes how the model behaves and should not be interpreted as a causal relationship.  

## Borrower Rates Simulator

The project includes a borrower-level prediction function that uses borrower and loan characteristics such as:  

* FICO score
* Annual income
* Loan term
* Loan amount
* DTI
* Revolving utilization
* Credit history
* Employment length
* Home ownership
* Loan purpose
* Verification status

The simulator provides:

* predicted annual interest rate;
* estimated monthly payment;
* estimated total interest; and
* estimated total borrowing cost.

Credit variables that are not directly provided by the user are filled using default values calculated from the training data.

## What-If Sensitivity Analysis

The project also examines how model predictions change when individual borrower characteristics are adjusted.  

## Tech Stack

* Python
* Pandas / NumPy
* Scikit-learn
* XGBoost
* CatBoost
* LightGBM
* SHAP
* Matplotlib / Seaborn
* Jupyter Notebook

## Repository Structure

```text
.
├── .gitignore  
├── lending_club_analysis_v2.ipynb  
├── additional_eda_data_quality  
├── average_interest_rate_by_issue_time  
├── model_leaderboard.png  
├── predicted_vs_actual.png  
├── residual_diagnostics.png  
├── shap_summary.png  
├── viz1_fico_vs_rate  
├── viz2_term_vs_rate  
├── viz3_purpose_vs_rate  
├── whatif_analysis.png  
└── README.md
```

## Getting Started

Clone the repository:

```bash
git clone https://github.com/JasonHonghzj/lending-club-interest-rate-prediction.git
cd "lending-club-interest-rate-prediction"
```

Install the required Python packages:

```bash
pip install pandas numpy pyarrow scikit-learn xgboost catboost lightgbm shap matplotlib seaborn jupyter
```

Update the dataset path in the notebook if needed, and then start Jupyter Notebook:

```bash
jupyter notebook
```

## Key Takeaways

This project demonstrates how machine learning can be applied to consumer lending data through a structured and reliable data science workflow.

The main points include:

* checking and cleaning data before modeling;
* preventing data leakage;
* creating useful features from borrower, credit, loan, and time information;
* using chronological data splitting instead of a random split;
* comparing linear and nonlinear models;
* evaluating the final model on an untouched holdout dataset;
* analyzing prediction errors;
* explaining model predictions with SHAP; and
* connecting model predictions with practical borrowing costs and borrower scenarios.

## Limitations

- The model is trained on historical Lending Club data and may not represent current lending conditions.  
- Some factors used in real-world loan pricing may not be available in the dataset.  
- Some credit variables have limited data coverage in earlier years.  
- The borrower simulator uses default values for credit features that are not directly provided by the user.  
- The model has larger prediction errors for some loans with very low or very high interest rates.  
- What-if results show model behavior and should not be interpreted as causal effects or guaranteed rate changes.  

## Disclaimer

This project is created for **educational and analytical purposes only**. The model results should not be considered financial advice, actual lending decisions, or guaranteed interest rates for individual borrowers.
