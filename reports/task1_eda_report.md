# Task 1 — Exploratory Data Analysis Report

**Dataset:** Geldium customer delinquency dataset (500 customers, 19 fields)

## Dataset Overview

- **500 customer records**, 19 columns covering demographics, financials, employment, and 6-month payment history
- **Target variable:** `Delinquent_Account` (0 = not delinquent, 1 = delinquent)
- **Delinquency rate:** 16% (80 of 500 customers) — a moderately imbalanced dataset

## Missing & Inconsistent Data

| Column | Issue | Count |
|---|---|---|
| Income | Missing values | 39 rows (7.8%) |
| Loan_Balance | Missing values | 29 rows (5.8%) |
| Credit_Score | Missing values | 2 rows (0.4%) |
| Employment_Status | Inconsistent labels (`EMP`, `Employed`, `employed`) | 158 rows affected |
| Credit_Utilization | Suspicious floor value (0.05), values exceeding 100% | 9+ rows |
| Debt_to_Income_Ratio | Suspicious floor value (0.10) | 14 rows |

## Data Quality Summary

The dataset is largely complete but contains several quality issues that needed resolution before modeling:

1. **Employment_Status inconsistency** — the same category ("employed") appeared in three different text formats, which would cause a model to treat them as separate groups.
2. **Missing values** in Income (7.8%) and Loan_Balance (5.8%) required imputation — both are financially meaningful fields.
3. **Suspicious placeholder values** in Credit_Utilization and Debt_to_Income_Ratio suggested data entry defaults rather than real observations.

## Risk Indicators Identified

| Risk Indicator | Finding |
|---|---|
| High Debt-to-Income Ratio | Customers above 43% DTI default at 21.7% vs. 15.4% baseline — the clearest signal in the dataset |
| Employment Status | Unemployed customers default at 19.4% vs. 16.3% (employed) and 11.5% (retired) |
| Payment history pattern | Consecutive missed/late months in Month_1–Month_6 are a moderate watch-list signal |

## Surprising / Unexpected Findings

- **Credit Score was not a reliable predictor in this dataset** — delinquent customers averaged 591, non-delinquent averaged 575, nearly identical. This challenged the standard assumption that credit score is a primary risk driver.
- Some customers with very high credit scores (800+) were still delinquent, suggesting delinquency in this dataset may reflect sudden life events rather than chronic credit behavior.
- Missed-payment counts did not move consistently with delinquency status, likely due to the modest sample size.

## Handling Strategy

| Variable | Method | Justification |
|---|---|---|
| Income | Median imputation | Right-skewed distribution with high earners; median avoids distortion |
| Loan_Balance | Median imputation | Wide range ($1,500–$99,000); median is more representative |
| Credit_Score | Mean imputation | Only 2 missing values; near-normal distribution |
| Employment_Status | Standardize labels | Data cleaning, not imputation — merge inconsistent text into one category |

---
*See `src/data_cleaning.py` and `src/eda.py` for the corresponding code implementation.*
