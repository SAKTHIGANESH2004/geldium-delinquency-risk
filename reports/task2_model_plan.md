# Task 2 — Predictive Modeling Plan

## Model Logic

**Chosen model:** Logistic Regression (primary), with a Decision Tree considered as a complementary, rules-based tool.

Logistic Regression predicts the probability (0–1) that a customer becomes delinquent, using a threshold (e.g., 0.5) to classify each customer as high-risk or low-risk.

### Top 5 Input Features

| Feature | Why It Contributes |
|---|---|
| Debt-to-Income Ratio | Strongest single predictor identified in EDA |
| Credit Utilization | High usage relative to limit signals financial strain |
| Missed Payments (6-month history) | Engineered into missed/late counts and longest missed streak |
| Employment Status | Unstable income reduces repayment reliability |
| Income | Foundational measure of repayment capacity |

### Pipeline

1. **Ingest** customer record
2. **Clean** — standardize Employment_Status, impute missing values, cap Credit_Utilization
3. **Engineer features** — convert 6-month payment history into summary stats
4. **Score** — logistic function combines weighted features into a probability
5. **Classify** — threshold converts probability into High-Risk / Low-Risk
6. **Output** to Collections team with top contributing factors

## Model Justification

Logistic Regression was selected over Decision Tree and Neural Network because:

- **Interpretability** — every risk score traces back to specific, named factors, which matters for regulatory and customer-facing explainability
- **Regulatory fit** — industry standard for credit scoring under fair-lending requirements (e.g., ECOA)
- **Dataset size** — Geldium's 500-customer dataset is too small to benefit from a Neural Network's added complexity, which also operates as a "black box"

| Model | Strengths | Trade-offs |
|---|---|---|
| Logistic Regression | Transparent, fast, industry-standard | Assumes roughly linear relationships |
| Decision Tree | Simple if-then rules, intuitive | Prone to overfitting on small datasets |
| Neural Network | Captures complex patterns | Black box, needs much more data |

## Evaluation Strategy

### Metrics

| Metric | Why It Matters |
|---|---|
| Precision | Avoids wasting Collections resources on false alarms |
| Recall | Most critical — missing a true at-risk customer means a missed intervention |
| F1 Score | Balances precision and recall |
| AUC-ROC | Ranks customers by risk independent of threshold |
| Accuracy | Reported for completeness only — **not** relied on alone due to class imbalance (16% delinquent) |

### Fairness & Bias Checks

- **Subgroup performance** — Recall/Precision calculated separately by Location, Employment_Status, Age band
- **Disparate impact check** — compare flagged proportion vs. actual delinquency rate per group
- **Proxy variable review** — confirm Location isn't silently encoding a protected characteristic

## Actual Test Results (Honest Finding)

Models were trained and evaluated using `src/model.py` with 5-fold stratified cross-validation:

| Model | AUC-ROC (5-fold CV mean) |
|---|---|
| Logistic Regression | ~0.47 |
| Random Forest | ~0.41–0.44 |

**This is at or below random-guess level (0.5).** Individual feature correlations with the delinquency outcome were also all near zero (under 0.05 in magnitude).

This is reported as an honest, important finding rather than glossed over: **the current dataset does not yet contain a strong enough signal for reliable production deployment.** Before scaling this model, Geldium should validate against real historical data and consider richer features (transaction-level data, payment timing, external credit bureau data).

---
*See `src/model.py` for the full implementation, including cross-validation and fairness check code.*
