# Geldium Delinquency Risk Prediction

End-to-end data analytics project completed as part of the **TCS Data Analytics Job Simulation (Forage)**. Simulates the role of a data analyst at Tata iQ, helping a fictional financial services client (Geldium) understand and predict customer delinquency risk.

## Project Overview

Geldium wants to know which customers are likely to miss loan payments, so its Collections team can act proactively instead of reactively. This project walks through that problem end-to-end: from raw, messy data to a business-ready recommendation and a proposed AI system design.

## Project Structure

```
geldium-delinquency-risk/
├── data/
│   └── delinquency_dataset.xlsx       # Source dataset (500 customers, 19 fields)
├── notebooks/
│   └── geldium_analysis.ipynb         # Full analysis notebook (all 4 tasks)
├── src/
│   ├── data_cleaning.py               # Missing value & inconsistency handling
│   ├── eda.py                         # Exploratory data analysis functions
│   ├── model.py                       # Model training & evaluation
│   └── utils.py                       # Shared helper functions
├── reports/
│   ├── task1_eda_report.md            # EDA findings (Task 1)
│   ├── task2_model_plan.md            # Predictive modeling plan (Task 2)
│   └── task3_business_report.md       # Business summary report (Task 3)
├── outputs/
│   └── figures/                       # Saved charts/plots
├── requirements.txt
└── README.md
```

## Tasks Completed

| Task | Description | Output |
|------|-------------|--------|
| **1. EDA** | Explored the dataset, identified missing values, inconsistent labels, and early risk indicators | `reports/task1_eda_report.md` |
| **2. Predictive Model Plan** | Designed a logistic regression approach with feature selection, justification, and an evaluation strategy | `reports/task2_model_plan.md` |
| **3. Business Report** | Translated technical findings into a stakeholder-ready report with a SMART recommendation and fairness considerations | `reports/task3_business_report.md` |
| **4. AI System Design** | Proposed a high-level, responsible AI-powered collections system (slide deck, not included in repo code) | — |

## Key Findings

- **500 customer records**, 16% delinquency rate (class-imbalanced)
- **Top risk factor:** Debt-to-Income Ratio above 43% → 21.7% delinquency rate vs. 15.4% baseline
- **Secondary factor:** Unemployment status correlates with higher delinquency (19.4% vs 16.3%)
- **Surprising finding:** Credit Score and Credit Utilization were *not* reliable predictors in this dataset — average scores were nearly identical between delinquent and non-delinquent customers
- **Model choice:** Logistic Regression, selected over Decision Tree and Neural Network for interpretability and regulatory fit in a credit risk context

## How to Run

```bash
# Clone the repo
git clone https://github.com/<your-username>/geldium-delinquency-risk.git
cd geldium-delinquency-risk

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python src/data_cleaning.py
python src/eda.py
python src/model.py

# Or open the notebook for a walkthrough
jupyter notebook notebooks/geldium_analysis.ipynb
```

## Tech Stack

- **Python 3.10+**
- **pandas, numpy** — data manipulation
- **scikit-learn** — modeling and evaluation
- **matplotlib, seaborn** — visualization
- **Jupyter Notebook** — analysis walkthrough

## Responsible AI Note

This project deliberately reports a weak predictive signal found during model evaluation (AUC-ROC ≈ 0.45–0.48 across cross-validation folds) rather than overstating model performance. This reflects a core principle followed throughout the project: **report findings honestly, even when they don't support a clean narrative.** See `reports/task2_model_plan.md` for full details.

## Disclaimer

This is a learning project completed as part of a Forage virtual job simulation. "Geldium" is a fictional company; the dataset is synthetic/simulated and not real financial data.

## Acknowledgments

- TCS & Forage for the job simulation program
- Tata iQ Analytics Glossary & Imputation Guide (simulation reference materials)
