"""
data_cleaning.py
-----------------
Handles missing values and data inconsistencies in the Geldium delinquency dataset,
based on findings from Task 1 (EDA).

Usage:
    python src/data_cleaning.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "delinquency_dataset.xlsx"


def load_raw_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw Geldium delinquency dataset."""
    return pd.read_excel(path)


def standardize_employment_status(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge inconsistent Employment_Status labels into a single canonical form.
    Found in EDA: 'EMP', 'Employed', 'employed' were all used for the same category.
    """
    df = df.copy()
    df["Employment_Status"] = (
        df["Employment_Status"]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({"emp": "employed"})
    )
    return df


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values using methods justified in Task 1/2:
    - Income, Loan_Balance: median (right-skewed, outliers present)
    - Credit_Score: mean (small number of missing values, near-normal distribution)
    """
    df = df.copy()
    df["Income"] = df["Income"].fillna(df["Income"].median())
    df["Loan_Balance"] = df["Loan_Balance"].fillna(df["Loan_Balance"].median())
    df["Credit_Score"] = df["Credit_Score"].fillna(df["Credit_Score"].mean())
    return df


def fix_credit_utilization(df: pd.DataFrame) -> pd.DataFrame:
    """Cap Credit_Utilization at 1.0 (100%) — values above this are not physically possible."""
    df = df.copy()
    df["Credit_Utilization"] = df["Credit_Utilization"].clip(upper=1.0)
    return df


def engineer_payment_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert the 6 monthly payment history columns (Month_1..Month_6) into
    summary features that are more usable for modeling.
    """
    df = df.copy()
    month_cols = ["Month_1", "Month_2", "Month_3", "Month_4", "Month_5", "Month_6"]

    df["Missed_Count_6mo"] = (df[month_cols] == "Missed").sum(axis=1)
    df["Late_Count_6mo"] = (df[month_cols] == "Late").sum(axis=1)
    df["OnTime_Count_6mo"] = (df[month_cols] == "On-time").sum(axis=1)

    def max_consecutive_missed(row):
        max_streak = streak = 0
        for val in row:
            if val == "Missed":
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 0
        return max_streak

    df["Max_Consec_Missed"] = df[month_cols].apply(max_consecutive_missed, axis=1)
    return df


def clean_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Run the full cleaning pipeline and return a model-ready DataFrame."""
    df = load_raw_data(path)
    df = standardize_employment_status(df)
    df = impute_missing_values(df)
    df = fix_credit_utilization(df)
    df = engineer_payment_features(df)
    return df


if __name__ == "__main__":
    df_clean = clean_dataset()
    print(f"Cleaned dataset shape: {df_clean.shape}")
    print(f"Remaining missing values:\n{df_clean.isnull().sum()[df_clean.isnull().sum() > 0]}")

    out_path = Path(__file__).resolve().parent.parent / "outputs" / "cleaned_dataset.csv"
    out_path.parent.mkdir(exist_ok=True)
    df_clean.to_csv(out_path, index=False)
    print(f"Saved cleaned dataset to: {out_path}")
