"""
eda.py
------
Exploratory Data Analysis functions for the Geldium delinquency dataset.
Corresponds to Task 1 of the TCS Data Analytics Job Simulation.

Usage:
    python src/eda.py
"""

import pandas as pd
from pathlib import Path
from data_cleaning import clean_dataset


def dataset_overview(df: pd.DataFrame) -> None:
    """Print a quick structural overview of the dataset."""
    print("=" * 50)
    print("DATASET OVERVIEW")
    print("=" * 50)
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"\nColumns:\n{list(df.columns)}")
    print(f"\nDelinquency rate: {df['Delinquent_Account'].mean():.1%}")


def missing_value_report(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Return a summary of missing values in the raw (uncleaned) dataset."""
    missing = df_raw.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    pct = (missing / len(df_raw) * 100).round(1)
    return pd.DataFrame({"missing_count": missing, "missing_pct": pct})


def segment_delinquency_rate(df: pd.DataFrame, segment_col: str) -> pd.Series:
    """Return delinquency rate broken down by a categorical segment column."""
    return df.groupby(segment_col)["Delinquent_Account"].mean().sort_values(ascending=False)


def correlation_with_target(df: pd.DataFrame, target: str = "Delinquent_Account") -> pd.Series:
    """Return correlation of all numeric features with the target variable."""
    numeric_df = df.select_dtypes(include="number")
    return numeric_df.corr()[target].drop(target).sort_values(key=abs, ascending=False)


def risk_band_analysis(df: pd.DataFrame) -> dict:
    """
    Bucket key continuous features into risk bands and report delinquency
    rate per band — used to surface the Top 3 Risk Factors (Task 1 & 3).
    """
    results = {}

    df = df.copy()
    df["DTI_band"] = pd.cut(
        df["Debt_to_Income_Ratio"],
        bins=[0, 0.3, 0.43, 0.6, 1.0],
        labels=["Low (<30%)", "Moderate (30-43%)", "High (43-60%)", "Very High (60%+)"],
    )
    results["debt_to_income"] = df.groupby("DTI_band", observed=True)["Delinquent_Account"].mean()

    df["CU_band"] = pd.cut(
        df["Credit_Utilization"],
        bins=[0, 0.3, 0.6, 0.8, 1.0],
        labels=["Low (<30%)", "Moderate (30-60%)", "High (60-80%)", "Very High (80%+)"],
    )
    results["credit_utilization"] = df.groupby("CU_band", observed=True)["Delinquent_Account"].mean()

    return results


if __name__ == "__main__":
    raw_path = Path(__file__).resolve().parent.parent / "data" / "delinquency_dataset.xlsx"
    df_raw = pd.read_excel(raw_path)
    df_clean = clean_dataset(raw_path)

    dataset_overview(df_clean)

    print("\n" + "=" * 50)
    print("MISSING VALUES (raw data)")
    print("=" * 50)
    print(missing_value_report(df_raw))

    print("\n" + "=" * 50)
    print("DELINQUENCY RATE BY EMPLOYMENT STATUS")
    print("=" * 50)
    print(segment_delinquency_rate(df_clean, "Employment_Status"))

    print("\n" + "=" * 50)
    print("FEATURE CORRELATION WITH DELINQUENCY")
    print("=" * 50)
    print(correlation_with_target(df_clean))

    print("\n" + "=" * 50)
    print("RISK BAND ANALYSIS")
    print("=" * 50)
    bands = risk_band_analysis(df_clean)
    for name, result in bands.items():
        print(f"\n{name}:")
        print(result)
