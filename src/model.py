"""
model.py
--------
Predictive modeling for delinquency risk, corresponding to Task 2 of the
TCS Data Analytics Job Simulation.

Trains and evaluates Logistic Regression, Decision Tree, and Random Forest
models, with stratified cross-validation and a fairness-aware evaluation
approach (subgroup performance check).

Usage:
    python src/model.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from data_cleaning import clean_dataset

RANDOM_STATE = 42


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """One-hot encode categoricals and split into X (features) / y (target)."""
    month_cols = ["Month_1", "Month_2", "Month_3", "Month_4", "Month_5", "Month_6"]

    df_model = pd.get_dummies(
        df, columns=["Employment_Status", "Credit_Card_Type", "Location"], drop_first=True
    )
    df_model = df_model.drop(columns=["Customer_ID"] + month_cols)

    X = df_model.drop(columns=["Delinquent_Account"])
    y = df_model["Delinquent_Account"]
    return X, y


def evaluate_model(model, X_test, y_test, scaled: bool = False) -> dict:
    """Compute standard classification metrics for a fitted model."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "auc_roc": roc_auc_score(y_test, y_prob),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def train_and_evaluate_all(df: pd.DataFrame) -> dict:
    """
    Train Logistic Regression, Decision Tree, and Random Forest models,
    and return a dict of evaluation results for each.
    """
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results = {}

    # Logistic Regression — primary recommended model (interpretable, regulatory-friendly)
    log_reg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    log_reg.fit(X_train_s, y_train)
    results["logistic_regression"] = evaluate_model(log_reg, X_test_s, y_test)
    results["logistic_regression"]["model"] = log_reg
    results["logistic_regression"]["coefficients"] = pd.Series(
        log_reg.coef_[0], index=X.columns
    ).sort_values(key=abs, ascending=False)

    # Decision Tree — secondary, for simple business rules
    dt = DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=RANDOM_STATE)
    dt.fit(X_train, y_train)
    results["decision_tree"] = evaluate_model(dt, X_test, y_test)
    results["decision_tree"]["model"] = dt

    # Random Forest — complexity comparison
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=6, class_weight="balanced", random_state=RANDOM_STATE
    )
    rf.fit(X_train, y_train)
    results["random_forest"] = evaluate_model(rf, X_test, y_test)
    results["random_forest"]["model"] = rf
    results["random_forest"]["feature_importance"] = pd.Series(
        rf.feature_importances_, index=X.columns
    ).sort_values(ascending=False)

    return results


def cross_validate_auc(df: pd.DataFrame, n_splits: int = 5) -> dict:
    """
    Run stratified k-fold cross-validation to get a more reliable estimate
    of AUC-ROC than a single train/test split (used to confirm signal strength).
    """
    X, y = prepare_features(df)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    log_reg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    lr_scores = cross_val_score(log_reg, X_scaled, y, cv=skf, scoring="roc_auc")

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=6, class_weight="balanced", random_state=RANDOM_STATE
    )
    rf_scores = cross_val_score(rf, X, y, cv=skf, scoring="roc_auc")

    return {
        "logistic_regression_auc_folds": lr_scores.tolist(),
        "logistic_regression_auc_mean": lr_scores.mean(),
        "random_forest_auc_folds": rf_scores.tolist(),
        "random_forest_auc_mean": rf_scores.mean(),
    }


def fairness_check(df: pd.DataFrame, model_results: dict, group_col: str = "Employment_Status") -> pd.DataFrame:
    """
    Basic subgroup fairness check: compare delinquency rate vs. dataset-wide
    rate across a demographic/segment column. A real fairness audit would
    also compare model flag rates per group, not just outcome rates.
    """
    return df.groupby(group_col)["Delinquent_Account"].agg(["count", "mean"]).rename(
        columns={"mean": "delinquency_rate"}
    )


if __name__ == "__main__":
    df_clean = clean_dataset()

    print("=" * 50)
    print("MODEL TRAINING & EVALUATION (single split)")
    print("=" * 50)
    results = train_and_evaluate_all(df_clean)
    for name, res in results.items():
        print(f"\n--- {name} ---")
        print(f"Accuracy:  {res['accuracy']:.3f}")
        print(f"Precision: {res['precision']:.3f}")
        print(f"Recall:    {res['recall']:.3f}")
        print(f"F1 Score:  {res['f1']:.3f}")
        print(f"AUC-ROC:   {res['auc_roc']:.3f}")

    print("\n" + "=" * 50)
    print("5-FOLD CROSS-VALIDATION (more reliable AUC-ROC estimate)")
    print("=" * 50)
    cv_results = cross_validate_auc(df_clean)
    print(f"Logistic Regression AUC-ROC (mean of 5 folds): {cv_results['logistic_regression_auc_mean']:.3f}")
    print(f"Random Forest AUC-ROC (mean of 5 folds):       {cv_results['random_forest_auc_mean']:.3f}")
    print(
        "\nNote: AUC-ROC near 0.5 indicates the model performs close to random "
        "guessing. This was an honest finding in this dataset — see "
        "reports/task2_model_plan.md for full discussion."
    )

    print("\n" + "=" * 50)
    print("FAIRNESS CHECK — Delinquency rate by Employment Status")
    print("=" * 50)
    print(fairness_check(df_clean, results))

    print("\n" + "=" * 50)
    print("TOP LOGISTIC REGRESSION COEFFICIENTS (interpretability)")
    print("=" * 50)
    print(results["logistic_regression"]["coefficients"].head(10))
