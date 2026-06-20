"""
utils.py
--------
Shared helper functions used across the project.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

FIGURES_DIR = Path(__file__).resolve().parent.parent / "outputs" / "figures"


def save_delinquency_by_segment_plot(series: pd.Series, title: str, filename: str) -> Path:
    """Save a bar chart of delinquency rate by segment to outputs/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    series.sort_values(ascending=False).plot(kind="bar", ax=ax, color="#1F5C99")
    ax.set_title(title)
    ax.set_ylabel("Delinquency Rate")
    ax.axhline(series.mean(), color="red", linestyle="--", label="Overall avg")
    ax.legend()
    plt.tight_layout()

    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_correlation_heatmap(df: pd.DataFrame, filename: str = "correlation_heatmap.png") -> Path:
    """Save a correlation heatmap of numeric features to outputs/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    numeric_df = df.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(numeric_df.corr(), annot=False, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()

    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
