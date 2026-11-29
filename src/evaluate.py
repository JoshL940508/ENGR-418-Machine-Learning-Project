"""Visualization, error analysis, and SHAP hooks for model evaluation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import RESULTS_DIR, TARGET_COL


def generate_plots(results_dir: Path | str = RESULTS_DIR) -> None:
    """Generate publication-ready baseline comparison, scatter, and importance plots."""
    res_dir = Path(results_dir)
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.read_csv(res_dir / "metrics.csv")
    test_preds = pd.read_csv(res_dir / "test_predictions.csv")
    rf_imp_path = res_dir / "feature_importances_random_forest.csv"
    if not rf_imp_path.exists():
        rf_imp_path = res_dir / "feature_importances_rf.csv"

    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Test-set MAE & RMSE Comparison
    test_metrics = metrics_df[metrics_df["split"] == "test"].melt(
        id_vars="model", value_vars=["mae", "rmse"], var_name="metric", value_name="score"
    )
    test_metrics["metric"] = test_metrics["metric"].str.upper()

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=test_metrics, x="model", y="score", hue="metric", ax=ax)
    ax.set_title("Test Set Error Comparison (2025-26 Season)")
    ax.set_xlabel("Model")
    ax.set_ylabel("Points Error (Lower is Better)")
    fig.tight_layout()
    fig.savefig(fig_dir / "model_comparison.png", dpi=300)
    plt.close(fig)

    # 2. Actual vs Predicted Scatter (Best / Random Forest)
    rf_row = metrics_df[
        (metrics_df["model"] == "Random_Forest") & (metrics_df["split"] == "test")
    ].iloc[0]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(
        test_preds[TARGET_COL],
        test_preds["pred_Random_Forest"],
        alpha=0.2,
        s=12,
        color="teal",
    )
    max_val = max(test_preds[TARGET_COL].max(), test_preds["pred_Random_Forest"].max())
    ax.plot([0, max_val], [0, max_val], color="crimson", linestyle="--", label="y = x")
    ax.set_title(
        f"Random Forest: Actual vs. Predicted Points (Test 2025-26)\n"
        f"MAE={rf_row['mae']:.2f}, RMSE={rf_row['rmse']:.2f}, R²={rf_row['r2']:.3f}"
    )
    ax.set_xlabel("Actual Points")
    ax.set_ylabel("Predicted Points")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "actual_vs_predicted.png", dpi=300)
    plt.close(fig)

    # 3. Top 10 Feature Importances
    if rf_imp_path.exists():
        top_imp = pd.read_csv(rf_imp_path).head(10).sort_values("importance", ascending=True)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(top_imp["feature"], top_imp["importance"], color="steelblue")
        ax.set_title("Top 10 Random Forest Feature Importances")
        ax.set_xlabel("Gini Importance")
        fig.tight_layout()
        fig.savefig(fig_dir / "feature_importance_rf.png", dpi=300)
        plt.close(fig)


def run_error_analysis(results_dir: Path | str = RESULTS_DIR) -> None:
    """Extension hook for subgroup error analysis on test predictions.

    TODO(Member 3 - PR #4): Load `test_predictions.csv` and stratify MAE/RMSE by
    player role / rolling minutes buckets (e.g., <15, 15-28, >28 min) and scoring
    tiers, saving summary tables and plots to `results/figures/`.
    """
    raise NotImplementedError("Subgroup error analysis will be implemented in PR #4.")


def run_shap_analysis(model: object, X_sample: pd.DataFrame, results_dir: Path | str = RESULTS_DIR) -> None:
    """Extension hook for SHAP global & local feature attribution.

    TODO(Member 3 - PR #4): Compute TreeExplainer/LinearExplainer SHAP values on
    the test sample and save summary beeswarm/bar plots to `results/figures/`.
    """
    raise NotImplementedError("SHAP interpretability will be implemented in PR #4.")
