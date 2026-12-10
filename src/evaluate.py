"""Visualization, error analysis, and SHAP hooks for model evaluation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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

    # 2. Actual vs Predicted Scatter (Best test-RMSE model available in test_predictions.csv)
    test_rows = metrics_df[metrics_df["split"] == "test"].copy()
    test_rows = test_rows[test_rows["model"].apply(lambda m: f"pred_{m}" in test_preds.columns)]
    best_row = test_rows.sort_values("rmse", ascending=True).iloc[0]
    best_model = str(best_row["model"])
    pred_col = f"pred_{best_model}"
    display_name = best_model.replace("_", " ")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(
        test_preds[TARGET_COL],
        test_preds[pred_col],
        alpha=0.2,
        s=12,
        color="teal",
    )
    max_val = max(test_preds[TARGET_COL].max(), test_preds[pred_col].max())
    ax.plot([0, max_val], [0, max_val], color="crimson", linestyle="--", label="y = x")
    ax.set_title(
        f"{display_name}: Actual vs. Predicted Points (Test 2025-26)\n"
        f"MAE={best_row['mae']:.2f}, RMSE={best_row['rmse']:.2f}, R²={best_row['r2']:.3f}"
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


def run_error_analysis(results_dir: Path | str = RESULTS_DIR) -> pd.DataFrame:
    """Stratify test-set error by player role (minutes) and actual scoring tier."""
    results_dir = Path(results_dir)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    preds = pd.read_csv(results_dir / "test_predictions.csv")
    pred_cols = [c for c in preds.columns if c.startswith("pred_")]
    min_cols = [c for c in preds.columns if c.startswith("minutes_roll")]
    if not min_cols:
        raise ValueError("test_predictions.csv has no minutes_roll* column for role buckets.")
    min_col = "minutes_roll10" if "minutes_roll10" in min_cols else min_cols[0]

    preds["Player Role"] = pd.cut(
        preds[min_col], [-np.inf, 15, 28, np.inf],
        labels=["Bench (<15 min)", "Rotation (15-28 min)", "Starter (>28 min)"],
    )
    preds["Actual Points"] = pd.cut(
        preds[TARGET_COL], [-np.inf, 9.5, 19.5, 29.5, np.inf],
        labels=["0-9", "10-19", "20-29", "30+"],
    )

    rows = []
    for group_col in ["Player Role", "Actual Points"]:
        for group, g in preds.groupby(group_col, observed=True):
            for col in pred_cols:
                err = g[col] - g[TARGET_COL]
                rows.append({
                    "group_type": group_col,
                    "group": str(group),
                    "model": col.removeprefix("pred_"),
                    "n": len(g),
                    "mae": err.abs().mean(),
                    "rmse": float(np.sqrt((err ** 2).mean())),
                    "bias": err.mean(),  # negative = under-prediction
                })
    summary = pd.DataFrame(rows)
    summary.to_csv(results_dir / "error_analysis.csv", index=False)

    for group_col, fname in [("Player Role", "error_by_role.png"),
                             ("Actual Points", "error_by_scoring_tier.png")]:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        sub = summary[summary["group_type"] == group_col]
        sns.barplot(data=sub, x="group", y="mae", hue="model", ax=axes[0])
        axes[0].set_title(f"Test MAE by {group_col}")
        axes[0].set_xlabel(group_col)
        sns.barplot(data=sub, x="group", y="bias", hue="model", ax=axes[1], legend=False)
        axes[1].axhline(0, color="black", lw=0.8)
        axes[1].set_title(f"Mean Bias (pred - actual) by {group_col}")
        axes[1].set_xlabel(group_col)
        fig.tight_layout()
        fig.savefig(fig_dir / fname, dpi=300)
        plt.close(fig)

    print("\n=== Error Analysis (test 2025-26) ===")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return summary

def run_shap_analysis(
    df_feat: pd.DataFrame,
    feature_cols: list[str],
    results_dir: Path | str = RESULTS_DIR,
    n_sample: int = 3000,
) -> None:
    """Fit Ridge Regression on train seasons and explain a test sample with SHAP."""
    import shap

    from src.data_loader import split_by_season
    from src.train import get_models

    results_dir = Path(results_dir)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    train_df, _, test_df = split_by_season(df_feat)
    pipeline = get_models()["Ridge_Regression"]
    pipeline.fit(train_df[feature_cols], train_df[TARGET_COL])

    scaler = pipeline.named_steps["scaler"]
    ridge_model = pipeline.named_steps["model"]
    X_train_scaled = pd.DataFrame(
        scaler.transform(train_df[feature_cols]),
        columns=feature_cols,
        index=train_df.index,
    )
    X_sample_raw = test_df[feature_cols].sample(
        n=min(n_sample, len(test_df)), random_state=42
    )
    X_sample_scaled = pd.DataFrame(
        scaler.transform(X_sample_raw),
        columns=feature_cols,
        index=X_sample_raw.index,
    )
    explainer = shap.LinearExplainer(ridge_model, X_train_scaled)
    shap_values = explainer(X_sample_scaled)

    shap.plots.beeswarm(shap_values, max_display=15, show=False)
    plt.title("SHAP Summary - Ridge Regression (2025-26 test sample)")
    plt.tight_layout()
    plt.savefig(fig_dir / "shap_beeswarm_ridge.png", dpi=300, bbox_inches="tight")
    plt.close()

    shap.plots.bar(shap_values, max_display=15, show=False)
    plt.title("Mean |SHAP| - Ridge Regression")
    plt.tight_layout()
    plt.savefig(fig_dir / "shap_bar_ridge.png", dpi=300, bbox_inches="tight")
    plt.close()

    # One local explanation: the highest-scoring game in the sample
    idx = int(np.argmax(test_df.loc[X_sample_raw.index, TARGET_COL].to_numpy()))
    shap.plots.waterfall(shap_values[idx], max_display=12, show=False)
    plt.tight_layout()
    plt.savefig(fig_dir / "shap_waterfall_example.png", dpi=300, bbox_inches="tight")
    plt.close()

    mean_abs = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": np.abs(shap_values.values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    mean_abs.to_csv(results_dir / "shap_importance_ridge.csv", index=False)
    print("\n=== Top 10 SHAP features (Ridge Regression) ===")
    print(mean_abs.head(10).to_string(index=False))


def plot_overfitting_curves(
    df_feat: pd.DataFrame,
    feature_cols: list[str],
    results_dir: Path | str = RESULTS_DIR,
    rf_trees: int = 60,
    mlp_epochs: int = 120,
) -> pd.DataFrame:
    """Plot training vs. validation RMSE for Ridge, Random Forest and MLP (Lecture 10).

    Each model starts from its fixed setting in get_models() and varies one complexity knob:
      * Ridge: penalty alpha (log scale; small alpha = more complex)
      * Random Forest: max_depth (uses `rf_trees` trees instead of 200 to keep it fast)
      * MLP: training epochs, scored on train and validation after every epoch
    Fits use only the training seasons and are scored on the 2024-25 validation season;
    the test season is never touched. The final setting is marked on each curve.
    """
    from sklearn.base import clone

    from src.data_loader import split_by_season
    from src.train import compute_metrics, get_models

    res_dir = Path(results_dir)
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    models = get_models()

    train_df, val_df, _ = split_by_season(df_feat)
    X_tr, y_tr = train_df[feature_cols], train_df[TARGET_COL]
    X_va, y_va = val_df[feature_cols], val_df[TARGET_COL]

    def rmse(y_true, y_pred) -> float:
        return compute_metrics(y_true, y_pred)["rmse"]

    rows: list[dict] = []

    # 1. Ridge vs alpha
    ridge = models["Ridge_Regression"]
    ridge_final = float(ridge.get_params()["model__alpha"])
    alphas = sorted({0.01, 0.1, 1, 10, 100, 1e3, 3e3, 1e4, 3e4, 1e5, ridge_final})
    for a in alphas:
        m = clone(ridge).set_params(model__alpha=a).fit(X_tr, y_tr)
        rows.append({"model": "Ridge_Regression", "param": "alpha", "value": a,
                     "train_rmse": rmse(y_tr, m.predict(X_tr)),
                     "val_rmse": rmse(y_va, m.predict(X_va))})
    print(f"[Curves] Ridge done ({len(alphas)} alphas)")

    # 2. Random Forest vs max_depth (other settings = final model, fewer trees)
    rf = models["Random_Forest"]
    rf_final = int(rf.get_params()["max_depth"])
    depths = sorted({2, 4, 6, 8, 10, 12, 14, 16, 20, 25, rf_final})
    for d in depths:
        m = clone(rf).set_params(max_depth=d, n_estimators=rf_trees).fit(X_tr, y_tr)
        rows.append({"model": "Random_Forest", "param": "max_depth", "value": d,
                     "train_rmse": rmse(y_tr, m.predict(X_tr)),
                     "val_rmse": rmse(y_va, m.predict(X_va))})
        print(f"[Curves] RF depth={d} done")

    # 3. MLP vs epochs. First fit the real model to see where early stopping halts,
    # then replay training one epoch at a time (no early stopping) to draw the curve.
    mlp = clone(models["MLP_Regressor"]).fit(X_tr, y_tr)
    mlp_final = int(mlp.named_steps["model"].n_iter_)
    scaler = mlp.named_steps["scaler"]
    Xs_tr, Xs_va = scaler.transform(X_tr), scaler.transform(X_va)
    net = clone(mlp.named_steps["model"]).set_params(
        early_stopping=False, max_iter=1, warm_start=True, n_iter_no_change=mlp_epochs + 1
    )
    import warnings

    from sklearn.exceptions import ConvergenceWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for epoch in range(1, mlp_epochs + 1):
            net.fit(Xs_tr, y_tr)
            rows.append({"model": "MLP_Regressor", "param": "epoch", "value": epoch,
                         "train_rmse": rmse(y_tr, net.predict(Xs_tr)),
                         "val_rmse": rmse(y_va, net.predict(Xs_va))})
    print(f"[Curves] MLP done ({mlp_epochs} epochs, early stopping halted at {mlp_final})")

    curves = pd.DataFrame(rows)
    curves.to_csv(res_dir / "overfitting_curves.csv", index=False)

    # Plot: one panel per model
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    specs = [
        ("Ridge_Regression", "Ridge: penalty alpha", "alpha (log scale, left = more complex)",
         ridge_final, f"final alpha={ridge_final:g}", True),
        ("Random_Forest", f"Random Forest ({rf_trees} trees): tree depth",
         "max_depth (right = more complex)", rf_final, f"final depth={rf_final}", False),
        ("MLP_Regressor", "MLP: training epochs", "epoch (right = trained longer)",
         mlp_final, f"early stop at epoch {mlp_final}", False),
    ]
    for ax, (name, title, xlabel, final_x, final_label, logx) in zip(axes, specs):
        c = curves[curves["model"] == name]
        marker = None if name == "MLP_Regressor" else "o"
        ax.plot(c["value"], c["train_rmse"], marker=marker, ms=4, label="Train (2021-24)")
        ax.plot(c["value"], c["val_rmse"], marker=marker, ms=4, label="Validation (2024-25)")
        if logx:
            ax.set_xscale("log")
        best = c.loc[c["val_rmse"].idxmin()]
        ax.scatter([best["value"]], [best["val_rmse"]], s=90, facecolors="none",
                   edgecolors="black", zorder=5, label=f"lowest val RMSE ({best['val_rmse']:.3f})")
        ax.axvline(final_x, color="gray", ls="--", lw=1.2, label=final_label)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("RMSE (points)")
        ax.legend(fontsize=8, framealpha=0.95)
    fig.suptitle("Training vs. validation RMSE (under/overfitting check)", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "overfitting_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Curves] Saved {fig_dir / 'overfitting_curves.png'}")
    return curves
