"""Model training and chronological ablation for NBA points prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURE_SETS, RANDOM_SEED, RESULTS_DIR, TARGET_COL
from src.data_loader import split_by_season
from src.features import build_features


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics (MAE, RMSE, R^2)."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def get_models(random_state: int = RANDOM_SEED) -> dict[str, object]:
    """Return benchmark scikit-learn compatible estimators.

    Includes linear (Ridge), bagging (Random Forest), and neural (MLPRegressor)
    models, each with one fixed set of hyperparameters (no validation tuning).
    """
    models: dict[str, object] = {
        "Ridge_Regression": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]
        ),
        "Random_Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        ),
        "MLP_Regressor": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(64, 32),
                        alpha=1e-2,
                        learning_rate_init=1e-3,
                        batch_size=256,
                        early_stopping=True,
                        validation_fraction=0.1,
                        n_iter_no_change=10,
                        max_iter=120,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }

    return models


def _save_feature_attributions(
    model_name: str,
    estimator: object,
    feature_cols: list[str],
    out_dir: Path,
) -> None:
    """Persist tree feature importances or standardized Ridge coefficients."""
    if hasattr(estimator, "feature_importances_"):
        importances = (
            pd.Series(estimator.feature_importances_, index=feature_cols)
            .sort_values(ascending=False)
            .rename_axis("feature")
            .reset_index(name="importance")
        )
        importances.to_csv(out_dir / f"feature_importances_{model_name.lower()}.csv", index=False)
    elif isinstance(estimator, Pipeline) and hasattr(estimator.named_steps.get("model"), "coef_"):
        coefs = estimator.named_steps["model"].coef_
        coef_df = (
            pd.DataFrame(
                {
                    "feature": feature_cols,
                    "coef": coefs,
                    "abs_coef": np.abs(coefs),
                }
            )
            .sort_values("abs_coef", ascending=False)
            .reset_index(drop=True)
        )
        coef_df.to_csv(out_dir / f"feature_importances_{model_name.lower()}.csv", index=False)


def train_and_evaluate(
    df_feat: pd.DataFrame,
    feature_cols: list[str],
    results_dir: Path | str = RESULTS_DIR,
    feature_set: str = "box_score",
    save_outputs: bool = True,
) -> pd.DataFrame:
    """Train models chronologically and save metrics, importances, and test predictions."""
    out_dir = Path(results_dir)
    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = split_by_season(df_feat)
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            f"Empty split detected (train={len(train_df)}, val={len(val_df)}, test={len(test_df)})."
        )

    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
    X_val, y_val = val_df[feature_cols], val_df[TARGET_COL]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

    models = get_models()
    records: list[dict[str, object]] = []

    meta_cols = ["game_date", "season", "player_id", "player_name", TARGET_COL]
    for opt_col in [c for c in feature_cols if c.startswith(("pts_roll", "minutes_roll"))][:2]:
        if opt_col not in meta_cols:
            meta_cols.append(opt_col)
    test_preds = test_df[meta_cols].copy()

    # 1. Naive Baseline (rolling points average)
    roll_col = next((c for c in feature_cols if c.startswith("pts_roll")), feature_cols[0])
    val_naive = X_val[roll_col].to_numpy()
    test_naive = X_test[roll_col].to_numpy()
    test_preds["pred_Naive_Roll10"] = test_naive

    for split_name, y_true, y_pred in [("val", y_val, val_naive), ("test", y_test, test_naive)]:
        records.append(
            {
                "feature_set": feature_set,
                "model": "Naive_Roll10",
                "split": split_name,
                **compute_metrics(y_true, y_pred),
            }
        )

    # 2. Registered ML Models
    for name, estimator in models.items():
        estimator.fit(X_train, y_train)
        val_pred = estimator.predict(X_val)
        test_pred = estimator.predict(X_test)
        test_preds[f"pred_{name}"] = test_pred

        for split_name, y_true, y_pred in [("val", y_val, val_pred), ("test", y_test, test_pred)]:
            records.append(
                {
                    "feature_set": feature_set,
                    "model": name,
                    "split": split_name,
                    **compute_metrics(y_true, y_pred),
                }
            )

        if save_outputs:
            _save_feature_attributions(name, estimator, feature_cols, out_dir)

    metrics_df = pd.DataFrame(records)
    if save_outputs:
        metrics_df.to_csv(out_dir / "metrics.csv", index=False)
        (out_dir / "metrics.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        test_preds.to_csv(out_dir / "test_predictions.csv", index=False)

    print("\n=== Chronological Evaluation Summary ===")
    print(
        f"Feature Set: {feature_set} ({len(feature_cols)} features) | "
        f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}"
    )
    print(metrics_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return metrics_df


def _save_ablation_plot(ablation_df: pd.DataFrame, out_dir: Path) -> None:
    """Save a 3-way feature ablation RMSE/MAE comparison plot across models."""
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    test_df = ablation_df[ablation_df["split"] == "test"].copy()
    if test_df.empty:
        return

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=False)

    plot_specs = [
        (axes[0], "rmse", "Test RMSE by Feature Set & Model", (5.88, 6.23)),
        (axes[1], "mae", "Test MAE by Feature Set & Model", (4.48, 4.80)),
    ]
    for ax, metric, title, ylim in plot_specs:
        sns.barplot(
            data=test_df,
            x="model",
            y=metric,
            hue="feature_set",
            hue_order=list(FEATURE_SETS),
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Model")
        ax.set_ylabel(f"{metric.upper()} (Points, Lower is Better)")
        ax.set_ylim(*ylim)
        ax.tick_params(axis="x", rotation=25)
        ax.legend(title="Feature Set", loc="upper right", framealpha=0.95)

    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_comparison.png", dpi=300)
    plt.close(fig)


def run_ablation_study(
    df_raw: pd.DataFrame,
    feature_sets: tuple[str, ...] = FEATURE_SETS,
    window: int = 10,
    results_dir: Path | str = RESULTS_DIR,
    primary_feature_set: str = "full_context",
) -> pd.DataFrame:
    """Run a 3-way feature ablation study across minimal, box_score, and full_context.

    Saves `ablation_metrics.csv` and `ablation_metrics.json`, plus primary model outputs
    (`metrics.csv`, `test_predictions.csv`, and feature importances) for
    `primary_feature_set` so downstream visualization and evaluation scripts stay aligned.
    """
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ablation_frames: list[pd.DataFrame] = []

    for fs in feature_sets:
        df_feat, feature_cols = build_features(
            df_raw, feature_set=fs, window=window, min_periods=window
        )
        train_df, val_df, test_df = split_by_season(df_feat)

        metrics_df = train_and_evaluate(
            df_feat,
            feature_cols,
            results_dir=out_dir,
            feature_set=fs,
            save_outputs=(fs == primary_feature_set),
        )

        metrics_df = metrics_df.copy()
        metrics_df.insert(1, "n_features", len(feature_cols))
        metrics_df["n_train"] = len(train_df)
        metrics_df["n_val"] = len(val_df)
        metrics_df["n_test"] = len(test_df)
        ablation_frames.append(metrics_df)

    ablation_df = pd.concat(ablation_frames, ignore_index=True)
    ablation_df.to_csv(out_dir / "ablation_metrics.csv", index=False)
    (out_dir / "ablation_metrics.json").write_text(
        json.dumps(ablation_df.to_dict(orient="records"), indent=2), encoding="utf-8"
    )

    _save_ablation_plot(ablation_df, out_dir)

    print("\n=== 3-Way Feature Ablation Summary (Test Split) ===")
    test_summary = ablation_df[ablation_df["split"] == "test"][
        ["feature_set", "n_features", "model", "mae", "rmse", "r2"]
    ]
    print(test_summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return ablation_df


def run_long_absence_comparison(
    df_raw: pd.DataFrame,
    feature_set: str = "box_score",
    window: int = 10,
    max_missed_games: int = 20,
    results_dir: Path | str = RESULTS_DIR / "no_long_absences",
) -> pd.DataFrame:
    """Retrain without players who missed more than `max_missed_games` straight team games.

    Writes to its own folder so the main results are not overwritten. Because dropping
    players also changes the val/test rows, each model is scored four ways:
      * all_players_model / all_rows: the usual pipeline
      * all_players_model / kept_rows: same model, scored only on the kept players
      * filtered_model / kept_rows: trained and scored without the dropped players
      * filtered_model / all_rows: trained without them, scored on everyone
    Fair comparisons: kept_rows vs kept_rows, and all_rows vs all_rows.
    """
    from src.data_loader import drop_long_absence_players

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kept_raw, dropped = drop_long_absence_players(df_raw, max_missed_games=max_missed_games)
    dropped.to_csv(out_dir / "dropped_players.csv", index=False)
    dropped_ids = set(dropped["player_id"])
    print(
        f"[Absence filter] Dropping {len(dropped)} of {df_raw['player_id'].nunique()} players "
        f"({len(df_raw) - len(kept_raw):,} of {len(df_raw):,} games) who missed more than "
        f"{max_missed_games} straight team games."
    )

    df_feat, feature_cols = build_features(
        df_raw, feature_set=feature_set, window=window, min_periods=window
    )
    train_df, val_df, test_df = split_by_season(df_feat)
    keep = {
        name: ~part["player_id"].isin(dropped_ids)
        for name, part in (("train", train_df), ("val", val_df), ("test", test_df))
    }
    eval_sets = {
        ("val", "all_rows"): val_df,
        ("val", "kept_rows"): val_df[keep["val"]],
        ("test", "all_rows"): test_df,
        ("test", "kept_rows"): test_df[keep["test"]],
    }
    train_sets = {
        "all_players_model": train_df,
        "filtered_model": train_df[keep["train"]],
    }

    records: list[dict[str, Any]] = []
    roll_col = next(c for c in feature_cols if c.startswith("pts_roll"))
    for (split, rows), part in eval_sets.items():
        records.append(
            {"model": "Naive_Roll10", "trained_on": "-", "split": split, "scored_on": rows,
             "n_rows": len(part), **compute_metrics(part[TARGET_COL], part[roll_col])}
        )

    for trained_on, tr in train_sets.items():
        for name, estimator in get_models().items():
            estimator.fit(tr[feature_cols], tr[TARGET_COL])
            for (split, rows), part in eval_sets.items():
                pred = estimator.predict(part[feature_cols])
                records.append(
                    {"model": name, "trained_on": trained_on, "split": split,
                     "scored_on": rows, "n_rows": len(part),
                     "n_train": len(tr), **compute_metrics(part[TARGET_COL], pred)}
                )
            print(f"[Absence filter] {trained_on:18s} {name} done")

    results = pd.DataFrame(records)
    results.insert(0, "feature_set", feature_set)
    results.to_csv(out_dir / "absence_filter_metrics.csv", index=False)

    # Side-by-side test RMSE table
    test = results[results["split"] == "test"]
    table = test.pivot_table(
        index="model", columns=["trained_on", "scored_on"], values="rmse"
    )
    print("\n=== Test RMSE: all players vs. long-absence players removed ===")
    print(table.to_string(float_format=lambda v: f"{v:.4f}"))

    _save_absence_plot(test, out_dir, max_missed_games)
    return results


def _save_absence_plot(test: pd.DataFrame, out_dir: Path, max_missed_games: int) -> None:
    """Bar chart of test RMSE, all-players model vs filtered model, on both row sets."""
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ml = test[test["model"] != "Naive_Roll10"].copy()
    ml["training data"] = ml["trained_on"].map(
        {"all_players_model": "All players", "filtered_model": "Long absences removed"}
    )
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, rows, title in [
        (axes[0], "kept_rows", "Scored on kept players only"),
        (axes[1], "all_rows", "Scored on all players"),
    ]:
        part = ml[ml["scored_on"] == rows]
        sns.barplot(data=part, x="model", y="rmse", hue="training data", ax=ax)
        naive = test[(test["model"] == "Naive_Roll10") & (test["scored_on"] == rows)]["rmse"]
        if not naive.empty:
            ax.axhline(float(naive.iloc[0]), color="gray", ls="--", lw=1.2, label="Naive Roll10")
        lo = part["rmse"].min()
        ax.set_ylim(lo - 0.15, max(part["rmse"].max(), float(naive.iloc[0])) + 0.08)
        ax.set_title(f"{title} (2025-26 test)")
        ax.set_xlabel("Model")
        ax.set_ylabel("Test RMSE (points)")
        ax.tick_params(axis="x", rotation=15)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(
        f"Effect of removing players who missed more than {max_missed_games} straight team games",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "absence_filter_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_position_comparison(
    df_raw: pd.DataFrame,
    feature_set: str = "box_score",
    window: int = 10,
    max_missed_games: int = 20,
    positions_path: Path | str | None = None,
    results_dir: Path | str = RESULTS_DIR / "with_position",
) -> pd.DataFrame:
    """Add player position (PG=1 ... C=5) as one feature and compare with/without it.

    Starts from the long-absence-filtered data (players who missed more than
    `max_missed_games` straight team games are removed). Both versions are trained and
    scored on exactly the same rows, so the only difference is the position column.
    """
    from src.data_loader import drop_long_absence_players
    from src.positions import POSITIONS_CSV, add_position_feature

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kept_raw, dropped = drop_long_absence_players(df_raw, max_missed_games=max_missed_games)
    df_feat, base_cols = build_features(kept_raw, feature_set=feature_set, window=window, min_periods=window)
    df_feat, pos_cols, coverage = add_position_feature(
        df_feat, base_cols, positions_path=positions_path or POSITIONS_CSV
    )
    print(
        f"[Position] Removed {len(dropped)} long-absence players. Position found for "
        f"{coverage['rows_same_season']:.1%} of rows (same season) + "
        f"{coverage['rows_other_season']:.1%} (other season); dropped "
        f"{coverage['rows_unmatched']:.1%} unmatched rows ({coverage['players_unmatched']} players)."
    )
    (out_dir / "position_coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")

    train_df, val_df, test_df = split_by_season(df_feat)
    records: list[dict[str, Any]] = []
    roll_col = next(c for c in base_cols if c.startswith("pts_roll"))
    for split, part in (("val", val_df), ("test", test_df)):
        records.append({"model": "Naive_Roll10", "features": "-", "split": split,
                        **compute_metrics(part[TARGET_COL], part[roll_col])})

    for label, cols in (("without_position", base_cols), ("with_position", pos_cols)):
        for name, estimator in get_models().items():
            estimator.fit(train_df[cols], train_df[TARGET_COL])
            for split, part in (("val", val_df), ("test", test_df)):
                records.append({"model": name, "features": label, "split": split,
                                **compute_metrics(part[TARGET_COL], estimator.predict(part[cols]))})
            if label == "with_position" and hasattr(estimator, "feature_importances_"):
                imp = pd.Series(estimator.feature_importances_, index=cols).sort_values(ascending=False)
                print(f"[Position] RF importance of position: {imp['position']:.4f} "
                      f"(rank {list(imp.index).index('position') + 1} of {len(cols)})")
            print(f"[Position] {label:16s} {name} done")

    results = pd.DataFrame(records)
    results.insert(0, "feature_set", feature_set)
    results["n_train"], results["n_val"], results["n_test"] = len(train_df), len(val_df), len(test_df)
    results.to_csv(out_dir / "position_metrics.csv", index=False)

    test = results[results["split"] == "test"]
    print("\n=== Test RMSE: without vs. with position (same rows) ===")
    print(test.pivot_table(index="model", columns="features", values="rmse")
          .to_string(float_format=lambda v: f"{v:.4f}"))

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ml = test[test["model"] != "Naive_Roll10"]
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    sns.barplot(data=ml, x="model", y="rmse", hue="features",
                hue_order=["without_position", "with_position"], ax=ax)
    naive = float(test.loc[test["model"] == "Naive_Roll10", "rmse"].iloc[0])
    ax.axhline(naive, color="gray", ls="--", lw=1.2, label="Naive Roll10")
    ax.set_ylim(ml["rmse"].min() - 0.15, max(ml["rmse"].max(), naive) + 0.08)
    ax.set_title("Test RMSE with and without position (2025-26)")
    ax.set_xlabel("Model")
    ax.set_ylabel("Test RMSE (points)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "position_comparison.png", dpi=300)
    plt.close(fig)
    return results


def run_poly_comparison(
    df_raw: pd.DataFrame,
    feature_set: str = "box_score",
    window: int = 10,
    max_missed_games: int = 20,
    degree: int = 2,
    positions_path: Path | str | None = None,
    results_dir: Path | str = RESULTS_DIR / "with_poly",
) -> pd.DataFrame:
    """Add degree-`degree` polynomial features (squares + pairwise products) and compare.

    Starts from the position setup: long-absence players removed, box-score rolling
    features plus position. PolynomialFeatures runs inside each model's Pipeline before
    StandardScaler, so it is fitted on the training seasons only. Ridge and the MLP use
    the same fixed settings as get_models() in both versions. Random Forest is left out: trees already
    model products/thresholds of features, and 190 columns make it slow.
    Both versions use exactly the same rows.
    """
    from sklearn.preprocessing import PolynomialFeatures

    from src.data_loader import drop_long_absence_players
    from src.positions import POSITIONS_CSV, add_position_feature

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kept_raw, dropped = drop_long_absence_players(df_raw, max_missed_games=max_missed_games)
    df_feat, base_cols = build_features(kept_raw, feature_set=feature_set, window=window, min_periods=window)
    df_feat, cols, _ = add_position_feature(df_feat, base_cols, positions_path=positions_path or POSITIONS_CSV)
    train_df, val_df, test_df = split_by_season(df_feat)
    X_tr, y_tr = train_df[cols], train_df[TARGET_COL]
    X_va, y_va = val_df[cols], val_df[TARGET_COL]
    X_te, y_te = test_df[cols], test_df[TARGET_COL]

    n_poly = PolynomialFeatures(degree=degree, include_bias=False).fit(X_tr.iloc[:5]).n_output_features_
    print(f"[Poly] {len(cols)} features -> {n_poly} with degree-{degree} polynomial terms "
          f"| Train: {len(train_df):,} Val: {len(val_df):,} Test: {len(test_df):,}")

    base = get_models()
    records: list[dict[str, Any]] = []
    roll_col = next(c for c in base_cols if c.startswith("pts_roll"))
    for split, y, X in (("val", y_va, X_va), ("test", y_te, X_te)):
        records.append({"model": "Naive_Roll10", "features": "-", "n_features": 1,
                        "split": split, **compute_metrics(y, X[roll_col])})

    for label, use_poly in (("no_poly", False), ("poly", True)):
        for name in ("Ridge_Regression", "MLP_Regressor"):
            est = clone(base[name])
            if use_poly:
                est.steps.insert(0, ("poly", PolynomialFeatures(degree=degree, include_bias=False)))
            est.fit(X_tr, y_tr)
            for split, y, X in (("val", y_va, X_va), ("test", y_te, X_te)):
                records.append({"model": name, "features": label,
                                "n_features": n_poly if use_poly else len(cols),
                                "split": split, **compute_metrics(y, est.predict(X))})
            print(f"[Poly] {label:7s} {name} done")

    results = pd.DataFrame(records)
    results.insert(0, "feature_set", f"{feature_set}+position")
    results["n_train"], results["n_val"], results["n_test"] = len(train_df), len(val_df), len(test_df)
    results.to_csv(out_dir / "poly_metrics.csv", index=False)

    test = results[results["split"] == "test"]
    print("\n=== Test RMSE: without vs. with polynomial features (same rows) ===")
    print(test.pivot_table(index="model", columns="features", values="rmse")
          .to_string(float_format=lambda v: f"{v:.4f}"))

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ml = test[test["model"] != "Naive_Roll10"]
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(7, 4.6))
    sns.barplot(data=ml, x="model", y="rmse", hue="features", hue_order=["no_poly", "poly"], ax=ax)
    naive = float(test.loc[test["model"] == "Naive_Roll10", "rmse"].iloc[0])
    ax.axhline(naive, color="gray", ls="--", lw=1.2, label="Naive Roll10")
    ax.set_ylim(ml["rmse"].min() - 0.15, max(ml["rmse"].max(), naive) + 0.08)
    ax.set_title(f"Test RMSE with and without degree-{degree} polynomial features (2025-26)")
    ax.set_xlabel("Model")
    ax.set_ylabel("Test RMSE (points)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "poly_comparison.png", dpi=300)
    plt.close(fig)
    return results
