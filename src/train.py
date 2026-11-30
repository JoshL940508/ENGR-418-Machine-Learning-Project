"""Model training, validation tuning, and chronological ablation for NBA points prediction."""

from __future__ import annotations

import json
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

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


def get_models(
    tuned_params: dict[str, dict[str, Any]] | None = None,
    random_state: int = RANDOM_SEED,
) -> dict[str, object]:
    """Return benchmark scikit-learn compatible estimators.

    Includes linear (Ridge), bagging (Random Forest), gradient boosted trees
    (LightGBM, XGBoost), and neural (MLPRegressor) models. Optional `tuned_params`
    overrides default hyperparameters per model name.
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
        "LightGBM": LGBMRegressor(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=5,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
            verbosity=0,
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

    if tuned_params:
        for name, params in tuned_params.items():
            if name in models and params:
                models[name].set_params(**params)

    return models


def get_tuning_grids() -> dict[str, list[dict[str, Any]]]:
    """Return curated hyperparameter candidate lists for chronological val tuning."""
    return {
        "Ridge_Regression": [
            {"model__alpha": alpha}
            for alpha in (0.1, 1.0, 10.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0)
        ],
        "Random_Forest": [
            {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 10, "max_features": 0.5},
            {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 5, "max_features": 1.0},
            {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 20, "max_features": 0.5},
            {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 40, "max_features": "sqrt"},
            {"n_estimators": 250, "max_depth": 12, "min_samples_leaf": 20, "max_features": 0.5},
            {"n_estimators": 250, "max_depth": 12, "min_samples_leaf": 40, "max_features": 0.7},
            {"n_estimators": 250, "max_depth": 14, "min_samples_leaf": 30, "max_features": "sqrt"},
            {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 50, "max_features": 0.5},
        ],
        "LightGBM": [
            {"learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7, "reg_alpha": 0.0, "reg_lambda": 1.0},
            {"learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0},
            {"learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.85, "reg_alpha": 1.0, "reg_lambda": 5.0},
            {"learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0},
            {"learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 30, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.85, "reg_alpha": 0.0, "reg_lambda": 1.0},
            {"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 30, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_alpha": 0.0, "reg_lambda": 1.0},
            {"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 80, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0},
            {"learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 120, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7, "reg_alpha": 2.0, "reg_lambda": 10.0},
        ],
        "XGBoost": [
            {"learning_rate": 0.03, "max_depth": 3, "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 0.0, "reg_lambda": 1.0},
            {"learning_rate": 0.03, "max_depth": 4, "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0},
            {"learning_rate": 0.03, "max_depth": 4, "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.85, "reg_alpha": 1.0, "reg_lambda": 5.0},
            {"learning_rate": 0.03, "max_depth": 5, "min_child_weight": 30, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0},
            {"learning_rate": 0.03, "max_depth": 6, "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 2.0, "reg_lambda": 10.0},
            {"learning_rate": 0.05, "max_depth": 3, "min_child_weight": 15, "subsample": 0.8, "colsample_bytree": 0.85, "reg_alpha": 0.0, "reg_lambda": 1.0},
            {"learning_rate": 0.05, "max_depth": 4, "min_child_weight": 30, "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 1.0, "reg_lambda": 5.0},
            {"learning_rate": 0.05, "max_depth": 5, "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0},
        ],
        "MLP_Regressor": [
            {"model__hidden_layer_sizes": (64,), "model__alpha": 1e-3, "model__learning_rate_init": 1e-3},
            {"model__hidden_layer_sizes": (64,), "model__alpha": 1e-2, "model__learning_rate_init": 1e-3},
            {"model__hidden_layer_sizes": (64, 32), "model__alpha": 1e-2, "model__learning_rate_init": 1e-3},
            {"model__hidden_layer_sizes": (64, 32), "model__alpha": 1e-1, "model__learning_rate_init": 5e-4},
            {"model__hidden_layer_sizes": (128, 64), "model__alpha": 1e-2, "model__learning_rate_init": 5e-4},
            {"model__hidden_layer_sizes": (128, 64), "model__alpha": 1e-1, "model__learning_rate_init": 1e-3},
        ],
    }


def _json_safe(obj: Any) -> Any:
    """Convert tuples/numpy scalars into JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def _fit_tuning_candidate(
    model_name: str,
    base_estimator: object,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    random_state: int = RANDOM_SEED,
) -> tuple[dict[str, Any], np.ndarray]:
    """Fit one tuning candidate strictly on X_train and predict on X_val."""
    resolved = deepcopy(params)
    if model_name == "LightGBM":
        estimator = LGBMRegressor(
            n_estimators=1000,
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
            **params,
        )
        estimator.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        resolved["n_estimators"] = int(estimator.best_iteration_ or 1000)
        val_pred = estimator.predict(X_val)
    elif model_name == "XGBoost":
        estimator = XGBRegressor(
            n_estimators=1000,
            early_stopping_rounds=40,
            eval_metric="rmse",
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
            verbosity=0,
            **params,
        )
        estimator.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        best_iter = getattr(estimator, "best_iteration", None)
        resolved["n_estimators"] = int(best_iter + 1) if best_iter is not None else 1000
        val_pred = estimator.predict(X_val)
    else:
        estimator = clone(base_estimator)
        estimator.set_params(**params)
        estimator.fit(X_train, y_train)
        val_pred = estimator.predict(X_val)

    return resolved, np.asarray(val_pred)


def tune_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    results_dir: Path | str | None = RESULTS_DIR,
    feature_set: str = "full_context",
    random_state: int = RANDOM_SEED,
    save_outputs: bool = True,
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Tune all registered models strictly on the chronological validation split (2024-25).

    Candidates are fitted only on (X_train, y_train) and ranked by lowest validation RMSE.
    The test set is never accessed during hyperparameter selection.
    """
    base_models = get_models(random_state=random_state)
    grids = get_tuning_grids()

    records: list[dict[str, Any]] = []
    best_params_by_model: dict[str, dict[str, Any]] = {}
    best_summary: dict[str, dict[str, Any]] = {}

    for model_name, base_estimator in base_models.items():
        candidates = grids.get(model_name, [{}])
        model_trials: list[dict[str, Any]] = []

        for idx, params in enumerate(candidates, start=1):
            t0 = time.perf_counter()
            resolved_params, val_pred = _fit_tuning_candidate(
                model_name=model_name,
                base_estimator=base_estimator,
                params=params,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                random_state=random_state,
            )
            elapsed = time.perf_counter() - t0
            val_metrics = compute_metrics(y_val, val_pred)
            trial = {
                "feature_set": feature_set,
                "model": model_name,
                "trial": idx,
                "params_json": json.dumps(_json_safe(resolved_params), sort_keys=True),
                "val_mae": val_metrics["mae"],
                "val_rmse": val_metrics["rmse"],
                "val_r2": val_metrics["r2"],
                "fit_seconds": round(elapsed, 2),
                "is_best": False,
                "_resolved_params": resolved_params,
            }
            model_trials.append(trial)

        best_idx = min(range(len(model_trials)), key=lambda i: model_trials[i]["val_rmse"])
        model_trials[best_idx]["is_best"] = True
        best_trial = model_trials[best_idx]
        best_params_by_model[model_name] = best_trial["_resolved_params"]
        best_summary[model_name] = {
            "feature_set": feature_set,
            "best_params": _json_safe(best_trial["_resolved_params"]),
            "val_mae": best_trial["val_mae"],
            "val_rmse": best_trial["val_rmse"],
            "val_r2": best_trial["val_r2"],
        }

        for trial in model_trials:
            trial.pop("_resolved_params", None)
            records.append(trial)

        print(
            f"[Tune:{feature_set}] {model_name:16s} | Best Val RMSE={best_trial['val_rmse']:.4f} "
            f"MAE={best_trial['val_mae']:.4f} R²={best_trial['val_r2']:.4f} | "
            f"Params={best_trial['params_json']}"
        )

    tuning_df = pd.DataFrame(records)
    if save_outputs and results_dir is not None:
        out_dir = Path(results_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tuning_df.to_csv(out_dir / "tuning_results.csv", index=False)
        (out_dir / "best_params.json").write_text(
            json.dumps(best_summary, indent=2), encoding="utf-8"
        )

    return best_params_by_model, tuning_df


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
    tuned_params: dict[str, dict[str, Any]] | None = None,
    tune: bool = False,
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

    if tune and tuned_params is None:
        tuned_params, _ = tune_models(
            X_train,
            y_train,
            X_val,
            y_val,
            results_dir=out_dir,
            feature_set=feature_set,
            save_outputs=save_outputs,
        )

    models = get_models(tuned_params=tuned_params)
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
    tune: bool = True,
    primary_feature_set: str = "full_context",
) -> pd.DataFrame:
    """Run a 3-way feature ablation study across minimal, box_score, and full_context.

    Saves `ablation_metrics.csv` and `ablation_metrics.json`, plus primary model outputs
    (`metrics.csv`, `test_predictions.csv`, feature importances, and tuning artifacts) for
    `primary_feature_set` so downstream visualization and evaluation scripts stay aligned.
    """
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ablation_frames: list[pd.DataFrame] = []
    before_after_rows: list[dict[str, Any]] = []
    primary_artifacts: dict[str, Any] = {}

    for fs in feature_sets:
        df_feat, feature_cols = build_features(
            df_raw, feature_set=fs, window=window, min_periods=window
        )
        train_df, val_df, test_df = split_by_season(df_feat)

        tuned_params: dict[str, dict[str, Any]] | None = None
        if tune:
            if fs == primary_feature_set:
                untuned_df = train_and_evaluate(
                    df_feat,
                    feature_cols,
                    results_dir=out_dir,
                    feature_set=fs,
                    tuned_params=None,
                    tune=False,
                    save_outputs=False,
                )
                for row in untuned_df.to_dict(orient="records"):
                    before_after_rows.append({"stage": "default", **row})

            tuned_params, tuning_df = tune_models(
                train_df[feature_cols],
                train_df[TARGET_COL],
                val_df[feature_cols],
                val_df[TARGET_COL],
                results_dir=out_dir,
                feature_set=fs,
                save_outputs=(fs == primary_feature_set),
            )
            if fs == primary_feature_set:
                primary_artifacts["tuning_df"] = tuning_df
                primary_artifacts["tuned_params"] = tuned_params

        metrics_df = train_and_evaluate(
            df_feat,
            feature_cols,
            results_dir=out_dir,
            feature_set=fs,
            tuned_params=tuned_params,
            tune=False,
            save_outputs=(fs == primary_feature_set),
        )
        if tune and fs == primary_feature_set:
            for row in metrics_df.to_dict(orient="records"):
                before_after_rows.append({"stage": "tuned", **row})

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
    if before_after_rows:
        pd.DataFrame(before_after_rows).to_csv(
            out_dir / "tuning_before_after.csv", index=False
        )

    _save_ablation_plot(ablation_df, out_dir)

    print("\n=== 3-Way Feature Ablation Summary (Test Split) ===")
    test_summary = ablation_df[ablation_df["split"] == "test"][
        ["feature_set", "n_features", "model", "mae", "rmse", "r2"]
    ]
    print(test_summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return ablation_df
