"""Model training and chronological evaluation for NBA player points prediction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED, RESULTS_DIR, TARGET_COL
from src.data_loader import split_by_season


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics (MAE, RMSE, R^2)."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def get_models() -> dict[str, object]:
    """Return benchmark scikit-learn compatible estimators.

    TODO(Member 2 - PR #3): Register additional models (e.g., LightGBM, XGBoost,
    MLPRegressor) and add validation-set hyperparameter tuning here.
    """
    return {
        "Ridge_Regression": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]
        ),
        "Random_Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }


def train_and_evaluate(
    df_feat: pd.DataFrame,
    feature_cols: list[str],
    results_dir: Path | str = RESULTS_DIR,
    feature_set: str = "box_score",
) -> pd.DataFrame:
    """Train models chronologically and save metrics, importances, and test predictions."""
    out_dir = Path(results_dir)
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

        if hasattr(estimator, "feature_importances_"):
            importances = (
                pd.Series(estimator.feature_importances_, index=feature_cols)
                .sort_values(ascending=False)
                .rename_axis("feature")
                .reset_index(name="importance")
            )
            importances.to_csv(out_dir / f"feature_importances_{name.lower()}.csv", index=False)

    metrics_df = pd.DataFrame(records)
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
