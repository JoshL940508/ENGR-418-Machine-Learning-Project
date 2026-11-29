"""Leakage-free feature engineering for next-game NBA player points prediction."""

from __future__ import annotations

import pandas as pd

from src.config import FEATURE_SETS, TARGET_COL

MINIMAL_STAT_COLS: list[str] = ["pts", "minutes", "pf"]

BOX_SCORE_STAT_COLS: list[str] = [
    "pts",
    "minutes",
    "reb",
    "ast",
    "fgm",
    "fga",
    "fg3m",
    "fg3a",
    "ftm",
    "fta",
    "oreb",
    "dreb",
    "stl",
    "blk",
    "tov",
    "pf",
    "plus_minus",
]

# Backward-compatible alias
ROLLING_STAT_COLS = BOX_SCORE_STAT_COLS


def build_features(
    df: pd.DataFrame,
    feature_set: str = "box_score",
    window: int = 10,
    min_periods: int = 10,
) -> tuple[pd.DataFrame, list[str]]:
    """Build leakage-free features strictly prior to each target game.

    For row t of a given player, rolling features summarize games [t - window, t - 1]
    via `.shift(1)` before `.rolling(...)`, and the target is row t's `pts`.

    Supported `feature_set` values:
    - "minimal": 10-game rolling averages of `pts`, `minutes`, `pf` (3 features).
    - "box_score": 10-game rolling averages of all 17 box-score stats (17 features).
    - "full_context": box-score features + multi-window/contextual features (PR #2).
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set={feature_set!r}. Choose from {FEATURE_SETS}.")

    df_feat = df.sort_values(["player_id", "game_date", "game_id"]).copy()
    grouped = df_feat.groupby("player_id", sort=False)

    stat_cols = MINIMAL_STAT_COLS if feature_set == "minimal" else BOX_SCORE_STAT_COLS
    feature_cols: list[str] = []
    for col in stat_cols:
        feat_name = f"{col}_roll{window}"
        df_feat[feat_name] = grouped[col].transform(
            lambda s: s.shift(1).rolling(window=window, min_periods=min_periods).mean()
        )
        feature_cols.append(feat_name)

    if feature_set == "full_context":
        # TODO(Member 1 - PR #2): Extend full_context with strictly prior-game features:
        # 1. Multi-window rolling & EWMA form (e.g., 3/5/10/20-game pts & minutes std/mean)
        # 2. Rolling shooting efficiency (TS%, eFG%) using shifted cumulative/window sums
        # 3. Schedule & venue context: home (int), rest_days since previous game, is_b2b
        # 4. Opponent defensive context: opponent rolling points allowed prior to game_date
        pass

    df_feat = df_feat.dropna(subset=feature_cols + [TARGET_COL]).reset_index(drop=True)
    return df_feat, feature_cols


def build_baseline_features(
    df: pd.DataFrame,
    window: int = 10,
    min_periods: int = 10,
) -> tuple[pd.DataFrame, list[str]]:
    """Convenience wrapper for the default 17-feature rolling box-score baseline."""
    return build_features(df, feature_set="box_score", window=window, min_periods=min_periods)
