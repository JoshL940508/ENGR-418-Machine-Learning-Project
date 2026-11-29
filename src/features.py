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


def _add_full_context_features(
    df_feat: pd.DataFrame,
    feature_cols: list[str],
    window: int,
    min_periods: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Append strictly prior-game multi-window, efficiency, schedule, and opponent features."""
    grouped = df_feat.groupby("player_id", sort=False)

    # 1. Multi-window rolling means (3, 5, 20 games) without dropping extra rows
    multi_window_specs = [
        ("pts", 3, 3),
        ("pts", 5, 5),
        ("pts", 20, min_periods),
        ("minutes", 3, 3),
        ("minutes", 5, 5),
        ("minutes", 20, min_periods),
        ("fga", 3, 3),
        ("fga", 5, 5),
        ("fga", 20, min_periods),
        ("fta", 5, 5),
        ("fg3a", 5, 5),
    ]
    for col, win, mp in multi_window_specs:
        name = f"{col}_roll{win}"
        df_feat[name] = grouped[col].transform(
            lambda s, w=win, m=mp: s.shift(1).rolling(window=w, min_periods=m).mean()
        )
        feature_cols.append(name)

    # 2. EWMA (recent form), volatility, and momentum trends
    for col in ("pts", "minutes", "fga"):
        ewm_name = f"{col}_ewm5"
        df_feat[ewm_name] = grouped[col].transform(
            lambda s: s.shift(1).ewm(span=5, adjust=False).mean()
        )
        feature_cols.append(ewm_name)

    for col in ("pts", "minutes"):
        std_name = f"{col}_std{window}"
        df_feat[std_name] = grouped[col].transform(
            lambda s: s.shift(1).rolling(window=window, min_periods=min_periods).std()
        )
        feature_cols.append(std_name)

    df_feat["pts_trend_5_20"] = df_feat["pts_roll5"] - df_feat["pts_roll20"]
    df_feat["minutes_trend_5_20"] = df_feat["minutes_roll5"] - df_feat["minutes_roll20"]
    feature_cols.extend(["pts_trend_5_20", "minutes_trend_5_20"])

    # 3. Season-to-date expanding averages (fallback to roll10 on season opener)
    season_grouped = df_feat.groupby(["player_id", "season"], sort=False)
    for col in ("pts", "minutes", "fga"):
        s_name = f"{col}_season_avg"
        season_avg = season_grouped[col].transform(
            lambda s: s.shift(1).expanding(min_periods=1).mean()
        )
        df_feat[s_name] = season_avg.fillna(df_feat[f"{col}_roll{window}"])
        feature_cols.append(s_name)

    # 4. Rolling shooting efficiency & per-minute rates (from shifted 10-game sums)
    sum_cols = ("pts", "minutes", "fgm", "fga", "fg3m", "fg3a", "fta")
    sums = {
        col: grouped[col].transform(
            lambda s: s.shift(1).rolling(window=window, min_periods=min_periods).sum()
        )
        for col in sum_cols
    }
    df_feat["ts_pct_roll10"] = sums["pts"] / (2.0 * (sums["fga"] + 0.44 * sums["fta"]) + 1e-6)
    df_feat["efg_pct_roll10"] = (sums["fgm"] + 0.5 * sums["fg3m"]) / (sums["fga"] + 1e-6)
    df_feat["pts_per_min_roll10"] = sums["pts"] / (sums["minutes"] + 1e-6)
    df_feat["fga_per_min_roll10"] = sums["fga"] / (sums["minutes"] + 1e-6)
    df_feat["fta_rate_roll10"] = sums["fta"] / (sums["fga"] + 1e-6)
    df_feat["fg3a_rate_roll10"] = sums["fg3a"] / (sums["fga"] + 1e-6)
    feature_cols.extend(
        [
            "ts_pct_roll10",
            "efg_pct_roll10",
            "pts_per_min_roll10",
            "fga_per_min_roll10",
            "fta_rate_roll10",
            "fg3a_rate_roll10",
        ]
    )

    # 5. Pre-game schedule & venue context
    df_feat["is_home"] = df_feat["home"].astype(int)
    prev_date = grouped["game_date"].shift(1)
    df_feat["rest_days"] = (df_feat["game_date"] - prev_date).dt.days.clip(lower=0, upper=7)
    df_feat["is_b2b"] = (df_feat["rest_days"] == 1).astype(int)
    feature_cols.extend(["is_home", "rest_days", "is_b2b"])

    # 6. Opponent defensive & team offensive context (strictly prior games)
    team_games = (
        df_feat.groupby(["game_id", "game_date", "team", "opponent"], as_index=False)[TARGET_COL]
        .sum()
        .rename(columns={TARGET_COL: "team_game_pts"})
    )

    # Points scored by `team` against `opponent` == points allowed by `opponent`
    team_games = team_games.sort_values(["opponent", "game_date", "game_id"])
    opp_grp = team_games.groupby("opponent", sort=False)["team_game_pts"]
    team_games["opp_pts_allowed_roll5"] = opp_grp.transform(
        lambda s: s.shift(1).rolling(window=5, min_periods=1).mean()
    )
    team_games["opp_pts_allowed_roll10"] = opp_grp.transform(
        lambda s: s.shift(1).rolling(window=10, min_periods=1).mean()
    )

    # Team scoring pace prior to game_date
    team_games = team_games.sort_values(["team", "game_date", "game_id"])
    team_games["team_pts_scored_roll10"] = team_games.groupby("team", sort=False)[
        "team_game_pts"
    ].transform(lambda s: s.shift(1).rolling(window=10, min_periods=1).mean())

    ctx_cols = [
        "game_id",
        "team",
        "opponent",
        "opp_pts_allowed_roll5",
        "opp_pts_allowed_roll10",
        "team_pts_scored_roll10",
    ]
    n_before = len(df_feat)
    df_feat = df_feat.merge(
        team_games[ctx_cols],
        on=["game_id", "team", "opponent"],
        how="left",
        validate="many_to_one",
    )
    assert len(df_feat) == n_before, "Context merge unexpectedly changed row count."

    df_feat["player_pts_share_roll10"] = df_feat[f"pts_roll{window}"] / (
        df_feat["team_pts_scored_roll10"] + 1e-6
    )
    feature_cols.extend(
        [
            "opp_pts_allowed_roll5",
            "opp_pts_allowed_roll10",
            "team_pts_scored_roll10",
            "player_pts_share_roll10",
        ]
    )
    return df_feat, feature_cols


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
    - "full_context": box-score features + multi-window, efficiency, schedule, and
      opponent defensive features (51 features).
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
        df_feat, feature_cols = _add_full_context_features(
            df_feat, feature_cols, window=window, min_periods=min_periods
        )

    df_feat = df_feat.dropna(subset=feature_cols + [TARGET_COL]).reset_index(drop=True)
    return df_feat, feature_cols


def build_baseline_features(
    df: pd.DataFrame,
    window: int = 10,
    min_periods: int = 10,
) -> tuple[pd.DataFrame, list[str]]:
    """Convenience wrapper for the default 17-feature rolling box-score baseline."""
    return build_features(df, feature_set="box_score", window=window, min_periods=min_periods)
