"""Data loading and chronological season-splitting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import DATA_DIR, TARGET_COL, TEST_SEASONS, TRAIN_SEASONS, VAL_SEASONS


def load_all_seasons(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """Load, concatenate, deduplicate, and chronologically sort all game-log parquet files."""
    data_path = Path(data_dir)
    parquet_files = sorted(data_path.glob("game_logs_*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(
            f"No 'game_logs_*.parquet' files found in: {data_path.resolve()}"
        )

    frames = [pd.read_parquet(path) for path in parquet_files]
    df = pd.concat(frames, ignore_index=True)

    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.dropna(subset=[TARGET_COL]).drop_duplicates(subset=["player_id", "game_id"])
    df = df.sort_values(["player_id", "game_date", "game_id"]).reset_index(drop=True)
    return df


def split_by_season(
    df: pd.DataFrame,
    train_seasons: Iterable[str] = TRAIN_SEASONS,
    val_seasons: Iterable[str] = VAL_SEASONS,
    test_seasons: Iterable[str] = TEST_SEASONS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset strictly by season to prevent future data leakage."""
    train_set = set(train_seasons)
    val_set = set(val_seasons)
    test_set = set(test_seasons)

    train_df = df[df["season"].isin(train_set)].copy()
    val_df = df[df["season"].isin(val_set)].copy()
    test_df = df[df["season"].isin(test_set)].copy()
    return train_df, val_df, test_df


def find_long_absence_players(
    df: pd.DataFrame,
    max_missed_games: int = 20,
) -> pd.DataFrame:
    """Return players who missed more than `max_missed_games` straight team games.

    For each pair of a player's consecutive appearances, we count how many games the
    player's team (the team of the later appearance) played in between. Off-seasons add
    nothing because only regular-season games are in the data. The default of 20 is a
    quarter of an 82-game season. The data cannot say why a player was absent (injury,
    out of the rotation, G League, unsigned), and only gaps between two appearances are
    counted. This uses all seasons, so it is a data-cleaning choice, not something known
    at prediction time.
    """
    team_games = df.drop_duplicates(["team", "game_id"])
    team_dates = {
        team: np.sort(g["game_date"].to_numpy()) for team, g in team_games.groupby("team")
    }

    ordered = df.sort_values(["player_id", "game_date", "game_id"]).copy()
    ordered["prev_date"] = ordered.groupby("player_id")["game_date"].shift()
    pairs = ordered.dropna(subset=["prev_date"])
    missed = [
        np.searchsorted(team_dates[team], cur, side="left")
        - np.searchsorted(team_dates[team], prev, side="right")
        for team, cur, prev in zip(
            pairs["team"], pairs["game_date"].to_numpy(), pairs["prev_date"].to_numpy()
        )
    ]
    pairs = pairs.assign(missed_games=missed)

    worst = pairs.loc[pairs.groupby("player_id")["missed_games"].idxmax()]
    summary = worst.set_index("player_id")[["player_name", "missed_games", "prev_date", "game_date"]]
    summary = summary.rename(
        columns={
            "missed_games": "longest_missed_team_games",
            "prev_date": "absent_after",
            "game_date": "returned_on",
        }
    )
    summary["games_played"] = df.groupby("player_id").size()
    flagged = summary[summary["longest_missed_team_games"] > max_missed_games]
    return flagged.sort_values("longest_missed_team_games", ascending=False).reset_index()


def drop_long_absence_players(
    df: pd.DataFrame,
    max_missed_games: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove every game of players flagged by `find_long_absence_players`."""
    dropped = find_long_absence_players(df, max_missed_games=max_missed_games)
    kept = df[~df["player_id"].isin(dropped["player_id"])].reset_index(drop=True)
    return kept, dropped
