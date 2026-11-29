"""Data loading and chronological season-splitting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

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
