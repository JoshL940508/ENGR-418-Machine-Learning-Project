"""End-to-end pipeline entrypoint for NBA player points prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import DATA_DIR, FEATURE_SETS, RESULTS_DIR
from src.data_loader import load_all_seasons
from src.evaluate import generate_plots
from src.features import build_features
from src.train import train_and_evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the NBA player next-game points prediction pipeline."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory containing game_logs_*.parquet files.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory to write metrics, predictions, and figures.",
    )
    parser.add_argument(
        "--feature-set",
        choices=FEATURE_SETS,
        default="box_score",
        help="Feature set to build (minimal, box_score, full_context).",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=10,
        help="Rolling lookback window size in games (default: 10).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Loading seasons from: {args.data_dir.resolve()}")
    df_raw = load_all_seasons(args.data_dir)
    print(f"Loaded {len(df_raw):,} rows across seasons: {sorted(df_raw['season'].unique())}")

    df_feat, feature_cols = build_features(
        df_raw, feature_set=args.feature_set, window=args.window, min_periods=args.window
    )
    print(
        f"Prepared {len(df_feat):,} modeled rows using feature_set='{args.feature_set}' "
        f"({len(feature_cols)} features)."
    )

    train_and_evaluate(
        df_feat,
        feature_cols,
        results_dir=args.results_dir,
        feature_set=args.feature_set,
    )
    generate_plots(results_dir=args.results_dir)
    print(f"Pipeline complete. Artifacts saved to: {args.results_dir.resolve()}")


if __name__ == "__main__":
    main()
