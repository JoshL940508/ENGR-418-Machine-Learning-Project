"""End-to-end pipeline entrypoint for NBA player points prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import DATA_DIR, FEATURE_SETS, RESULTS_DIR
from src.data_loader import load_all_seasons
from src.evaluate import (
    generate_plots,
    plot_overfitting_curves,
    run_error_analysis,
    run_shap_analysis,
)
from src.features import build_features
from src.train import (
    run_ablation_study,
    run_long_absence_comparison,
    run_poly_comparison,
    run_position_comparison,
    train_and_evaluate,
)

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
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run the 3-way feature ablation study (minimal, box_score, full_context).",
    )
    parser.add_argument(
        "--analysis",
        action="store_true",
        help="Run subgroup error analysis and SHAP interpretability (full_context).",
    )
    parser.add_argument(
        "--curves",
        action="store_true",
        help=(
            "Only plot training vs. validation RMSE curves for Ridge, RF and MLP "
            "(full_context) and skip retraining; --analysis also makes these curves."
        ),
    )
    parser.add_argument(
        "--drop-long-absences",
        action="store_true",
        help=(
            "Only run the long-absence experiment: retrain without players who missed "
            "more than --max-missed-games straight team games and compare. Writes to "
            "<results-dir>/no_long_absences/ (uses --feature-set)."
        ),
    )
    parser.add_argument(
        "--max-missed-games",
        type=int,
        default=20,
        help="Absence threshold in team games for --drop-long-absences (default: 20, ~1/4 season).",
    )
    parser.add_argument(
        "--add-position",
        action="store_true",
        help=(
            "Only run the position experiment: drop long absences, add player position "
            "(PG=1 ... C=5) as one feature and compare. Needs data/player_positions.csv "
            "(python -m src.positions). Writes to <results-dir>/with_position/."
        ),
    )
    parser.add_argument(
        "--poly",
        action="store_true",
        help=(
            "Only run the polynomial-feature experiment on the --add-position setup "
            "(long absences removed + position): degree-2 terms for Ridge and MLP, "
            "compared with/without on the same rows. Writes to <results-dir>/with_poly/."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Loading seasons from: {args.data_dir.resolve()}")
    df_raw = load_all_seasons(args.data_dir)
    print(f"Loaded {len(df_raw):,} rows across seasons: {sorted(df_raw['season'].unique())}")

    if args.poly:
        run_poly_comparison(
            df_raw,
            feature_set=args.feature_set,
            window=args.window,
            max_missed_games=args.max_missed_games,
            results_dir=args.results_dir / "with_poly",
        )
        return

    if args.add_position:
        run_position_comparison(
            df_raw,
            feature_set=args.feature_set,
            window=args.window,
            max_missed_games=args.max_missed_games,
            results_dir=args.results_dir / "with_position",
        )
        return

    if args.drop_long_absences:
        run_long_absence_comparison(
            df_raw,
            feature_set=args.feature_set,
            window=args.window,
            max_missed_games=args.max_missed_games,
            results_dir=args.results_dir / "no_long_absences",
        )
        return

    if args.curves:
        df_fc, fc_cols = build_features(
            df_raw, feature_set="full_context", window=args.window, min_periods=args.window
        )
        plot_overfitting_curves(df_fc, fc_cols, results_dir=args.results_dir)
        return

    if args.ablation:
        primary_fs = args.feature_set if args.feature_set != "box_score" else "full_context"
        run_ablation_study(
            df_raw,
            feature_sets=FEATURE_SETS,
            window=args.window,
            results_dir=args.results_dir,
            primary_feature_set=primary_fs,
        )
    else:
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
    if args.analysis:
        run_error_analysis(results_dir=args.results_dir)
        df_fc, fc_cols = build_features(
            df_raw, feature_set="full_context", window=args.window, min_periods=args.window
        )
        run_shap_analysis(df_fc, fc_cols, results_dir=args.results_dir)
        plot_overfitting_curves(df_fc, fc_cols, results_dir=args.results_dir)


if __name__ == "__main__":
    main()
