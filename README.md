# ENGR 418: NBA Player Next-Game Points Prediction

A reproducible machine learning pipeline for predicting individual NBA player points (`pts`) in their upcoming game using multi-season historical box-score logs (`2021-22` through `2025-26`).

## Project Objective

Predicting single-game player scoring is a noisy temporal regression problem affected by usage, shooting efficiency, minutes played, fatigue, and opponent defense. This project establishes a **leakage-free chronological modeling framework** across 5 NBA seasons, comparing naive heuristics against linear and tree-based models and quantifying the impact of domain-specific basketball features.

## Dataset

Located in `data/` as five season-level Parquet files (`game_logs_2021-22.parquet` to `game_logs_2025-26.parquet`), containing player-game box scores (`pts`, `minutes`, `reb`, `ast`, `fgm/fga`, `fg3m/fg3a`, `ftm/fta`, `oreb`, `dreb`, `stl`, `blk`, `tov`, `pf`, `plus_minus`, `home`, `team`, `opponent`, `game_date`).

## Methodology (Phase 1 Baseline)

- **Strict Leakage Prevention**: For a player's game at index $t$, rolling statistics are computed strictly from prior games $[t-10, t-1]$ via `.shift(1).rolling(10).mean()` to predict row $t$'s `pts`.
- **Chronological Season Split** (configured in `src/config.py`):
  - **Train**: `2021-22`, `2022-23`, `2023-24`
  - **Validation**: `2024-25`
  - **Test**: `2025-26`
- **Feature Sets (`--feature-set`)**:
  - `minimal`: 10-game rolling `pts`, `minutes`, `pf` (3 features)
  - `box_score` (default): 10-game rolling averages of all 17 box-score stats
  - `full_context`: `box_score` + multi-window/contextual features (PR #2)
- **Baseline Models**: `Naive_Roll10`, `Ridge_Regression`, `Random_Forest`.

## Repository Structure

```text
ENGR-418-Machine-Learning-Project/
├── data/                   # Five seasons of NBA game logs (.parquet)
├── src/
│   ├── __init__.py
│   ├── config.py           # Shared paths, season splits, feature-set constants
│   ├── data_loader.py      # Multi-season loading & chronological splitting
│   ├── features.py         # Leakage-free rolling & contextual feature engineering
│   ├── train.py            # Model registry, training & MAE/RMSE/R² evaluation
│   ├── evaluate.py         # Figures + error analysis & SHAP extension hooks
│   └── 418_Project.ipynb   # Initial exploratory Colab prototype
├── results/                # Generated metrics, predictions, and figures/
├── run_pipeline.py         # End-to-end CLI entrypoint
├── CONTRIBUTING.md         # Team roles, ML contracts & PR workflow
├── requirements.txt
└── README.md
```

## Phase 1 Baseline Results (17-Feature Rolling Box-Score)

Evaluated strictly chronologically across 121,054 modeled player-games (`Train: 70,224 | Val: 25,180 | Test: 25,650`):

| Model | Val MAE | Val RMSE | Val R² | Test MAE | Test RMSE | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Naive_Roll10` | 4.7675 | 6.2317 | 0.5007 | 4.7141 | 6.1760 | 0.4927 |
| `Ridge_Regression` | 4.7318 | 6.1468 | 0.5142 | 4.6907 | 6.1070 | 0.5040 |
| `Random_Forest` | 4.7521 | 6.1595 | 0.5122 | 4.7143 | 6.1180 | 0.5022 |

## Quick Start

```bash
pip install -r requirements.txt
python run_pipeline.py --feature-set box_score
```

Outputs are saved to `results/metrics.csv`, `results/metrics.json`, `results/test_predictions.csv`, `results/feature_importances_random_forest.csv`, and `results/figures/`. See [CONTRIBUTING.md](CONTRIBUTING.md) for team conventions, file ownership, and PR ordering.
