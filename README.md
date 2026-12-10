# ENGR 418: NBA Player Next-Game Points Prediction

A reproducible, leakage-free machine learning pipeline that predicts how many points an NBA player will score in their next game, trained on five seasons of box-score logs (`2021-22` through `2025-26`, ~121K player-games).

## Project Objective

Single-game scoring is a noisy prediction problem driven by role, shot volume, minutes, rest, and opponent defense. We build a strictly chronological framework that compares a naive baseline against linear, tree-based, and neural models, and measures how much hand-built basketball features improve accuracy over raw box-score averages.

## Key Findings

- **All learned models beat the naive baseline.** The best model (Ridge Regression) lowers test RMSE from **6.176 → 5.972** and raises R² from **0.493 → 0.526**.
- **Features matter more than the choice of model.** Going from 17 to 51 features lowers RMSE by ~0.13, while all ML models finish within 0.02 RMSE of each other.
- **Big scoring nights are hard to predict.** Every model under-predicts 30+ point games by ~11.5 points on average and over-predicts 0–9 point games by ~3 points. The models predict close to a player's average.
- **Recent minutes, shot volume, and long-term scoring level drive predictions.** SHAP on Ridge Regression ranks `minutes_ewm5`, `fga_ewm5`, `fga_season_avg`, and `pts_roll20` highest. Long rest (`rest_days`) *lowers* predictions, which is consistent with players returning from injury on limited minutes.

## Dataset

Five season-level Parquet files in `data/` (`game_logs_2021-22.parquet` to `game_logs_2025-26.parquet`) with per-player box scores: `pts`, `minutes`, `reb`, `ast`, `fgm/fga`, `fg3m/fg3a`, `ftm/fta`, `oreb`, `dreb`, `stl`, `blk`, `tov`, `pf`, `plus_minus`, `home`, `team`, `opponent`, `game_date`.

## Methodology

- **No future leakage:** every feature for game *t* is computed only from games before *t* (`.shift(1)` before every rolling/expanding window; opponent features use only earlier dates).
- **Chronological split by season:**
  - Train: `2021-22`, `2022-23`, `2023-24` (70,224 rows)
  - Validation: `2024-25` (25,180 rows), used for feature-set decisions
  - Test: `2025-26` (25,650 rows), held out until final evaluation
- **Feature sets (`--feature-set`):**
  - `minimal` (4): 10-game rolling `pts`, `minutes`, `fgm`, `fga`
  - `box_score` (17): 10-game rolling averages of all box-score stats
  - `full_context` (51): `box_score` + 3/5/20-game windows, 5-game EWMAs, volatility, momentum, season-to-date averages, TS%/eFG%/per-minute rates, home/rest/back-to-back, and opponent defense / team scoring context
- **Models:** `Naive_Roll10`, `Ridge_Regression`, `Random_Forest`, `MLP_Regressor`
- **Hyperparameters:** each model uses one fixed setting with no validation search: Ridge (α = 1), Random Forest (200 trees, max depth 10, min 5 samples per leaf) and MLP (64-32 hidden units, early stopping). Ridge and the MLP standardize features first.

## Results (`full_context`, 51 features)

| Model | Val MAE | Val RMSE | Val R² | Test MAE | Test RMSE | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Naive_Roll10` | 4.7675 | 6.2317 | 0.5007 | 4.7141 | 6.1760 | 0.4927 |
| `Ridge_Regression` | **4.6175** | **6.0217** | **0.5338** | 4.5803 | **5.9718** | **0.5257** |
| `MLP_Regressor` | **4.6175** | 6.0435 | 0.5304 | **4.5734** | 5.9857 | 0.5235 |
| `Random_Forest` | 4.6427 | 6.0385 | 0.5312 | 4.6080 | 5.9980 | 0.5215 |

![Model comparison](results/figures/model_comparison.png)

### Feature Set Comparison (best test RMSE per feature set)

| Feature Set | # Features | Best Test RMSE | Best Model |
| :--- | :---: | :---: | :--- |
| `minimal` | 4 | 6.1246 | `MLP_Regressor` |
| `box_score` | 17 | 6.1069 | `Ridge_Regression` |
| `full_context` | 51 | **5.9718** | `Ridge_Regression` |

![Feature set comparison](results/figures/ablation_comparison.png)

### Error Analysis

Test-season errors grouped by player role (recent minutes) and by actual points scored (`results/error_analysis.csv`):

- **By role:** MAE rises from ~3.3 (bench, <15 min) to ~4.5 (rotation) to ~5.6 (starters, >28 min), while bias stays near zero in every group.
- **By points scored:** MAE grows from ~3.9 (0–9 pts) to ~11.5 (30+ pts). All models share the same pattern, so the missing piece is information they don't have (injuries, lineups, game script), not model capacity.

![Error by scoring tier](results/figures/error_by_scoring_tier.png)
![Error by role](results/figures/error_by_role.png)

### Feature Importance (SHAP)

SHAP values from Ridge Regression on a 3,000-game test sample (`results/shap_importance_ridge.csv`):

![SHAP summary](results/figures/shap_beeswarm_ridge.png)

Top features by mean |SHAP|: `minutes_ewm5` (2.24), `fga_ewm5` (1.25), `fga_season_avg` (1.05), `pts_roll20` (1.02), `fga_roll10` (0.89). Context features (`rest_days`, `opp_pts_allowed_roll10`) add smaller but consistent effects.

## Repository Structure

```text
├── data/                   # Five seasons of NBA game logs (.parquet)
├── src/
│   ├── config.py           # Paths, season splits, feature-set names
│   ├── data_loader.py      # Multi-season loading & chronological split
│   ├── features.py         # Leakage-free rolling & context features
│   ├── train.py            # Models, ablation study
│   ├── evaluate.py         # Plots, error analysis, SHAP
│   └── 418_Project.ipynb   # Early exploratory Colab prototype
├── results/                # Metrics, importances, figures/
├── report/                 # IEEE LaTeX report & drafts
├── run_pipeline.py         # End-to-end command-line entry point
├── CONTRIBUTING.md         # Team roles, ML rules & PR workflow
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt

# Final results: models + error analysis + SHAP + overfitting curves
python run_pipeline.py --feature-set full_context --analysis

# 3-way feature ablation study
python run_pipeline.py --ablation
```

Outputs are written to `results/` (`metrics.csv`, `error_analysis.csv`, `shap_importance_ridge.csv`, `test_predictions.csv`, and others) and `results/figures/`.

## Limitations & Future Work

- No injury, lineup, or minutes-restriction data, the main cause of large misses on breakout and low-minute games.
- Predictions are single numbers; adding prediction intervals (quantile regression) would better show how uncertain a single game is.
- Player-specific or opponent-matchup models could help capture star-level variation.
