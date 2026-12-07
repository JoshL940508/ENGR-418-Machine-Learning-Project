# ENGR 418: NBA Player Next-Game Points Prediction

A reproducible, leakage-free machine learning pipeline that predicts how many points an NBA player will score in their next game, trained on five seasons of box-score logs (`2021-22` through `2025-26`, ~121K player-games).

## Project Objective

Single-game scoring is a noisy prediction problem driven by role, shot volume, minutes, rest, and opponent defense. We build a strictly chronological framework that compares a naive baseline against linear, tree-based, boosted, and neural models, and measures how much hand-built basketball features improve accuracy over raw box-score averages.

## Key Findings

- **All learned models beat the naive baseline.** The best model (Ridge Regression) lowers test RMSE from **6.176 → 5.972** and raises R² from **0.493 → 0.526**.
- **Features matter more than the choice of model.** Going from 17 to 51 features lowers RMSE by ~0.13, while all five tuned models finish within 0.02 RMSE of each other.
- **Big scoring nights are hard to predict.** Every model under-predicts 30+ point games by ~11.5 points on average and over-predicts 0–9 point games by ~3 points. The models predict close to a player's average.
- **Long-term scoring level and shot volume drive predictions.** SHAP ranks `pts_roll20`, `fga_ewm5`, and `pts_season_avg` highest. Long rest (`rest_days`) *lowers* predictions, which is consistent with players returning from injury on limited minutes.

## Dataset

Five season-level Parquet files in `data/` (`game_logs_2021-22.parquet` to `game_logs_2025-26.parquet`) with per-player box scores: `pts`, `minutes`, `reb`, `ast`, `fgm/fga`, `fg3m/fg3a`, `ftm/fta`, `oreb`, `dreb`, `stl`, `blk`, `tov`, `pf`, `plus_minus`, `home`, `team`, `opponent`, `game_date`.

## Methodology

- **No future leakage:** every feature for game *t* is computed only from games before *t* (`.shift(1)` before every rolling/expanding window; opponent features use only earlier dates).
- **Chronological split by season:**
  - Train: `2021-22`, `2022-23`, `2023-24` (70,224 rows)
  - Validation: `2024-25` (25,180 rows), used for tuning and feature-set decisions
  - Test: `2025-26` (25,650 rows), held out until final evaluation
- **Feature sets (`--feature-set`):**
  - `minimal` (3): 10-game rolling `pts`, `minutes`, `pf`
  - `box_score` (17): 10-game rolling averages of all box-score stats
  - `full_context` (51): `box_score` + 3/5/20-game windows, 5-game EWMAs, volatility, momentum, season-to-date averages, TS%/eFG%/per-minute rates, home/rest/back-to-back, and opponent defense / team scoring context
- **Models:** `Naive_Roll10`, `Ridge_Regression`, `Random_Forest`, `LightGBM`, `XGBoost`, `MLP_Regressor`
- **Tuning:** every candidate trains on the train seasons and the one with the lowest RMSE on the `2024-25` validation season wins (no shuffled CV, since that would leak future games into training).

## Results (`full_context`, 51 features, tuned)

| Model | Val MAE | Val RMSE | Val R² | Test MAE | Test RMSE | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Naive_Roll10` | 4.7675 | 6.2317 | 0.5007 | 4.7141 | 6.1760 | 0.4927 |
| `Ridge_Regression` | **4.6175** | **6.0217** | **0.5338** | 4.5803 | **5.9718** | **0.5257** |
| `XGBoost` | 4.6326 | 6.0233 | 0.5335 | 4.5932 | 5.9772 | 0.5248 |
| `LightGBM` | 4.6353 | 6.0269 | 0.5330 | 4.5967 | 5.9802 | 0.5244 |
| `MLP_Regressor` | **4.6175** | 6.0435 | 0.5304 | **4.5734** | 5.9857 | 0.5235 |
| `Random_Forest` | 4.6377 | 6.0351 | 0.5317 | 4.6011 | 5.9906 | 0.5227 |

![Model comparison](results/figures/model_comparison.png)

### Feature Set Comparison (best test RMSE per feature set)

| Feature Set | # Features | Best Test RMSE | Best Model |
| :--- | :---: | :---: | :--- |
| `minimal` | 3 | 6.1367 | `MLP_Regressor` |
| `box_score` | 17 | 6.1011 | `XGBoost` |
| `full_context` | 51 | **5.9718** | `Ridge_Regression` |

![Feature set comparison](results/figures/ablation_comparison.png)

### Error Analysis

Test-season errors grouped by player role (recent minutes) and by actual points scored (`results/error_analysis.csv`):

- **By role:** MAE rises from ~3.3 (bench, <15 min) to ~4.5 (rotation) to ~5.6 (starters, >28 min), while bias stays near zero in every group.
- **By points scored:** MAE grows from ~3.9 (0–9 pts) to ~11.5 (30+ pts). All models share the same pattern, so the missing piece is information they don't have (injuries, lineups, game script), not model capacity.

![Error by scoring tier](results/figures/error_by_scoring_tier.png)
![Error by role](results/figures/error_by_role.png)

### Feature Importance (SHAP)

SHAP values from tuned XGBoost on a 3,000-game test sample (`results/shap_importance_xgboost.csv`):

![SHAP summary](results/figures/shap_beeswarm_xgboost.png)

Top features by mean |SHAP|: `pts_roll20` (1.75), `fga_ewm5` (1.08), `pts_season_avg` (1.07), `pts_ewm5` (0.36), `player_pts_share_roll10` (0.30). Context features (`rest_days`, `opp_pts_allowed_roll10`) add smaller but consistent effects.

## Repository Structure

```text
├── data/                   # Five seasons of NBA game logs (.parquet)
├── src/
│   ├── config.py           # Paths, season splits, feature-set names
│   ├── data_loader.py      # Multi-season loading & chronological split
│   ├── features.py         # Leakage-free rolling & context features
│   ├── train.py            # Models, validation tuning, ablation study
│   ├── evaluate.py         # Plots, error analysis, SHAP
│   └── 418_Project.ipynb   # Early exploratory Colab prototype
├── results/                # Metrics, tuning results, importances, figures/
├── report/                 # Report drafts
├── run_pipeline.py         # End-to-end command-line entry point
├── CONTRIBUTING.md         # Team roles, ML rules & PR workflow
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt

# Final results: tuned models + error analysis + SHAP
python run_pipeline.py --feature-set full_context --tune --analysis

# 3-way feature ablation study
python run_pipeline.py --ablation
```

Outputs are written to `results/` (`metrics.csv`, `error_analysis.csv`, `shap_importance_xgboost.csv`, `test_predictions.csv`, and others) and `results/figures/`.

## Limitations & Future Work

- No injury, lineup, or minutes-restriction data, the main cause of large misses on breakout and low-minute games.
- Predictions are single numbers; adding prediction intervals (quantile regression) would better show how uncertain a single game is.
- Player-specific or opponent-matchup models could help capture star-level variation.