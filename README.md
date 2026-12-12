# ENGR 418: NBA Player Next-Game Points Prediction

ENGR 418 group project predicting how many points (`pts`) an NBA player will score in their next game using five seasons of historical box-score logs (`2021-22` to `2025-26`, 121,054 modeled player-games).

## Project Objective

Predicting single-game player scoring is noisy because individual games depend on playing time, shot volume, shooting efficiency, rest, and opponent defense. We set up a chronological pipeline that compares a naive 10-game rolling average against Ridge Regression, Random Forest, and an MLP Regressor, and measures how much engineered basketball features improve accuracy over raw rolling box-score averages.

## Summary of Results

- Ridge Regression gave the best test RMSE (**5.9718**, R² **0.5257**) compared to the 10-game naive baseline (**6.1760** RMSE, R² **0.4927**). MLP Regressor achieved the lowest test MAE (**4.5734**).
- Feature engineering had a bigger impact than model choice: going from 17 to 51 features lowered test RMSE by about 0.135 points, while the three ML models all finished within 0.0262 RMSE of each other on `full_context`.
- Every model under-predicts 30+ point games by around 11.5 points on average and over-predicts 0-9 point games by around 3 points, since predictions stay close to a player's typical scoring average.
- Standardized Ridge coefficients rank recent minutes (`minutes_ewm5`, +2.81), recent shot attempts (`fga_ewm5`, +1.59), season shot volume (`fga_season_avg`, +1.32), and 20-game scoring average (`pts_roll20`, +1.29) highest, while longer rest (`rest_days`, -0.28) slightly lowers predictions.

## Dataset

Five season-level Parquet files in `data/` (`game_logs_2021-22.parquet` to `game_logs_2025-26.parquet`) sourced from [`Sangameshsb/nba-game-logs`](https://huggingface.co/datasets/Sangameshsb/nba-game-logs/tree/main) on Hugging Face, containing per-player box scores: `pts`, `minutes`, `reb`, `ast`, `fgm/fga`, `fg3m/fg3a`, `ftm/fta`, `oreb`, `dreb`, `stl`, `blk`, `tov`, `pf`, `plus_minus`, `home`, `team`, `opponent`, and `game_date`. For the position check, `data/player_positions.csv` maps season-level player positions (`PG`-`C`) from Basketball-Reference via `python -m src.positions`.

## Methodology

- **No future leakage:** Every feature for game *t* uses `.shift(1)` before rolling or expanding calculations so only games prior to *t* are used. Team and opponent stats are also aggregated strictly from earlier dates.
- **Chronological split:**
  - Train: `2021-22`, `2022-23`, `2023-24` (70,224 rows)
  - Validation: `2024-25` (25,180 rows, used for feature-set comparisons and complexity checks)
  - Test: `2025-26` (25,650 rows, held out for final evaluation)
- **Feature sets (`--feature-set`):**
  - `minimal` (3): 10-game rolling `pts`, `minutes`, `fga`
  - `box_score` (17): 10-game rolling averages of all 17 box-score stats
  - `full_context` (51): `box_score` plus 3/5/20-game windows, 5-game EWMAs, volatility, momentum trends, season-to-date averages, TS%/eFG%/per-minute rates, home/rest/back-to-back flags, and opponent defense / team scoring features
- **Models:** `Naive_Roll10`, `Ridge_Regression`, `Random_Forest`, `MLP_Regressor`
- **Settings:** Each model uses fixed settings: Ridge (`alpha=1.0`), Random Forest (200 trees, `max_depth=10`, `min_samples_leaf=5`), and MLP (64-32 hidden units, early stopping). Ridge and MLP standardize features before fitting.

## Results (`full_context`, 51 features)

| Model | Val MAE | Val RMSE | Val R² | Test MAE | Test RMSE | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Naive_Roll10` | 4.7675 | 6.2317 | 0.5007 | 4.7141 | 6.1760 | 0.4927 |
| `Ridge_Regression` | 4.6175 | **6.0217** | **0.5338** | 4.5803 | **5.9718** | **0.5257** |
| `MLP_Regressor` | 4.6175 | 6.0435 | 0.5304 | **4.5734** | 5.9857 | 0.5235 |
| `Random_Forest` | 4.6427 | 6.0385 | 0.5312 | 4.6080 | 5.9980 | 0.5215 |

![Model comparison](results/figures/model_comparison.png)

### Feature Set Comparison (best test RMSE per feature set)

| Feature Set | # Features | Best Test RMSE | Best Model |
| :--- | :---: | :---: | :--- |
| `minimal` | 3 | 6.1247 | `MLP_Regressor` |
| `box_score` | 17 | 6.1070 | `Ridge_Regression` |
| `full_context` | 51 | **5.9718** | `Ridge_Regression` |

![Feature set comparison](results/figures/ablation_comparison.png)

### Diagnostics: Overfitting Curves and Position Check

- Complexity curves (`results/overfitting_curves.csv`): Sweeping Ridge `alpha` (0.01 to 100,000), Random Forest `max_depth` (2 to 25), and MLP epochs (1 to 120) on train (`2021-24`) vs. validation (`2024-25`) shows the ~6.0 RMSE floor is driven by game-to-game noise rather than underfitting or overfitting. Ridge stays nearly flat (`train 6.027`, `val 6.022` for `alpha <= 100`), Random Forest starts overfitting past `max_depth=8` (`val 6.043` to `6.092`), and MLP validation RMSE reaches its lowest point at epoch 14 (`6.044`) before rising to `6.141`.

![Overfitting curves](results/figures/overfitting_curves.png)

- Player position check (`results/with_position/position_metrics.csv`): On 64,287 long-absence-filtered rows (99.4% same-season match across `PG`-`C`, 3 unmatched players dropped), adding discrete position labels to `box_score` had almost no effect on test RMSE (`Ridge`: 6.0825 to 6.0822, `Random_Forest`: 6.0893 to 6.0907, `MLP_Regressor`: 6.0899 to 6.1010), since rolling box-score stats already capture player role.

### Error Analysis

Test-set errors grouped by player minutes tier and actual points scored (`results/error_analysis.csv`):

- By role: MAE rises from about 3.3 (bench, <15 min) to 4.5 (rotation, 15-28 min) to 5.6 (starters, >28 min), with mean bias close to zero in each group.
- By points scored: MAE grows from about 3.9 (0-9 pts) to 11.5 (30+ pts). Every model shows the same pattern because pre-game lineup, injury, and game-script information is not in the dataset.

![Error by scoring tier](results/figures/error_by_scoring_tier.png)
![Error by role](results/figures/error_by_role.png)

### Feature Weights (Ridge Regression)

Standardized linear weights from Ridge Regression on `full_context` (`results/feature_importances_ridge_regression.csv`):

![Ridge coefficients](results/figures/ridge_coefficients.png)

Top positive standardized weights (points per 1 SD): `minutes_ewm5` (+2.81), `fga_ewm5` (+1.59), `fga_season_avg` (+1.32), `pts_roll20` (+1.29), while overlapping rolling windows split weight (for example, `fga_roll10` = -1.18). Context features (`rest_days` -0.28, `opp_pts_allowed_roll10` +0.22) add smaller adjustments.

## Repository Structure

```text
├── data/                   # NBA game logs (.parquet) & player_positions.csv
├── src/
│   ├── config.py           # Paths, season splits, feature-set names
│   ├── data_loader.py      # Data loading, seasonal split & long-absence filter
│   ├── features.py         # Rolling and context features
│   ├── positions.py        # Basketball-Reference position scraper & encoder (PG=1..C=5)
│   ├── train.py            # Models, ablation study, & auxiliary comparison runners
│   ├── evaluate.py         # Plots, error analysis & overfitting curves
│   └── 418_Project.ipynb   # Initial exploratory Colab notebook
├── results/                # Metrics, importances, overfitting_curves, with_position/, figures/
├── run_pipeline.py         # Main CLI script
├── CONTRIBUTING.md         # Team roles & PR workflow
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt

# Run models, error analysis, and overfitting curves
python run_pipeline.py --feature-set full_context --analysis

# Run 3-way feature ablation study (minimal, box_score, full_context)
python run_pipeline.py --ablation

# Diagnostic experiments
python run_pipeline.py --curves              # Training vs. validation complexity curves
python run_pipeline.py --add-position        # Position feature diagnostic (box_score)
python run_pipeline.py --drop-long-absences  # Long-absence sensitivity check
python run_pipeline.py --poly                # Degree-2 polynomial feature check
```

Outputs are written to `results/` (`metrics.csv`, `error_analysis.csv`, `feature_importances_ridge_regression.csv`, `test_predictions.csv`, and others) and `results/figures/`.

## Limitations and Future Work

- The dataset only uses historical box scores and has no injury, lineup, or minutes-restriction data, which drives most of the error on breakout and low-minute games.
- Models output point estimates without prediction intervals (such as quantile regression) to show game-to-game uncertainty.
- Player-specific or matchup-specific features could help capture star-level variation.

## Team and Contributions

| Member | Primary Contributions |
| :--- | :--- |
| **`rcxiao43`** | Built the leakage-free pipeline (`data_loader.py`, `run_pipeline.py`, `CONTRIBUTING.md`; PR #1), engineered 51 `full_context` features (`features.py`; PR #2), and standardized the 4-model setup (PR #5, #6, #9). |
| **`Muunii329`** | Added `MLP_Regressor` and the 3-way feature ablation runner (`train.py`; PR #3). |
| **`JoshL940508`** | Implemented subgroup error analysis and `README.md` (`evaluate.py`; PR #4); added overfitting curves, long-absence filter, position check (`positions.py`), and polynomial checks (PR #7); updated `minimal` to 3 features (PR #8). |
