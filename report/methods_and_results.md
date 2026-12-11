# Methods and Results (Modeling, Feature Ablation, and Diagnostics)

## 1. Methods

### 1.1 Problem Formulation and Chronological Evaluation Protocol
We formulate next-game NBA player scoring prediction as a supervised tabular regression task with target variable `pts` (points scored by player $i$ in game $t$). To prevent any future data leakage, all features are computed strictly from prior games ($< t$) using `.shift(1)` prior to rolling/expanding windows, and the dataset is partitioned strictly by NBA season (`src/config.py`, `src/data_loader.py`):

- **Training set (`2021-22`, `2022-23`, `2023-24`):** 70,224 modeled player-games
- **Validation set (`2024-25`):** 25,180 modeled player-games (used for feature-set selection and overfitting/complexity diagnostics)
- **Test set (`2025-26`):** 25,650 modeled player-games (held out until final evaluation)

Total modeled rows across all three splits: **121,054 player-games**. Model accuracy is evaluated using Mean Absolute Error (MAE, in points), Root Mean Squared Error (RMSE, in points), and Coefficient of Determination ($R^2$).

### 1.2 Model Suite and Fixed Hyperparameters
Four predictors spanning heuristic, linear, bagged tree, and neural architectures are compared under identical chronological splits and fixed hyperparameters (no validation grid search; `src/train.py`, random seed `42`):

1. **`Naive_Roll10` (Heuristic Baseline):** Predicts $\hat{y}_{i,t} = \text{pts\_roll10}_{i,t}$, the player's unweighted 10-game rolling points average prior to game $t$.
2. **`Ridge_Regression` (L2-Regularized Linear Model):** `StandardScaler` followed by `Ridge(alpha=1.0)`, providing strong bias-variance control under collinear rolling/multi-window features.
3. **`Random_Forest` (Bagged Decision Trees):** `RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_leaf=5)` averaging decorrelated regression trees.
4. **`MLP_Regressor` (Feed-Forward Neural Network):** `StandardScaler` followed by `MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.01, learning_rate_init=0.001, batch_size=256, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, max_iter=120)` so the `2024-25` validation season remains strictly out-of-sample.

### 1.3 Three-Way Feature Ablation Design
To quantify the marginal predictive value of engineered basketball domain features, `run_ablation_study()` evaluates all four models across three nested feature sets (`src/features.py`) using identical sample counts (70,224 train / 25,180 val / 25,650 test):

1. **`minimal` (3 features):** 10-game rolling `pts`, `minutes`, and `fga`.
2. **`box_score` (17 features):** 10-game rolling averages across all 17 individual box-score statistics (`pts`, `minutes`, `reb`, `ast`, `fgm`, `fga`, `fg3m`, `fg3a`, `ftm`, `fta`, `oreb`, `dreb`, `stl`, `blk`, `tov`, `pf`, `plus_minus`).
3. **`full_context` (51 features):** `box_score` plus multi-window rolling averages (3/5/20 games), 5-game EWMAs (`pts`, `minutes`, `fga`), 10-game scoring/minutes volatility (`std`), 5-vs-20 game momentum trends, season-to-date expanding averages, 10-game shooting efficiency and per-minute rates (`TS%`, `eFG%`, `pts/min`, `fga/min`, `fta_rate`, `fg3a_rate`), venue/rest schedule context (`is_home`, `rest_days`, `is_b2b`), and strictly prior team/opponent scoring context (`opp_pts_allowed_roll5`, `opp_pts_allowed_roll10`, `team_pts_scored_roll10`, `player_pts_share_roll10`).

---

## 2. Results

### 2.1 Model Comparison (`full_context`, 51 Features)
Table 1 summarizes validation (`2024-25`) and held-out test (`2025-26`) performance for all four models on the `full_context` feature set (`results/metrics.csv`).

| Model | Val MAE | Val RMSE | Val $R^2$ | Test MAE | Test RMSE | Test $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Naive_Roll10` | 4.7675 | 6.2317 | 0.5007 | 4.7141 | 6.1760 | 0.4927 |
| `Ridge_Regression` | **4.6175** | **6.0217** | **0.5338** | 4.5803 | **5.9718** | **0.5257** |
| `MLP_Regressor` | **4.6175** | 6.0435 | 0.5304 | **4.5734** | 5.9857 | 0.5235 |
| `Random_Forest` | 4.6427 | 6.0385 | 0.5312 | 4.6080 | 5.9980 | 0.5215 |

**Key Observations:**
- All three learned models substantially outperform the `Naive_Roll10` baseline on the `2025-26` test set, lowering RMSE by **0.1780–0.2042 points** and raising $R^2$ from **0.4927 to 0.5215–0.5257**.
- `Ridge_Regression` achieves the lowest RMSE (**5.9718**) and highest $R^2$ (**0.5257**) on the test set, while `MLP_Regressor` achieves the lowest Test MAE (**4.5734** vs. `4.5803` for Ridge and `4.7141` for Naive).
- The competitiveness of regularized linear regression alongside tree-based and neural models indicates that once rich continuous multi-window, efficiency, and opponent-defense features are explicitly constructed in `full_context`, the conditional expectation of next-game scoring behaves predominantly additively and smoothly, while single-game shooting noise limits complex nonlinear models from gaining an RMSE margin over `Ridge_Regression`.

### 2.2 Three-Way Feature Ablation Study
Table 2 presents held-out `2025-26` test metrics across all three feature sets (`results/ablation_metrics.csv`, visualized in `results/figures/ablation_comparison.png`).

| Feature Set | Features | Model | Test MAE | Test RMSE | Test $R^2$ |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `minimal` | 3 | `Naive_Roll10` | 4.7141 | 6.1760 | 0.4927 |
| `minimal` | 3 | `Ridge_Regression` | 4.7063 | 6.1285 | 0.5005 |
| `minimal` | 3 | `Random_Forest` | 4.7287 | 6.1455 | 0.4977 |
| `minimal` | 3 | `MLP_Regressor` | 4.7024 | 6.1247 | 0.5011 |
| `box_score` | 17 | `Ridge_Regression` | 4.6907 | 6.1070 | 0.5040 |
| `box_score` | 17 | `Random_Forest` | 4.7143 | 6.1180 | 0.5022 |
| `box_score` | 17 | `MLP_Regressor` | 4.7160 | 6.1175 | 0.5023 |
| `full_context` | 51 | `Ridge_Regression` | 4.5803 | **5.9718** | **0.5257** |
| `full_context` | 51 | `Random_Forest` | 4.6080 | 5.9980 | 0.5215 |
| `full_context` | 51 | `MLP_Regressor` | **4.5734** | 5.9857 | 0.5235 |

**Ablation Takeaways:**
1. **`minimal` -> `box_score` (3 -> 17 features):** Adding 14 additional rolling box-score volume and defense/efficiency proxies (`fgm`, `reb`, `ast`, `fg3m`, `fg3a`, `ftm`, `fta`, `tov`, `plus_minus`, etc.) reduces best-model test RMSE from **6.1247** (`MLP_Regressor`) to **6.1070** (`Ridge_Regression`), a **-0.0177 RMSE** improvement (+0.0029 $R^2$).
2. **`box_score` -> `full_context` (17 -> 51 features):** Adding multi-window/EWMA form, season-to-date priors, efficiency rates, schedule/rest, and opponent defensive context produces a much larger leap—dropping best test RMSE from **6.1070** (`Ridge_Regression`) to **5.9718** (`Ridge_Regression`), an additional **-0.1352 RMSE** reduction (+0.0217 $R^2$).
3. Across all model families, **feature engineering contributes over 5x more error reduction than switching model architectures** within a fixed feature set (`full_context` vs. `box_score` saves 0.1352 RMSE, whereas the spread across learned ML models on `full_context` is 0.0262 RMSE).

### 2.3 Overfitting Curves and Position Diagnostic
- **Overfitting Curves (`results/overfitting_curves.csv`, `results/figures/overfitting_curves.png`):** Sweeping Ridge $\alpha \in [0.01, 100000]$, Random Forest `max_depth` $\in [2, 25]$, and MLP epochs $1\text{–}120$ on train vs. `2024-25` validation splits confirms that the `~6.0` RMSE ceiling is not caused by underfitting or overfitting. Ridge remains virtually flat through $\alpha \le 100$ (`train=6.0269`, `val=6.0217` at $\alpha=1.0$); Random Forest begins memorizing training noise past `max_depth=8` (`train` drops `6.3663 -> 3.6272` while `val` worsens `6.0428 -> 6.0917`); and MLP validation RMSE reaches its minimum at epoch 14 (`6.0444`) before rising to `6.1413` by epoch 120, validating early stopping.
- **Player Position Experiment (`results/with_position/position_metrics.csv`, `position_coverage.json`):** On 64,287 long-absence-filtered rows (99.4% same-season position lookup across `PG`–`C`, 3 unmatched players dropped), adding position to `box_score` produces negligible or slightly negative test RMSE impact (`Ridge`: `6.0825 -> 6.0822`, `Random_Forest`: `6.0893 -> 6.0907`, `MLP_Regressor`: `6.0899 -> 6.1010`), demonstrating that continuous rolling box-score profiles already capture player role.
