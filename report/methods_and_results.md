# Methods and Results (Member 2: Modeling, Hyperparameter Tuning, and Feature Ablation)

## 1. Methods

### 1.1 Problem Formulation and Chronological Evaluation Protocol
We formulate next-game NBA player scoring prediction as a supervised tabular regression task with target variable `pts` (points scored by player $i$ in game $t$). To prevent any future data leakage, all features are computed strictly from prior games ($< t$) using `.shift(1)` prior to rolling/expanding windows, and the dataset is partitioned strictly by NBA season (`src/config.py`, `src/data_loader.py`):

- **Training set (`2021-22`, `2022-23`, `2023-24`):** 70,224 modeled player-games
- **Validation set (`2024-25`):** 25,180 modeled player-games (used exclusively for hyperparameter selection and feature-set ablation decisions)
- **Test set (`2025-26`):** 25,650 modeled player-games (held out until final evaluation)

Total modeled rows across all three splits: **121,054 player-games**. Model accuracy is evaluated using Mean Absolute Error (MAE, in points), Root Mean Squared Error (RMSE, in points), and Coefficient of Determination ($R^2$).

### 1.2 Model Suite
Six predictors spanning heuristic, linear, bagged tree, gradient-boosted tree, and neural architectures are compared under identical chronological splits (`src/train.py`):

1. **`Naive_Roll10` (Heuristic Baseline):** Predicts $\hat{y}_{i,t} = \text{pts\_roll10}_{i,t}$, the player's unweighted 10-game rolling points average prior to game $t$.
2. **`Ridge_Regression` (L2-Regularized Linear Model):** `StandardScaler` followed by `Ridge` regression, providing strong bias-variance control under collinear rolling/multi-window features.
3. **`Random_Forest` (Bagged Decision Trees):** `RandomForestRegressor` averaging decorrelated regression trees over bootstrap samples and feature subsets (`max_features`).
4. **`LightGBM` (Leaf-Wise Gradient Boosted Decision Trees):** `LGBMRegressor` growing trees leaf-wise with L1/L2 leaf regularization (`reg_alpha`, `reg_lambda`), feature subsampling (`colsample_bytree`), and row subsampling (`subsample`).
5. **`XGBoost` (Depth-Wise Histogram GBDT):** `XGBRegressor` (`tree_method="hist"`) with depth-bounded trees, `min_child_weight`, column/row subsampling, and L1/L2 regularization.
6. **`MLP_Regressor` (Feed-Forward Neural Network):** `StandardScaler` followed by a multi-layer perceptron (`MLPRegressor`, `batch_size=256`, internal early stopping on 10% of the training split so the `2024-25` validation season remains strictly out-of-sample).

### 1.3 Chronological Hyperparameter Tuning
Standard randomized or $k$-fold cross-validation shuffles observations across time and risks temporal leakage. Instead, `tune_models()` in `src/train.py` fits every candidate configuration strictly on the `2021-22`–`2023-24` training set and selects the configuration minimizing **validation RMSE** on the `2024-25` season (`results/tuning_results.csv`, `results/best_params.json`).

- **`Ridge_Regression` (9 candidates):** $\alpha \in \{0.1, 1, 10, 50, 100, 250, 500, 1000, 2000\}$.
- **`Random_Forest` (8 candidates):** `n_estimators` $\in \{200, 250, 300\}$, `max_depth` $\in \{8, 10, 12, 14\}$, `min_samples_leaf` $\in \{5, 10, 20, 30, 40, 50\}$, and `max_features` $\in \{0.5, 0.7, 1.0, \text{"sqrt"}\}$.
- **`LightGBM` (8 candidates):** `learning_rate` $\in \{0.03, 0.05\}$, `num_leaves` $\in \{15, 31, 63\}$, `min_child_samples` $\in \{30, 50, 80, 100, 120\}$, `colsample_bytree` $\in \{0.7, 0.8, 0.85\}$, `reg_alpha` $\in \{0.0, 1.0, 2.0\}$, `reg_lambda` $\in \{1.0, 5.0, 10.0\}$, with early stopping (`stopping_rounds=40`, max 1,000 trees) on `2024-25` to determine optimal `n_estimators`.
- **`XGBoost` (8 candidates):** `learning_rate` $\in \{0.03, 0.05\}$, `max_depth` $\in \{3, 4, 5, 6\}$, `min_child_weight` $\in \{15, 20, 30, 50\}$, `colsample_bytree` $\in \{0.7, 0.8, 0.85\}$, `reg_alpha` $\in \{0.0, 1.0, 2.0\}$, `reg_lambda` $\in \{1.0, 5.0, 10.0\}$, with `early_stopping_rounds=40` on `2024-25`.
- **`MLP_Regressor` (6 candidates):** `hidden_layer_sizes` $\in \{(64,), (64, 32), (128, 64)\}$, L2 penalty `alpha` $\in \{10^{-3}, 10^{-2}, 10^{-1}\}$, and `learning_rate_init` $\in \{5 \times 10^{-4}, 10^{-3}\}$.

### 1.4 Three-Way Feature Ablation Design
To quantify the marginal predictive value of engineered basketball domain features, `run_ablation_study()` evaluates all six models across three nested feature sets (`src/features.py`) using identical sample counts (70,224 train / 25,180 val / 25,650 test):

1. **`minimal` (3 features):** 10-game rolling `pts`, `minutes`, and `pf`.
2. **`box_score` (17 features):** 10-game rolling averages across all 17 individual box-score statistics (`pts`, `minutes`, `reb`, `ast`, `fgm`, `fga`, `fg3m`, `fg3a`, `ftm`, `fta`, `oreb`, `dreb`, `stl`, `blk`, `tov`, `pf`, `plus_minus`).
3. **`full_context` (51 features):** `box_score` plus multi-window rolling averages (3/5/20 games), 5-game EWMAs (`pts`, `minutes`, `fga`), 10-game scoring/minutes volatility (`std`), 5-vs-20 game momentum trends, season-to-date expanding averages, 10-game shooting efficiency and per-minute rates (`TS%`, `eFG%`, `pts/min`, `fga/min`, `fta_rate`, `fg3a_rate`), venue/rest schedule context (`is_home`, `rest_days`, `is_b2b`), and strictly prior team/opponent scoring context (`opp_pts_allowed_roll5`, `opp_pts_allowed_roll10`, `team_pts_scored_roll10`, `player_pts_share_roll10`).

---

## 2. Results

### 2.1 Hyperparameter Tuning Results (`full_context`, 51 Features)
Table 1 reports the best hyperparameters selected on the `2024-25` validation split and compares default vs. tuned performance (`results/tuning_before_after.csv`, `results/best_params.json`).

| Model | Selected Hyperparameters (Tuned on `2024-25` Val) | Default Val RMSE | Tuned Val RMSE | Default Test RMSE | Tuned Test RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Ridge_Regression` | `alpha=10.0` | 6.0217 | **6.0217** | 5.9718 | **5.9718** |
| `Random_Forest` | `n_estimators=200, max_depth=10, min_samples_leaf=20, max_features=0.5` | 6.0385 | **6.0351** | 5.9980 | **5.9906** |
| `LightGBM` | `lr=0.03, num_leaves=31, min_child_samples=50, colsample=0.7, subsample=0.8, reg_alpha=1.0, reg_lambda=5.0, n_estimators=164` | 6.0535 | **6.0269** | 6.0014 | **5.9802** |
| `XGBoost` | `lr=0.05, max_depth=5, min_child_weight=50, colsample=0.7, subsample=0.8, reg_alpha=1.0, reg_lambda=5.0, n_estimators=98` | 6.0464 | **6.0233** | 5.9907 | **5.9772** |
| `MLP_Regressor` | `hidden_layer_sizes=(64, 32), alpha=0.01, lr_init=0.001` | 6.0435 | **6.0435** | 5.9857 | **5.9857** |

Regularization and early stopping yielded the largest tuning improvements on the gradient boosted trees: `LightGBM` test RMSE improved by **0.0212** points (`6.0014 -> 5.9802`) and `XGBoost` test RMSE improved by **0.0135** points (`5.9907 -> 5.9772`), while `Random_Forest` improved by **0.0074** points (`5.9980 -> 5.9906`) when reducing `max_features` to `0.5` and increasing `min_samples_leaf` from `5` to `20` to curb overfitting to noisy single-game spikes.

### 2.2 Model Comparison (`full_context`, 51 Features)
Table 2 summarizes validation (`2024-25`) and held-out test (`2025-26`) performance for all six tuned models on the `full_context` feature set (`results/metrics.csv`).

| Model | Val MAE | Val RMSE | Val $R^2$ | Test MAE | Test RMSE | Test $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Naive_Roll10` | 4.7675 | 6.2317 | 0.5007 | 4.7141 | 6.1760 | 0.4927 |
| `Ridge_Regression` | **4.6175** | **6.0217** | **0.5338** | 4.5803 | **5.9718** | **0.5257** |
| `XGBoost` | 4.6326 | 6.0233 | 0.5335 | 4.5932 | 5.9772 | 0.5248 |
| `LightGBM` | 4.6353 | 6.0269 | 0.5330 | 4.5967 | 5.9802 | 0.5244 |
| `MLP_Regressor` | **4.6175** | 6.0435 | 0.5304 | **4.5734** | 5.9857 | 0.5235 |
| `Random_Forest` | 4.6377 | 6.0351 | 0.5317 | 4.6011 | 5.9906 | 0.5227 |

**Key Observations:**
- All five learned models substantially outperform the `Naive_Roll10` baseline on the `2025-26` test set, lowering RMSE by **0.1854–0.2042 points** and raising $R^2$ from **0.4927 to 0.5227–0.5257**.
- `Ridge_Regression` achieves the lowest RMSE (**5.9718**) and highest $R^2$ (**0.5257**) on the test set, closely followed by `XGBoost` (**5.9772** RMSE, **0.5248** $R^2$) and `LightGBM` (**5.9802** RMSE, **0.5244** $R^2$). Meanwhile, `MLP_Regressor` achieves the lowest Test MAE (**4.5734** vs. `4.5803` for Ridge and `4.7141` for Naive).
- The competitiveness of regularized linear regression alongside tuned GBDTs indicates that once rich continuous multi-window, efficiency, and opponent-defense features are explicitly constructed in `full_context`, the conditional expectation of next-game scoring behaves predominantly additively and smoothly, while single-game shooting noise limits complex nonlinear splits from gaining a large RMSE margin over `Ridge_Regression`.

### 2.3 Three-Way Feature Ablation Study
Table 3 presents held-out `2025-26` test metrics across all three feature sets (`results/ablation_metrics.csv`, visualized in `results/figures/ablation_comparison.png`).

| Feature Set | Features | Model | Test MAE | Test RMSE | Test $R^2$ |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `minimal` | 3 | `Naive_Roll10` | 4.7141 | 6.1760 | 0.4927 |
| `minimal` | 3 | `Ridge_Regression` | 4.7184 | 6.1418 | 0.4983 |
| `minimal` | 3 | `Random_Forest` | 4.7344 | 6.1522 | 0.4966 |
| `minimal` | 3 | `LightGBM` | 4.7318 | 6.1405 | 0.4985 |
| `minimal` | 3 | `XGBoost` | 4.7246 | 6.1400 | 0.4986 |
| `minimal` | 3 | `MLP_Regressor` | 4.7183 | 6.1367 | 0.4991 |
| `box_score` | 17 | `Ridge_Regression` | 4.6903 | 6.1064 | 0.5041 |
| `box_score` | 17 | `Random_Forest` | 4.7030 | 6.1050 | 0.5043 |
| `box_score` | 17 | `LightGBM` | 4.7011 | 6.1016 | 0.5049 |
| `box_score` | 17 | `XGBoost` | 4.7006 | 6.1011 | 0.5049 |
| `box_score` | 17 | `MLP_Regressor` | 4.7063 | 6.1092 | 0.5036 |
| `full_context` | 51 | `Ridge_Regression` | 4.5803 | **5.9718** | **0.5257** |
| `full_context` | 51 | `Random_Forest` | 4.6011 | 5.9906 | 0.5227 |
| `full_context` | 51 | `LightGBM` | 4.5967 | 5.9802 | 0.5244 |
| `full_context` | 51 | `XGBoost` | 4.5932 | 5.9772 | 0.5248 |
| `full_context` | 51 | `MLP_Regressor` | **4.5734** | 5.9857 | 0.5235 |

**Ablation Takeaways:**
1. **`minimal` -> `box_score` (3 -> 17 features):** Adding 14 rolling box-score volume and efficiency proxies (`fga`, `fg3a`, `fta`, `ast`, `reb`, `tov`, `plus_minus`, etc.) reduces best-model test RMSE from **6.1367** (`MLP_Regressor`) to **6.1011** (`XGBoost`), a **-0.0356 RMSE** improvement (+0.0058 $R^2$).
2. **`box_score` -> `full_context` (17 -> 51 features):** Adding multi-window/EWMA form, season-to-date priors, efficiency rates, schedule/rest, and opponent defensive context produces a much larger leap—dropping best test RMSE from **6.1011** (`XGBoost`) to **5.9718** (`Ridge_Regression`), an additional **-0.1293 RMSE** reduction (+0.0208 $R^2$).
3. Across all model families, **feature engineering contributes roughly 4–5x more error reduction than switching model architectures** within a fixed feature set (`full_context` vs. `box_score` saves ~0.12–0.13 RMSE, whereas the spread across tuned ML models on `full_context` is 0.0188 RMSE).

### 2.4 Feature Importance Across Model Families
Inspecting `results/feature_importances_*.csv` on `full_context` shows strong cross-model agreement on the primary drivers of next-game scoring:
- **Multi-horizon scoring and shot-volume priors** dominate all models: `pts_roll20`, `pts_season_avg`, `fga_ewm5`, `pts_roll10`, and `minutes_ewm5` consistently rank at the top across `Ridge_Regression` (standardized $|\beta|$: `minutes_ewm5=2.75`, `fga_ewm5=1.55`, `fga_season_avg=1.30`, `pts_roll20=1.28`), `XGBoost` (`pts_roll20=0.284`, `pts_season_avg=0.193`, `pts_roll10=0.175`, `player_pts_share_roll10=0.124`), and `Random_Forest` (`pts_roll20=0.406`, `pts_season_avg=0.191`, `player_pts_share_roll10=0.087`).
- **Contextual features** add meaningful split and linear signal beyond raw player averages: `LightGBM` splits heavily on `opp_pts_allowed_roll10` (rank 4, 219 splits), `rest_days` (rank 5, 217 splits), `opp_pts_allowed_roll5` (rank 7, 179 splits), and `team_pts_scored_roll10` (rank 11, 133 splits), explaining the sharp ablation jump from `box_score` to `full_context`.
