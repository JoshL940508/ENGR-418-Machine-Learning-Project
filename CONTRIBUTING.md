# Contributing & Team Architecture Guide

This document defines the shared conventions, file ownership, and PR workflow for our 3-person ENGR 418 project (**NBA Player Next-Game Points Prediction**), so both teammates and AI coding assistants can work in parallel without conflicts or data leakage.

## 1. Non-Negotiable ML Rules

1. **Single Target:** Predict current row `pts` (next game's points).
2. **Zero Future Leakage:**
   - Every player-level rolling/expanding feature MUST use `.shift(1)` prior to `.rolling(...)` after sorting by `["player_id", "game_date", "game_id"]`.
   - Any team/opponent defense feature MUST be aggregated strictly from games with `game_date < current_game_date`.
   - Never use same-game stats (`minutes`, `fgm`, `fga`, `plus_minus`, etc.) as features.
3. **Strict Chronological Split (`src/config.py`):**
   - **Train:** `2021-22`, `2022-23`, `2023-24`
   - **Validation:** `2024-25` (used for tuning & feature ablation decisions)
   - **Test:** `2025-26` (untouched until final evaluation)
4. **Relative Paths Only:** Read data from `src.config.DATA_DIR` (`data/`) and write outputs to `src.config.RESULTS_DIR` (`results/`). Never hardcode Colab `/content/...` paths.

## 2. Role & File Ownership (PR Sequence)

| PR Order | Branch | Owner | Primary Files | Scope |
| :--- | :--- | :--- | :--- | :--- |
| **PR #1** | `feat/baseline-framework` | Member 1 | `src/config.py`, `data_loader.py`, `features.py`, `train.py`, `evaluate.py`, `run_pipeline.py` | Shared baseline & contracts (merge first) |
| **PR #2** | `feat/feature-engineering` | Member 1 | `src/features.py` | Populate `"full_context"` (multi-window/EWMA, `TS%`/`eFG%`, `home`, rest days/B2B, opponent defense) |
| **PR #3** | `feat/models-and-tuning` | Member 2 | `src/train.py`, `requirements.txt` | Add LightGBM/XGBoost/MLP in `get_models()`, val tuning, 3-way feature ablation runner |
| **PR #4** | `feat/eval-and-docs` | Member 3 | `src/evaluate.py`, `README.md` | Implement `run_error_analysis()`, `run_shap_analysis()`, final report figures & `README.md` |

## 3. Data & Output Contracts

- `build_features(df, feature_set=..., window=10)` returns `(df_feat, feature_cols)` containing `TARGET_COL = "pts"`, `"season"`, `"player_id"`, `"player_name"`, `"game_date"`, and all `feature_cols` with no `NaN`s.
- `results/metrics.csv` columns: `feature_set, model, split, mae, rmse, r2`.
- `results/test_predictions.csv` columns: `game_date, season, player_id, player_name, pts, pts_roll10, minutes_roll10, pred_<ModelName>...`.

## 4. Standard Git Workflow

```bash
git checkout main && git pull
git checkout -b feat/your-task
# edit your assigned module and run: python run_pipeline.py
git add .
git commit -m "Describe your change"
git push -u origin feat/your-task
# Open a Pull Request on GitHub into main
```
