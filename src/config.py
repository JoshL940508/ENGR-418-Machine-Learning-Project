"""Shared paths, chronological splits, and experiment constants."""

from __future__ import annotations

from pathlib import Path

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"

TARGET_COL = "pts"
RANDOM_SEED = 42

# Strict chronological season split (zero future leakage)
TRAIN_SEASONS: tuple[str, ...] = ("2021-22", "2022-23", "2023-24")
VAL_SEASONS: tuple[str, ...] = ("2024-25",)
TEST_SEASONS: tuple[str, ...] = ("2025-26",)

# Ablation feature-set names supported by src/features.py
FEATURE_SETS: tuple[str, ...] = ("minimal", "box_score", "full_context")
