"""A small artifact in the shape ingest exports (model version 3), for the tests."""
from __future__ import annotations

import math

TARGET_COLS = [
    "energy_kcal", "water_g", "protein_g", "fat_g", "carbohydrates_g",
    "fiber_g", "sugars_g", "calcium_mg", "iron_mg", "magnesium_mg",
    "sodium_mg", "vitamin_c_mg",
    "saturated_fat_g", "monounsaturated_fat_g", "polyunsaturated_fat_g",
    "cholesterol_mg", "potassium_mg", "phosphorus_mg", "zinc_mg",
    "vitamin_a_ug", "vitamin_d_ug", "vitamin_b6_mg", "vitamin_b12_ug",
    "niacin_mg", "alcohol_g",
]


class Constant:
    """Stands for a fitted regressor: the same correction for every food."""

    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def predict(self, features):
        return [self.value] * len(features)


def make_artifact(**overrides) -> dict:
    artifact = {
        "model_version": "3.0",
        "target_columns": TARGET_COLS,
        "feature_spec": {
            "methods": ["boiled", "steamed", "grilled", "roasted", "fried"],
            "composition": ["water_g", "fat_g", "protein_g", "carbohydrates_g", "fiber_g", "energy_kcal"],
            "food_groups": ["cereal", "meat", "vegetable"],
        },
        # Grilled meat usually keeps three quarters of its weight and 80 % of its fat.
        "family_estimates": {
            "meat": {"grilled": {"log_yield": math.log(0.75), "fat_kept": 0.8, "foods": 60}},
        },
        "yield_model": Constant(),
        "fat_model": Constant(),
        "study_noise": 0.15,
        "cooking_vectors": {"poulet_filet": {"grilled": {"studies": 2, "fat_kept": 0.9}}},
        "family_retention": {},
        "yield_factors": {"poulet_filet": {"grilled": 0.7}, "riz": {"boiled": 2.5}},
        "raw_index": {},
        "absorption_factors": {},
        "example_support": {"meat": {"grilled": 60}, "cereal": {"boiled": 30}},
        "example_support_reference": 8.0,
    }
    return {**artifact, **overrides}
