from __future__ import annotations

import logging

from fastapi import APIRouter

from app.cooking import YIELD_BORROWED, YIELD_ESTIMATED, YIELD_STUDIED, YIELD_UNKNOWN, cook
from app.lookup import resolve_cooking_method
from app.model import get_model
from app.schemas import IngredientInput, IngredientResult, MealInput, NutritionalResult, PredictionResponse

router = APIRouter()
log = logging.getLogger(__name__)

# Confidence of the conversion of a cooked weight, by where the yield comes from: the food's own
# yield; a yield borrowed from a neighbouring method or estimated from its food group; none at
# all, the cooked weight then counting as raw (meat loses ~25 %, rice gains ~150 %).
_YIELD_CONFIDENCE: dict[str, float] = {
    YIELD_STUDIED: 1.0,
    YIELD_BORROWED: 0.9,
    YIELD_ESTIMATED: 0.9,
    YIELD_UNKNOWN: 0.8,
}
_UNKNOWN_INGREDIENT_CONFIDENCE = 0.7
_UNKNOWN_METHOD_CONFIDENCE = 0.8
# Confidence of an answer for a food group and method nobody studied: the same as for an
# ingredient the service does not know.
_NO_EXAMPLE_CONFIDENCE = 0.7


def support_confidence(artifact: dict, food_group: str, method: str) -> float:
    """How far an answer can be trusted for this food group cooked this way.

    The training pipeline counts the foods it has studies of per (food group, method) and gives
    the usual count, the median over the cells that have any. At or above it the confidence is
    full; below, it falls in proportion, down to _NO_EXAMPLE_CONFIDENCE when nobody studied the
    case. A model without the counts is not judged.
    """
    support = artifact.get("example_support")
    reference = artifact.get("example_support_reference")
    if not support or not reference:
        return 1.0
    share = min(1.0, support.get(food_group, {}).get(method, 0) / reference)
    return round(_NO_EXAMPLE_CONFIDENCE + (1.0 - _NO_EXAMPLE_CONFIDENCE) * share, 4)


def _known_nutrients(ing: IngredientInput) -> dict | None:
    """Raw nutrients supplied by the caller, or None when there is nothing to transform.

    A profile whose nutrient fields are all null carries no information: there is nothing to
    cook, and nothing is invented.
    """
    if ing.raw_profile is None:
        return None
    nutrients = ing.raw_profile.as_nutrient_dict()
    if all(v is None for v in nutrients.values()):
        return None
    return nutrients


def _trained_profile(raw_index: dict, ingredient_id: str) -> dict | None:
    """The raw profile kept from training, for a food the caller sent no profile for.

    A profile without energy is not an answer: its food has a few measured nutrients and nothing
    to count calories with, and it was served as 0 kcal.
    """
    profile = raw_index.get(ingredient_id)
    if not profile or profile.get("energy_kcal") is None:
        return None
    return profile


def _predict_raw(meal: MealInput, artifact: dict | None) -> PredictionResponse:
    """Return raw nutritional profiles from raw_index directly — no model inference."""
    if artifact is None:
        return PredictionResponse(
            cooking_type=meal.cooking_type,
            cooking_duration_min=meal.cooking_duration_min,
            ingredients=[
                IngredientResult(ingredient_id=ing.ingredient_id, weight_g=ing.weight_g, unknown=True)
                for ing in meal.ingredients
            ],
            result=None,
        )

    raw_index: dict = artifact.get("raw_index") or {}
    target_cols: list[str] = artifact["target_columns"]

    ingredient_results: list[IngredientResult] = []
    total_nutrients: dict[str, float] = {}
    ingredient_confs: list[float] = []

    for ing in meal.ingredients:
        profile = _known_nutrients(ing) or _trained_profile(raw_index, ing.ingredient_id)
        unknown = profile is None
        if unknown:
            log.debug("ingredient_id '%s': no usable raw_profile (unknown=True)", ing.ingredient_id)
        ingredient_results.append(IngredientResult(
            ingredient_id=ing.ingredient_id,
            weight_g=ing.weight_g,
            unknown=unknown,
        ))
        if not unknown:
            scale = ing.weight_g / 100.0
            for col in target_cols:
                val = profile.get(col)
                if val is not None:
                    total_nutrients[col] = total_nutrients.get(col, 0.0) + max(0.0, float(val)) * scale
        ingredient_confs.append(_UNKNOWN_INGREDIENT_CONFIDENCE if unknown else 1.0)

    if all(r.unknown for r in ingredient_results):
        return PredictionResponse(
            cooking_type=meal.cooking_type,
            cooking_duration_min=meal.cooking_duration_min,
            ingredients=ingredient_results,
            result=None,
        )

    confidence = round(sum(ingredient_confs) / len(ingredient_confs), 4) if ingredient_confs else 0.0
    nutrient_fields = {col: total_nutrients.get(col) for col in target_cols}
    return PredictionResponse(
        cooking_type=meal.cooking_type,
        cooking_duration_min=meal.cooking_duration_min,
        ingredients=ingredient_results,
        result=NutritionalResult(**nutrient_fields, confidence=confidence),
    )


@router.post("/predict", response_model=PredictionResponse)
def predict(meal: MealInput) -> PredictionResponse:
    artifact = get_model()
    log.info(
        "predict: cooking_type=%s ids=%s",
        meal.cooking_type,
        [(i.ingredient_id, i.measured_state, i.raw_profile is not None) for i in meal.ingredients],
    )
    # Fast path: "raw" cooking — skip model, return raw profiles directly.
    if meal.cooking_type.strip().lower() == "raw":
        return _predict_raw(meal, artifact)

    known_methods = list(artifact["feature_spec"]["methods"]) if artifact else []
    canonical_method, method_known = resolve_cooking_method(meal.cooking_type, known_methods)
    method_conf = 1.0 if method_known else _UNKNOWN_METHOD_CONFIDENCE

    all_absorption: dict = (artifact.get("absorption_factors") or {}) if artifact else {}

    ingredient_results: list[IngredientResult] = []
    total_nutrients: dict[str, float] = {}
    total_absorbed: dict[str, float] = {}
    ingredient_confs: list[float] = []

    for ing in meal.ingredients:
        raw = _known_nutrients(ing)
        unknown = raw is None
        ingredient_results.append(IngredientResult(
            ingredient_id=ing.ingredient_id,
            weight_g=ing.weight_g,
            unknown=unknown,
        ))

        if artifact is None:
            continue
        if unknown:
            # Nothing to transform: contribute no nutrients, only lower the meal confidence.
            log.debug("ingredient_id '%s': no usable raw_profile (unknown=True)", ing.ingredient_id)
            ingredient_confs.append(_UNKNOWN_INGREDIENT_CONFIDENCE)
            continue

        food_group = ing.raw_profile.food_group
        cooked = cook(artifact, ing.ingredient_id, canonical_method, food_group, raw)

        # A food studied cooked this way is answered from its own studies; another one from
        # what is known of its food group, trusted as far as the group was studied.
        ing_conf = 1.0 if cooked.studied else support_confidence(artifact, food_group, cooked.method)
        if ing.measured_state == "cooked":
            # The caller weighed the cooked food: bring it back to the raw weight it came from.
            ing_conf = min(ing_conf, _YIELD_CONFIDENCE[cooked.yield_basis])
            raw_weight_g = ing.weight_g / cooked.yield_factor
        else:
            raw_weight_g = ing.weight_g

        scale = raw_weight_g / 100.0
        absorption = all_absorption.get(ing.ingredient_id) or {}
        for col, val in cooked.per_raw.items():
            total_nutrients[col] = total_nutrients.get(col, 0.0) + val * scale
            total_absorbed[col] = total_absorbed.get(col, 0.0) + val * scale * absorption.get(col, 1.0)

        ingredient_confs.append(ing_conf)

    if artifact is None or all(r.unknown for r in ingredient_results):
        return PredictionResponse(
            cooking_type=meal.cooking_type,
            cooking_duration_min=meal.cooking_duration_min,
            ingredients=ingredient_results,
            result=None,
        )

    avg_conf = sum(ingredient_confs) / len(ingredient_confs)
    confidence = round(max(0.0, min(1.0, avg_conf * method_conf)), 4)

    target_cols = artifact["target_columns"]
    has_absorption = any(all_absorption.get(ing.ingredient_id) for ing in meal.ingredients)
    absorbed_result = (
        NutritionalResult(**{col: total_absorbed.get(col) for col in target_cols}, confidence=confidence)
        if has_absorption else None
    )

    return PredictionResponse(
        cooking_type=meal.cooking_type,
        cooking_duration_min=meal.cooking_duration_min,
        ingredients=ingredient_results,
        result=NutritionalResult(**{col: total_nutrients.get(col) for col in target_cols}, confidence=confidence),
        absorbed_result=absorbed_result,
    )
