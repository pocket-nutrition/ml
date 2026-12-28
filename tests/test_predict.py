from __future__ import annotations

from typing import Optional
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.router import support_confidence
from app.schemas import NutritionalResult, RawProfile
from tests.artifacts import make_artifact

client = TestClient(app)

CHICKEN_PROFILE = {
    "energy_kcal": 110.0, "water_g": 74.0, "protein_g": 23.0, "fat_g": 2.0,
    "carbohydrates_g": 0.0, "fiber_g": 0.0, "sodium_mg": 63.0,
    "food_group": "meat",
}
RICE_PROFILE = {
    "energy_kcal": 356.0, "water_g": 12.0, "protein_g": 7.0, "fat_g": 0.6,
    "carbohydrates_g": 78.0, "fiber_g": 1.4, "sodium_mg": 2.0,
    "food_group": "cereal",
}
SUGAR_PROFILE = {"energy_kcal": 400.0, "water_g": 0.0, "carbohydrates_g": 100.0, "food_group": "sweetener"}


def _with_profile(ingredient_id: str, weight_g: float, profile: dict, measured_state: str = "raw") -> dict:
    """Build an ingredient dict with raw_profile as required by the API contract."""
    return {
        "ingredient_id": ingredient_id,
        "weight_g": weight_g,
        "measured_state": measured_state,
        "raw_profile": profile,
    }


def _meal(
    cooking_type: str = "grilled",
    ingredients: Optional[list] = None,
    cooking_duration_min: Optional[float] = None,
) -> dict:
    if ingredients is None:
        ingredients = [_with_profile("poulet_filet", 150, CHICKEN_PROFILE)]
    payload = {"cooking_type": cooking_type, "ingredients": ingredients}
    if cooking_duration_min is not None:
        payload["cooking_duration_min"] = cooking_duration_min
    return payload


def _predict(payload: dict, artifact: Optional[dict] = None) -> dict:
    with patch("app.router.get_model", return_value=make_artifact() if artifact is None else artifact):
        response = client.post("/predict", json=payload)
    assert response.status_code == 200
    return response.json()


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def test_health_with_a_model_is_ok():
    with patch("app.main.get_model", return_value=make_artifact()):
        assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_health_without_a_model_says_so_but_stays_up():
    with patch("app.main.get_model", return_value=None):
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "no_model", "model_loaded": False}


# ---------------------------------------------------------------------------
# A food studied cooked this way
# ---------------------------------------------------------------------------

def test_a_studied_food_weighed_raw_keeps_its_nutrients_minus_the_fat_that_melts():
    body = _predict(_meal())

    result = body["result"]
    assert body["ingredients"] == [{"ingredient_id": "poulet_filet", "weight_g": 150, "unknown": False}]
    assert result["protein_g"] == pytest.approx(23.0 * 1.5)
    # 90 % of the fat is kept; energy loses the 0.2 g that melted, at 9 kcal.
    assert result["fat_g"] == pytest.approx(1.8 * 1.5)
    assert result["energy_kcal"] == pytest.approx((110.0 - 1.8) * 1.5)
    assert result["confidence"] == 1.0


def test_a_cooked_weight_is_brought_back_to_the_raw_weight_with_the_yield_of_the_food():
    cooked = _predict(_meal(ingredients=[_with_profile("poulet_filet", 105, CHICKEN_PROFILE, "cooked")]))
    raw = _predict(_meal(ingredients=[_with_profile("poulet_filet", 150, CHICKEN_PROFILE)]))

    # 105 g grilled at a yield of 0.7 came from 150 g raw.
    assert cooked["result"]["protein_g"] == pytest.approx(raw["result"]["protein_g"])
    assert cooked["result"]["confidence"] == 1.0


def test_water_follows_the_weight_the_food_lost():
    result = _predict(_meal(ingredients=[_with_profile("poulet_filet", 100, CHICKEN_PROFILE)]))["result"]

    # 70 g cooked, minus 26 g of dry matter and fat, plus the 0.2 g of fat gone.
    assert result["water_g"] == pytest.approx(70.0 - 26.0 + 0.2)


def test_weight_scales_the_answer():
    small = _predict(_meal(ingredients=[_with_profile("poulet_filet", 100, CHICKEN_PROFILE)]))["result"]
    large = _predict(_meal(ingredients=[_with_profile("poulet_filet", 300, CHICKEN_PROFILE)]))["result"]

    assert large["energy_kcal"] == pytest.approx(3 * small["energy_kcal"])


def test_a_nutrient_the_profile_lacks_is_not_invented():
    result = _predict(_meal())["result"]

    assert result["sodium_mg"] == pytest.approx(63.0 * 1.5)
    assert result["vitamin_c_mg"] is None
    assert result["cholesterol_mg"] is None


def test_a_profile_holds_the_nutrients_of_the_answer_and_the_food_group_only():
    assert set(RawProfile.model_fields) - {"food_group"} == set(NutritionalResult.model_fields) - {"confidence"}


def test_nutrient_retention_of_the_food_is_applied():
    artifact = make_artifact(cooking_vectors={"poulet_filet": {"grilled": {"retention": {"sodium_mg": 0.5}}}})

    result = _predict(_meal(ingredients=[_with_profile("poulet_filet", 100, CHICKEN_PROFILE)]), artifact)["result"]

    assert result["sodium_mg"] == pytest.approx(31.5)


# ---------------------------------------------------------------------------
# A food nobody studied cooked this way
# ---------------------------------------------------------------------------

def test_an_unstudied_food_takes_the_estimate_of_its_food_group():
    body = _predict(_meal(ingredients=[_with_profile("autruche", 75, CHICKEN_PROFILE, "cooked")]))

    result = body["result"]
    # 75 g grilled at the usual 0.75 of meats came from 100 g raw, which kept 80 % of its fat.
    assert result["protein_g"] == pytest.approx(23.0)
    assert result["fat_g"] == pytest.approx(1.6)
    # Well-studied group, but the yield is not the food's own.
    assert result["confidence"] == pytest.approx(0.9)


def test_a_yield_borrowed_from_a_neighbouring_method_lowers_the_confidence():
    artifact = make_artifact(yield_factors={"poulet_filet": {"roasted": 0.6}}, cooking_vectors={})

    result = _predict(_meal(ingredients=[_with_profile("poulet_filet", 60, CHICKEN_PROFILE, "cooked")]), artifact)["result"]

    assert result["protein_g"] == pytest.approx(23.0)
    assert result["confidence"] == pytest.approx(0.9)


def test_a_food_group_nobody_studied_cooked_is_served_unchanged_with_a_low_confidence():
    body = _predict(_meal(ingredients=[_with_profile("sucre", 50, SUGAR_PROFILE, "cooked")]))

    assert body["result"]["energy_kcal"] == pytest.approx(200.0)
    assert body["result"]["confidence"] == pytest.approx(0.7)


def test_a_thinly_studied_group_answers_with_a_confidence_in_proportion():
    artifact = make_artifact(example_support={"meat": {"grilled": 2}})

    result = _predict(_meal(ingredients=[_with_profile("autruche", 100, CHICKEN_PROFILE)]), artifact)["result"]

    assert result["confidence"] == pytest.approx(0.775)


def test_an_unknown_cooking_method_is_answered_as_cooked_with_a_lower_confidence():
    artifact = make_artifact(yield_factors={"poulet_filet": {"cooked": 0.8}}, cooking_vectors={})

    body = _predict(_meal(cooking_type="microwaved"), artifact)

    assert body["cooking_type"] == "microwaved"
    assert body["result"]["protein_g"] == pytest.approx(23.0 * 1.5)
    assert body["result"]["confidence"] == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# Unknown ingredients, missing model, meals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cooking_type", ["grilled", "raw"])
def test_an_ingredient_without_profile_is_unknown_and_gives_no_result(cooking_type):
    body = _predict(_meal(cooking_type=cooking_type, ingredients=[{"ingredient_id": "mystere", "weight_g": 100}]))

    assert body["result"] is None
    assert body["ingredients"][0]["unknown"] is True


@pytest.mark.parametrize("cooking_type", ["grilled", "raw"])
def test_a_profile_without_any_nutrient_is_unknown(cooking_type):
    empty = {"ingredient_id": "mystere", "weight_g": 100, "raw_profile": {"food_group": "meat"}}

    body = _predict(_meal(cooking_type=cooking_type, ingredients=[empty]))

    assert body["result"] is None
    assert body["ingredients"][0]["unknown"] is True


def test_an_unknown_ingredient_adds_nothing_and_lowers_the_meal_confidence():
    alone = _predict(_meal())["result"]
    mixed = _predict(_meal(ingredients=[
        _with_profile("poulet_filet", 150, CHICKEN_PROFILE),
        {"ingredient_id": "mystere", "weight_g": 100},
    ]))

    assert mixed["result"]["energy_kcal"] == pytest.approx(alone["energy_kcal"])
    assert mixed["result"]["confidence"] == pytest.approx((1.0 + 0.7) / 2)
    assert [i["unknown"] for i in mixed["ingredients"]] == [False, True]


def test_without_a_model_there_is_no_result():
    with patch("app.router.get_model", return_value=None):
        body = client.post("/predict", json=_meal()).json()

    assert body["result"] is None


def test_cooking_duration_is_echoed():
    assert _predict(_meal(cooking_duration_min=20))["cooking_duration_min"] == 20


def test_the_ingredients_of_a_meal_are_summed():
    chicken = _predict(_meal())["result"]
    rice = _predict(_meal(cooking_type="grilled", ingredients=[_with_profile("riz", 80, RICE_PROFILE)]))["result"]
    both = _predict(_meal(ingredients=[
        _with_profile("poulet_filet", 150, CHICKEN_PROFILE),
        _with_profile("riz", 80, RICE_PROFILE),
    ]))["result"]

    assert both["energy_kcal"] == pytest.approx(chicken["energy_kcal"] + rice["energy_kcal"])
    assert both["carbohydrates_g"] == pytest.approx(78.0 * 0.8)


def test_absorbed_result_applies_the_absorption_factors_of_the_food():
    artifact = make_artifact(absorption_factors={"poulet_filet": {"protein_g": 0.9}})

    body = _predict(_meal(), artifact)

    assert body["absorbed_result"]["protein_g"] == pytest.approx(body["result"]["protein_g"] * 0.9)
    assert body["absorbed_result"]["energy_kcal"] == pytest.approx(body["result"]["energy_kcal"])
    assert _predict(_meal())["absorbed_result"] is None


# ---------------------------------------------------------------------------
# Confidence follows the number of foods studied
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("support", "reference", "group", "method", "expected"),
    [
        ({"meat": {"grilled": 58}}, 8.0, "meat", "grilled", 1.0),           # well above the usual
        ({"meat": {"grilled": 8}}, 8.0, "meat", "grilled", 1.0),            # exactly the usual
        ({"baked_good": {"roasted": 2}}, 8.0, "baked_good", "roasted", 0.775),  # a quarter of it
        ({"meat": {"grilled": 58}}, 8.0, "dairy", "grilled", 0.7),          # group never seen
        ({"meat": {"grilled": 58}}, 8.0, "meat", "steamed", 0.7),           # method never seen for it
    ],
)
def test_support_confidence(support, reference, group, method, expected):
    artifact = {"example_support": support, "example_support_reference": reference}

    assert support_confidence(artifact, group, method) == pytest.approx(expected)


@pytest.mark.parametrize("artifact", [{}, {"example_support": {}, "example_support_reference": 0.0}])
def test_support_confidence_of_a_model_without_the_counts_is_full(artifact):
    assert support_confidence(artifact, "meat", "grilled") == 1.0


def test_a_raw_food_keeps_its_confidence_whatever_the_examples():
    result = _predict(_meal(cooking_type="raw"), make_artifact(example_support={}))["result"]

    assert result["confidence"] == 1.0
    assert result["fat_g"] == pytest.approx(2.0 * 1.5)  # raw: nothing melts


# --- a profile without energy is not an answer -----------------------------------

def _raw_meal(ingredient_id: str) -> dict:
    return _meal(cooking_type="raw", ingredients=[{"ingredient_id": ingredient_id, "weight_g": 100}])


def test_a_food_the_model_only_knows_without_energy_is_unknown():
    # Green papaya: one source row with protein and water, no energy. The caller sends no
    # profile for it, and the profile kept from training must not be served as 0 kcal.
    artifact = make_artifact(raw_index={"green_papaya": {"protein_g": 0.67, "water_g": 90.4}})

    body = _predict(_raw_meal("green_papaya"), artifact)

    assert body["result"] is None
    assert body["ingredients"][0]["unknown"] is True


def test_a_food_the_model_knows_with_energy_is_still_answered_without_a_profile():
    artifact = make_artifact(raw_index={"papaya": {"energy_kcal": 46.0, "protein_g": 0.7}})

    assert _predict(_raw_meal("papaya"), artifact)["result"]["energy_kcal"] == pytest.approx(46.0)


# ---------------------------------------------------------------------------
# Alcohol
# ---------------------------------------------------------------------------

WINE_PROFILE = {"energy_kcal": 80.0, "water_g": 87.0, "alcohol_g": 9.9, "food_group": "alcohol"}


@pytest.mark.parametrize("cooking_type", ["raw", "boiled"])
def test_alcohol_is_scaled_to_the_portion_and_left_as_it_is_by_cooking(cooking_type):
    body = _predict(_meal(cooking_type, [_with_profile("red_wine", 150, WINE_PROFILE)]))

    assert body["result"]["alcohol_g"] == pytest.approx(9.9 * 1.5)


@pytest.mark.parametrize("cooking_type", ["raw", "grilled"])
def test_alcohol_nobody_measured_is_unknown_and_a_measured_zero_is_zero(cooking_type):
    unknown = _predict(_meal(cooking_type))
    zero = _predict(_meal(cooking_type, [_with_profile("poulet_filet", 150, {**CHICKEN_PROFILE, "alcohol_g": 0.0})]))

    assert unknown["result"]["alcohol_g"] is None
    assert zero["result"]["alcohol_g"] == 0.0


def test_an_alcohol_retention_of_the_artifact_applies():
    artifact = make_artifact(cooking_vectors={"red_wine": {"boiled": {"retention": {"alcohol_g": 0.4}}}})

    body = _predict(_meal("boiled", [_with_profile("red_wine", 100, WINE_PROFILE)]), artifact)

    assert body["result"]["alcohol_g"] == pytest.approx(3.96)
