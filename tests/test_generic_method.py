"""A request for "cooked" without more detail is answered as the food's usual method."""
from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests.artifacts import make_artifact

client = TestClient(app)

OSTRICH = {"energy_kcal": 110.0, "water_g": 74.0, "protein_g": 23.0, "fat_g": 2.0, "food_group": "meat"}


def _predict(cooking_type: str, artifact: dict) -> dict:
    meal = {"cooking_type": cooking_type, "ingredients": [
        {"ingredient_id": "autruche", "weight_g": 75, "measured_state": "cooked", "raw_profile": OSTRICH},
    ]}
    with patch("app.router.get_model", return_value=artifact):
        return client.post("/predict", json=meal).json()["result"]


def test_cooked_takes_the_estimate_and_the_confidence_of_the_usual_method():
    artifact = make_artifact(usual_methods={"autruche": "grilled"})

    generic, grilled = _predict("cooked", artifact), _predict("grilled", artifact)

    # Grilled meat is well studied in this artifact, "cooked" meat is not: the usual method counts.
    assert generic == grilled
    assert generic["protein_g"] == pytest.approx(23.0)
    assert generic["confidence"] == pytest.approx(0.9)


def test_cooked_without_a_usual_method_is_not_a_studied_case():
    result = _predict("cooked", make_artifact())

    assert result["confidence"] == pytest.approx(0.7)
