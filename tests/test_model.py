"""Artifact loading: a malformed artifact must fail at startup, not degrade silently."""
from __future__ import annotations

import joblib
import pytest

from app import model as model_module
from app.cooking import cook
from tests.artifacts import make_artifact

_REQUIRED = ["target_columns", "feature_spec", "family_estimates", "yield_model", "fat_model"]
_RAW = {"energy_kcal": 110.0, "water_g": 74.0, "protein_g": 23.0, "fat_g": 2.0}


def _load(tmp_path, monkeypatch, artifact):
    path = tmp_path / "model.joblib"
    joblib.dump(artifact, path)
    monkeypatch.setattr(model_module, "MODEL_PATH", path)
    monkeypatch.setattr(model_module, "_model", None)
    model_module.load_model()
    return model_module.get_model()


def _self_check(artifact: dict) -> list[dict]:
    cooked = cook(artifact, "poulet_filet", "grilled", "meat", _RAW)
    return [{"ingredient_id": "poulet_filet", "method": "grilled", "food_group": "meat", "raw": _RAW,
             "per_raw": cooked.per_raw, "yield_factor": cooked.yield_factor}]


def test_valid_artifact_is_loaded(tmp_path, monkeypatch):
    assert _load(tmp_path, monkeypatch, make_artifact())["model_version"] == "3.0"


@pytest.mark.parametrize("missing", _REQUIRED)
def test_artifact_missing_a_required_key_fails_at_load(tmp_path, monkeypatch, missing):
    artifact = {k: v for k, v in make_artifact().items() if k != missing}
    with pytest.raises(ValueError, match=missing):
        _load(tmp_path, monkeypatch, artifact)


def test_an_artifact_of_the_previous_model_fails_at_load(tmp_path, monkeypatch):
    # The service then does not start, and Kubernetes keeps the running pod: no wrong answers.
    old = {"model": None, "scaler": None, "feature_columns": [], "target_columns": []}
    with pytest.raises(ValueError, match="feature_spec"):
        _load(tmp_path, monkeypatch, old)


def test_absent_artifact_leaves_no_model(tmp_path, monkeypatch):
    monkeypatch.setattr(model_module, "MODEL_PATH", tmp_path / "absent.joblib")
    monkeypatch.setattr(model_module, "_model", None)
    model_module.load_model()
    assert model_module.get_model() is None


def test_an_artifact_whose_self_check_replays_is_loaded(tmp_path, monkeypatch):
    artifact = make_artifact()
    artifact["self_check"] = _self_check(artifact)

    assert _load(tmp_path, monkeypatch, artifact) is not None


def test_an_artifact_built_with_another_cooking_code_fails_at_load(tmp_path, monkeypatch):
    artifact = make_artifact()
    case = _self_check(artifact)[0]
    artifact["self_check"] = [{**case, "per_raw": {**case["per_raw"], "fat_g": case["per_raw"]["fat_g"] + 0.5}}]

    with pytest.raises(ValueError, match="poulet_filet grilled differs on .*fat_g"):
        _load(tmp_path, monkeypatch, artifact)


def test_a_self_check_nutrient_the_service_does_not_answer_fails_at_load(tmp_path, monkeypatch):
    artifact = make_artifact()
    case = _self_check(artifact)[0]
    artifact["self_check"] = [{**case, "per_raw": {**case["per_raw"], "zinc_mg": 1.0}}]

    with pytest.raises(ValueError, match="zinc_mg"):
        _load(tmp_path, monkeypatch, artifact)
