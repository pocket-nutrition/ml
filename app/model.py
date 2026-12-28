import logging
import math
import os
from pathlib import Path

import joblib

from app.cooking import cook

log = logging.getLogger(__name__)

MODEL_PATH = Path(os.getenv("MODEL_PATH", "/models/model.joblib"))

_REQUIRED_KEYS = ("target_columns", "feature_spec", "family_estimates", "yield_model", "fat_model")
_SELF_CHECK_TOLERANCE = 1e-6

_model = None


def _replay_self_check(artifact: dict) -> None:
    """Cook the cases the training pipeline cooked, and compare.

    `app/cooking.py` is a copy of ingest's `pipeline/cooking.py`. If one of the two changed
    alone, this service would give other numbers than the ones the pipeline measured: better
    not to start.
    """
    for case in artifact.get("self_check") or []:
        cooked = cook(artifact, case["ingredient_id"], case["method"], case["food_group"], case["raw"])
        answer = {**cooked.per_raw, "yield_factor": cooked.yield_factor}
        expected = {**case["per_raw"], "yield_factor": case["yield_factor"]}
        differing = sorted(
            key for key in answer.keys() | expected.keys()
            if not math.isclose(
                answer.get(key, math.nan), expected.get(key, math.nan),
                rel_tol=_SELF_CHECK_TOLERANCE, abs_tol=_SELF_CHECK_TOLERANCE,
            )
        )
        if differing:
            raise ValueError(
                f"Model artifact {MODEL_PATH} was built with another cooking.py: "
                f"{case['ingredient_id']} {case['method']} differs on {differing}"
            )


def load_model() -> None:
    global _model
    if MODEL_PATH.exists():
        artifact = joblib.load(MODEL_PATH)
        missing = [k for k in _REQUIRED_KEYS if k not in artifact]
        if missing:
            # Fail at startup: a partial artifact would silently predict the wrong nutrient set.
            raise ValueError(f"Model artifact {MODEL_PATH} lacks required keys: {missing}")
        _replay_self_check(artifact)
        _model = artifact
        log.info("Model v%s loaded from %s", artifact.get("model_version"), MODEL_PATH)
    else:
        log.warning("No model artifact found at %s — predictions will return confidence=0", MODEL_PATH)


def get_model():
    return _model
