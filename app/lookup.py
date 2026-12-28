"""Cooking-method resolution."""
from __future__ import annotations

from app.cooking import GENERIC_METHOD


def resolve_cooking_method(method: str, known_methods: list[str]) -> tuple[str, bool]:
    """Resolve an incoming cooking method to one the model knows.

    Returns (canonical_method, is_known). Falls back to the generic "cooked" when unknown.
    """
    normalised = method.strip().lower()
    if normalised in known_methods or normalised == GENERIC_METHOD:
        return normalised, True
    return GENERIC_METHOD, False
