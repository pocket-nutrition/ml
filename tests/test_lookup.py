from app.lookup import resolve_cooking_method

METHODS = ["boiled", "steamed", "grilled", "roasted", "fried"]


def test_resolve_known_cooking_method():
    assert resolve_cooking_method("grilled", METHODS) == ("grilled", True)


def test_resolve_known_cooking_method_case_insensitive():
    assert resolve_cooking_method(" Grilled ", METHODS) == ("grilled", True)


def test_the_generic_cooked_is_a_known_method():
    assert resolve_cooking_method("cooked", METHODS) == ("cooked", True)


def test_resolve_unknown_cooking_method_falls_back_on_cooked():
    assert resolve_cooking_method("microwaved", METHODS) == ("cooked", False)
