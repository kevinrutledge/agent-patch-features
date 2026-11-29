from shape import file_shape, shape_features

BEFORE = """\
def f(x):
    total = compute(x)
    return total


def g(items):
    for item in items:
        use(item)
"""


def test_an_unchanged_file_has_zero_features():
    assert all(value == 0 for value in file_shape(BEFORE, BEFORE).values())


def test_wrapping_an_existing_statement_in_if_try_and_a_loop():
    after = """\
def f(x):
    if x is not None:
        total = compute(x)
    return total


def g(items):
    try:
        for item in items:
            use(item)
    except Exception:
        pass
"""
    features = file_shape(BEFORE, after)
    assert features["wraps_if"] == 1
    assert features["wraps_try"] == 1
    assert features["wraps_loop"] == 0
    assert features["none_checks_added"] == 1
    assert features["broad_excepts_added"] == 1
    assert features["excepts_added"] == 1


def test_a_new_if_with_a_new_body_is_not_a_wrap():
    after = BEFORE.replace("    return total\n", "    if x == 'legacy':\n        total = 0\n    return total\n")
    features = file_shape(BEFORE, after)
    assert features["wraps_if"] == 0
    assert features["ifs_added"] == 1
    assert features["literal_branches_added"] == 1
    assert features["constants_introduced"] == 2


def test_guard_clauses_that_return_or_raise():
    after = BEFORE.replace(
        "def f(x):\n",
        "def f(x):\n    if not isinstance(x, int):\n        raise TypeError(x)\n    if hasattr(x, 'cache'):\n        return x.cache\n",
    )
    features = file_shape(BEFORE, after)
    assert features["guard_raises_added"] == 1
    assert features["guard_returns_added"] == 1
    assert features["isinstance_added"] == 1
    assert features["attribute_guards_added"] == 1


def test_getattr_counts_as_a_guard_only_with_a_default():
    after = BEFORE.replace("compute(x)", "getattr(x, 'a', None) or getattr(x, 'b')")
    assert file_shape(BEFORE, after)["attribute_guards_added"] == 1


def test_decomposition_counts_functions_length_and_depth():
    after = (
        BEFORE.replace(
            "        use(item)\n",
            "        if item:\n            for part in item:\n                use(part)\n",
        )
        + "\n\ndef h():\n    return 1\n"
    )
    features = file_shape(BEFORE, after)
    assert features["functions_added"] == 1
    assert features["touched_function_lines_added"] == 2 + 2
    assert features["touched_function_lines_removed"] == 0
    assert (features["max_depth_before"], features["max_depth_after"]) == (1, 3)


def test_a_docstring_is_not_a_constant():
    after = BEFORE.replace("def f(x):\n", 'def f(x):\n    """Doc."""\n')
    assert file_shape(BEFORE, after)["constants_introduced"] == 0


def test_shape_features_sum_counts_and_take_the_maximum_depth_across_files():
    after = BEFORE.replace("        use(item)\n", "        if item:\n            use(item)\n")
    features = shape_features({"a.py": BEFORE, "b.py": BEFORE}, {"a.py": after, "b.py": after})
    assert features["wraps_if"] == 2
    assert features["max_depth_after"] == 2
    assert features["max_depth_before"] == 1


def test_a_deleted_file_counts_its_removed_functions():
    features = shape_features({"a.py": BEFORE}, {"a.py": ""})
    assert features["functions_added"] == 0
    assert features["functions_removed"] == 2


def test_an_addition_in_one_file_and_a_removal_in_another_both_count_and_none_is_negative():
    added = BEFORE.replace("        use(item)\n", "        if item:\n            use(item)\n")
    removed = BEFORE.replace("def g(items):\n    for item in items:\n        use(item)\n", "")
    features = shape_features({"a.py": BEFORE, "b.py": BEFORE}, {"a.py": added, "b.py": removed})
    assert features["ifs_added"] == 1
    assert features["functions_removed"] == 1
    assert features["calls_removed"] == 1
    assert min(features.values()) >= 0
