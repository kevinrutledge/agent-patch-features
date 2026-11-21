from design_checks import skewness


def test_skewness_is_zero_for_a_symmetric_sample_and_positive_for_a_right_tail():
    assert skewness([1.0, 2.0, 3.0]) == 0.0
    assert skewness([0.0, 0.0, 0.0, 10.0]) > 1
    assert skewness([5.0, 5.0]) == 0.0
