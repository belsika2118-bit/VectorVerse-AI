import os
import numpy as np
import pytest

from app.services import vector_math_service as vm


def test_info_counts_dimensions():
    assert vm.vector_info([1, 2, 3]).result == 3


def test_magnitude_3_4_5_triangle():
    assert vm.magnitude([3, 4]).result == pytest.approx(5.0)


def test_magnitude_matches_numpy():
    v = [1.5, -2.0, 4.25, 0.1]
    assert vm.magnitude(v).result == pytest.approx(np.linalg.norm(v))


def test_add_and_subtract_match_numpy():
    a, b = [3.0, 4.0, -1.0], [1.0, 2.0, 5.0]
    assert vm.add(a, b).result == pytest.approx(list(np.add(a, b)))
    assert vm.subtract(a, b).result == pytest.approx(list(np.subtract(a, b)))


def test_dot_matches_numpy():
    a, b = [3.0, 4.0], [1.0, 2.0]
    assert vm.dot(a, b).result == pytest.approx(11.0)
    assert vm.dot(a, b).result == pytest.approx(float(np.dot(a, b)))


def test_perpendicular_and_opposite_dot_products():
    assert vm.dot([1, 0], [0, 1]).result == pytest.approx(0.0)
    assert vm.dot([1, 0], [-1, 0]).result == pytest.approx(-1.0)


def test_normalize_gives_unit_length():
    result = vm.normalize([3, 4]).result
    assert result == pytest.approx([0.6, 0.8])
    assert np.linalg.norm(result) == pytest.approx(1.0)


def test_normalize_zero_vector_raises():
    with pytest.raises(vm.VectorMathError):
        vm.normalize([0, 0, 0])


def test_mismatched_dimensions_raise():
    with pytest.raises(vm.VectorMathError):
        vm.add([1, 2], [1, 2, 3])


def test_steps_and_explanation_are_provided():
    outcome = vm.magnitude([3, 4])
    assert len(outcome.steps) >= 3
    assert outcome.explanation