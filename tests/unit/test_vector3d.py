"""Unit tests for the custom Vector3D class."""

import math
import pytest

from src.maths_framework.exceptions import InvalidNumberError, MathDivisionByZeroError
from src.maths_framework.vector3d import Vector3D


def test_init_and_properties():
    v = Vector3D(1, -2.5, 3)
    assert (v.x, v.y, v.z) == (1.0, -2.5, 3.0)
    assert Vector3D(4, 5).z == 0.0

    with pytest.raises(InvalidNumberError):
        Vector3D("1", 0, 0)  # type: ignore[arg-type]
    with pytest.raises(InvalidNumberError):
        Vector3D(True, 0, 0)


def test_vector_arithmetic_and_errors():
    u = Vector3D(1, 2, 3)
    v = Vector3D(4, -1, 2)

    assert (u + v) == Vector3D(5, 1, 5)
    assert (u - v) == Vector3D(-3, 3, 1)
    assert (u * 2.5) == Vector3D(2.5, 5.0, 7.5)
    assert (Vector3D(4, 6, 8) / 2) == Vector3D(2, 3, 4)
    assert (-u) == Vector3D(-1, -2, -3)

    with pytest.raises(InvalidNumberError):
        _ = u + 5  # type: ignore[operator]
    with pytest.raises(MathDivisionByZeroError):
        _ = u / 0


def test_dot_cross_norm_and_distance():
    i = Vector3D(1, 0, 0)
    j = Vector3D(0, 1, 0)
    k = Vector3D(0, 0, 1)

    assert i.dot(j) == 0.0
    assert Vector3D(1, 2, 3).dot(Vector3D(4, 5, 6)) == 32.0
    assert i.cross(j) == k
    assert Vector3D(3, 4, 0).norm_squared() == 25.0
    assert math.isclose(Vector3D(3, 4, 0).norm(), 5.0)
    assert Vector3D(0, 3, 4).normalize() == Vector3D(0.0, 0.6, 0.8)
    assert math.isclose(Vector3D(1, 1, 1).distance_to(Vector3D(1, 4, 5)), 5.0)

    with pytest.raises(MathDivisionByZeroError):
        Vector3D(0, 0, 0).normalize()


def test_equality_is_close_and_repr():
    v = Vector3D(1.0, 2.0, 3.0)
    assert v == Vector3D(1.0, 2.0, 3.0)
    assert (v == "not a vector") is False
    assert repr(v) == "Vector3D(x=1.0, y=2.0, z=3.0)"

    with pytest.raises(InvalidNumberError):
        v.is_close(v, tol=-1e-5)