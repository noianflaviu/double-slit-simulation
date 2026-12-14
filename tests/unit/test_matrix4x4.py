"""Unit tests for the custom Matrix4x4 class."""

import math
import pytest

from src.maths_framework.exceptions import (
    InvalidMatrixError,
    InvalidNumberError,
    MathDivisionByZeroError,
)
from src.maths_framework.matrix4x4 import Matrix4x4
from src.maths_framework.vector3d import Vector3D


def test_init_validation_and_at():
    m = Matrix4x4.identity()
    assert m.at(0, 0) == 1.0
    assert m.at(0, 1) == 0.0

    with pytest.raises(InvalidMatrixError):
        Matrix4x4("invalid")  # type: ignore[arg-type]
    with pytest.raises(InvalidMatrixError):
        Matrix4x4([[1, 0, 0, 0]])
    with pytest.raises(InvalidMatrixError):
        Matrix4x4([[1, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    with pytest.raises(InvalidMatrixError):
        m.at(4, 0)
    with pytest.raises(InvalidMatrixError):
        m.at(True, 0)


def test_translation_and_rotations():
    p = Vector3D(1, 0, 0)
    moved = Matrix4x4.translation(2, -3, 4).transform_point(p)
    assert moved == Vector3D(3, -3, 4)

    assert Matrix4x4.rotation_x(math.pi / 2).transform_point(Vector3D(0, 1, 0)) == Vector3D(0, 0, 1)
    assert Matrix4x4.rotation_y(math.pi / 2).transform_point(Vector3D(0, 0, 1)) == Vector3D(1, 0, 0)
    assert Matrix4x4.rotation_z(math.pi / 2).transform_point(Vector3D(1, 0, 0)) == Vector3D(0, 1, 0)


def test_perspective_projection_and_validation():
    proj = Matrix4x4.perspective(math.pi / 2, 1.0, 1.0, 10.0)
    near_pt = proj.transform_point(Vector3D(0, 0, -1.0))
    far_pt = proj.transform_point(Vector3D(0, 0, -10.0))
    assert math.isclose(near_pt.z, -1.0, abs_tol=1e-9)
    assert math.isclose(far_pt.z, 1.0, abs_tol=1e-9)

    with pytest.raises(InvalidMatrixError):
        Matrix4x4.perspective(0.0, 1.0, 1.0, 10.0)
    with pytest.raises(InvalidMatrixError):
        Matrix4x4.perspective(math.pi / 2, -1.0, 1.0, 10.0)
    with pytest.raises(InvalidMatrixError):
        Matrix4x4.perspective(math.pi / 2, 1.0, 0.0, 10.0)
    with pytest.raises(InvalidMatrixError):
        Matrix4x4.perspective(math.pi / 2, 1.0, 10.0, 5.0)


def test_matmul_errors_equality_and_repr():
    t = Matrix4x4.translation(1, 2, 3)
    i = Matrix4x4.identity()
    assert (t @ i) == t
    assert (t == i) is False
    assert (t == "not a matrix") is False
    assert repr(i).startswith("Matrix4x4(")

    with pytest.raises(InvalidMatrixError):
        _ = t @ 42  # type: ignore[operator]
    with pytest.raises(InvalidNumberError):
        t.transform_point("not a point")  # type: ignore[arg-type]

    zero_w = Matrix4x4([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]])
    with pytest.raises(MathDivisionByZeroError):
        zero_w.transform_point(Vector3D(1, 2, 3))