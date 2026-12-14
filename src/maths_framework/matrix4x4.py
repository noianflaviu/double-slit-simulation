"""Custom 4x4 homogeneous transformation matrix built from scratch for 3D projection."""

import math
from typing import Sequence

from src.maths_framework.complex_number import RealLike, _validate_real
from src.maths_framework.exceptions import (
    InvalidMatrixError,
    InvalidNumberError,
    MathDivisionByZeroError,
)
from src.maths_framework.vector3d import Vector3D


class Matrix4x4:
    """Immutable 4x4 matrix supporting 3D affine and perspective transformations."""

    def __init__(self, rows: Sequence[Sequence[RealLike]]) -> None:
        """Initialize a 4x4 matrix from four validated rows of four finite reals."""
        if not isinstance(rows, (list, tuple)) or len(rows) != 4:
            raise InvalidMatrixError("Matrix4x4 requires exactly 4 rows.")
        validated_rows = []
        for r_idx, row in enumerate(rows):
            if not isinstance(row, (list, tuple)) or len(row) != 4:
                raise InvalidMatrixError(f"Row {r_idx} must contain exactly 4 elements.")
            validated_rows.append(
                tuple(_validate_real(val, f"entry[{r_idx}][{c_idx}]") for c_idx, val in enumerate(row))
            )
        self._data = tuple(validated_rows)

    def at(self, row: int, col: int) -> float:
        """Return the element at (row, col) with 0-based bounds checking."""
        if (
            isinstance(row, bool)
            or isinstance(col, bool)
            or not isinstance(row, int)
            or not isinstance(col, int)
            or not (0 <= row < 4 and 0 <= col < 4)
        ):
            raise InvalidMatrixError("Matrix indices must be integers between 0 and 3.")
        return self._data[row][col]

    @classmethod
    def identity(cls) -> "Matrix4x4":
        """Return the 4x4 identity matrix."""
        return cls(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

    @classmethod
    def translation(cls, tx: RealLike, ty: RealLike, tz: RealLike) -> "Matrix4x4":
        """Return a 3D translation matrix."""
        return cls(
            [
                [1.0, 0.0, 0.0, tx],
                [0.0, 1.0, 0.0, ty],
                [0.0, 0.0, 1.0, tz],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

    @classmethod
    def rotation_x(cls, angle_rad: RealLike) -> "Matrix4x4":
        """Return a rotation matrix around the X axis."""
        angle = _validate_real(angle_rad, "angle_rad")
        c, s = math.cos(angle), math.sin(angle)
        return cls(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, c, -s, 0.0],
                [0.0, s, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

    @classmethod
    def rotation_y(cls, angle_rad: RealLike) -> "Matrix4x4":
        """Return a rotation matrix around the Y axis."""
        angle = _validate_real(angle_rad, "angle_rad")
        c, s = math.cos(angle), math.sin(angle)
        return cls(
            [
                [c, 0.0, s, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-s, 0.0, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

    @classmethod
    def rotation_z(cls, angle_rad: RealLike) -> "Matrix4x4":
        """Return a rotation matrix around the Z axis."""
        angle = _validate_real(angle_rad, "angle_rad")
        c, s = math.cos(angle), math.sin(angle)
        return cls(
            [
                [c, -s, 0.0, 0.0],
                [s, c, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

    @classmethod
    def perspective(
        cls, fov_rad: RealLike, aspect: RealLike, near: RealLike, far: RealLike
    ) -> "Matrix4x4":
        """Return a right-handed perspective projection matrix mapping depth to [-1, 1]."""
        fov = _validate_real(fov_rad, "fov_rad")
        asp = _validate_real(aspect, "aspect")
        n = _validate_real(near, "near")
        f_plane = _validate_real(far, "far")

        if not (0.0 < fov < math.pi):
            raise InvalidMatrixError("fov_rad must be strictly between 0 and pi.")
        if asp <= 0.0:
            raise InvalidMatrixError("aspect ratio must be strictly positive.")
        if n <= 0.0 or f_plane <= n:
            raise InvalidMatrixError("near must be > 0 and far must be > near.")

        focal = 1.0 / math.tan(fov / 2.0)
        return cls(
            [
                [focal / asp, 0.0, 0.0, 0.0],
                [0.0, focal, 0.0, 0.0],
                [0.0, 0.0, (f_plane + n) / (n - f_plane), (2.0 * f_plane * n) / (n - f_plane)],
                [0.0, 0.0, -1.0, 0.0],
            ]
        )

    def __matmul__(self, other: "Matrix4x4") -> "Matrix4x4":
        """Multiply two 4x4 matrices (self @ other)."""
        if not isinstance(other, Matrix4x4):
            raise InvalidMatrixError("Matrix multiplication requires another Matrix4x4.")
        result = [
            [
                sum(self._data[r][k] * other._data[k][c] for k in range(4))
                for c in range(4)
            ]
            for r in range(4)
        ]
        return Matrix4x4(result)

    def transform_point(self, point: Vector3D) -> Vector3D:
        """Transform a 3D point in homogeneous coordinates and perform perspective divide."""
        if not isinstance(point, Vector3D):
            raise InvalidNumberError("point must be a Vector3D instance.")
        vec = (point.x, point.y, point.z, 1.0)
        out = [sum(self._data[r][k] * vec[k] for k in range(4)) for r in range(4)]
        if abs(out[3]) < 1e-12:
            raise MathDivisionByZeroError("Homogeneous w coordinate is zero during projection.")
        return Vector3D(out[0] / out[3], out[1] / out[3], out[2] / out[3])

    def __eq__(self, other: object) -> bool:
        """Compare two 4x4 matrices entry-wise within floating-point tolerance."""
        if not isinstance(other, Matrix4x4):
            return False
        for r in range(4):
            for c in range(4):
                if not math.isclose(self._data[r][c], other._data[r][c], rel_tol=1e-9, abs_tol=1e-9):
                    return False
        return True

    def __repr__(self) -> str:
        """Return an unambiguous developer representation."""
        return f"Matrix4x4({[list(row) for row in self._data]})"