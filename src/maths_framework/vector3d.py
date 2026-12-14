"""Custom 3D vector algebra implementation built from scratch."""

import math

from src.maths_framework.complex_number import RealLike, _validate_real
from src.maths_framework.exceptions import InvalidNumberError, MathDivisionByZeroError


class Vector3D:
    """Immutable 3D Euclidean vector (x, y, z) implemented from scratch."""

    def __init__(self, x: RealLike, y: RealLike, z: RealLike = 0.0) -> None:
        """Initialize a 3D vector from validated finite real coordinates."""
        self._x = _validate_real(x, "x")
        self._y = _validate_real(y, "y")
        self._z = _validate_real(z, "z")

    @property
    def x(self) -> float:
        """Return the x coordinate."""
        return self._x

    @property
    def y(self) -> float:
        """Return the y coordinate."""
        return self._y

    @property
    def z(self) -> float:
        """Return the z coordinate."""
        return self._z

    @staticmethod
    def _ensure_vector(other: object) -> "Vector3D":
        """Verify that an operand is a Vector3D instance."""
        if not isinstance(other, Vector3D):
            raise InvalidNumberError("Operand must be a Vector3D instance.")
        return other

    def __add__(self, other: "Vector3D") -> "Vector3D":
        """Return component-wise vector addition."""
        rhs = self._ensure_vector(other)
        return Vector3D(self._x + rhs._x, self._y + rhs._y, self._z + rhs._z)

    def __sub__(self, other: "Vector3D") -> "Vector3D":
        """Return component-wise vector subtraction."""
        rhs = self._ensure_vector(other)
        return Vector3D(self._x - rhs._x, self._y - rhs._y, self._z - rhs._z)

    def __mul__(self, scalar: RealLike) -> "Vector3D":
        """Scale the vector by a finite real scalar."""
        factor = _validate_real(scalar, "scalar")
        return Vector3D(self._x * factor, self._y * factor, self._z * factor)

    def __truediv__(self, scalar: RealLike) -> "Vector3D":
        """Divide the vector by a non-zero finite real scalar."""
        divisor = _validate_real(scalar, "scalar")
        if divisor == 0.0:
            raise MathDivisionByZeroError("Cannot divide a Vector3D by zero.")
        return Vector3D(self._x / divisor, self._y / divisor, self._z / divisor)

    def __neg__(self) -> "Vector3D":
        """Return the negated vector -v."""
        return Vector3D(-self._x, -self._y, -self._z)

    def dot(self, other: "Vector3D") -> float:
        """Compute the dot product u . v."""
        rhs = self._ensure_vector(other)
        return self._x * rhs._x + self._y * rhs._y + self._z * rhs._z

    def cross(self, other: "Vector3D") -> "Vector3D":
        """Compute the 3D cross product u x v."""
        rhs = self._ensure_vector(other)
        return Vector3D(
            self._y * rhs._z - self._z * rhs._y,
            self._z * rhs._x - self._x * rhs._z,
            self._x * rhs._y - self._y * rhs._x,
        )

    def norm_squared(self) -> float:
        """Return the squared Euclidean length ||v||^2."""
        return self.dot(self)

    def norm(self) -> float:
        """Return the Euclidean length ||v||."""
        return math.sqrt(self.norm_squared())

    def normalize(self) -> "Vector3D":
        """Return the unit vector in the same direction, or raise on zero vector."""
        length = self.norm()
        if length == 0.0:
            raise MathDivisionByZeroError("Cannot normalize the zero vector.")
        return self / length

    def distance_to(self, other: "Vector3D") -> float:
        """Return the Euclidean distance between this vector and another vector."""
        return (self - other).norm()

    def is_close(self, other: "Vector3D", tol: RealLike = 1e-9) -> bool:
        """Return True if all coordinates match within the given positive tolerance."""
        rhs = self._ensure_vector(other)
        valid_tol = _validate_real(tol, "tol")
        if valid_tol <= 0.0:
            raise InvalidNumberError("tol must be strictly positive.")
        return (
            math.isclose(self._x, rhs._x, rel_tol=valid_tol, abs_tol=valid_tol)
            and math.isclose(self._y, rhs._y, rel_tol=valid_tol, abs_tol=valid_tol)
            and math.isclose(self._z, rhs._z, rel_tol=valid_tol, abs_tol=valid_tol)
        )

    def __eq__(self, other: object) -> bool:
        """Compare two Vector3D instances for approximate equality."""
        if not isinstance(other, Vector3D):
            return False
        return self.is_close(other)

    def __repr__(self) -> str:
        """Return an unambiguous developer representation."""
        return f"Vector3D(x={self._x}, y={self._y}, z={self._z})"