"""Custom ComplexNumber implementation built from scratch without external libraries."""

import math
from typing import Union

from src.maths_framework.exceptions import InvalidNumberError, MathDivisionByZeroError

RealLike = Union[int, float]


def _validate_real(value: RealLike, name: str) -> float:
    """Validate that a value is a finite real number (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidNumberError(f"{name} must be a real number (int or float).")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise InvalidNumberError(f"{name} must be finite (not NaN or infinity).")
    return numeric


class ComplexNumber:
    """Immutable complex number z = real + i * imag implemented from scratch."""

    def __init__(self, real: RealLike, imag: RealLike = 0.0) -> None:
        """Initialize a complex number from validated real and imaginary parts."""
        self._real = _validate_real(real, "real")
        self._imag = _validate_real(imag, "imag")

    @property
    def real(self) -> float:
        """Return the real component of the complex number."""
        return self._real

    @property
    def imag(self) -> float:
        """Return the imaginary component of the complex number."""
        return self._imag

    @classmethod
    def unit_phasor(cls, angle_rad: RealLike) -> "ComplexNumber":
        """Compute e^(i * angle_rad) = cos(angle) + i * sin(angle) via Euler's formula."""
        angle = _validate_real(angle_rad, "angle_rad")
        return cls(math.cos(angle), math.sin(angle))

    @classmethod
    def from_polar(cls, radius: RealLike, angle_rad: RealLike) -> "ComplexNumber":
        """Construct a complex number from polar coordinates (radius >= 0, angle in radians)."""
        r = _validate_real(radius, "radius")
        if r < 0.0:
            raise InvalidNumberError("radius must be non-negative.")
        angle = _validate_real(angle_rad, "angle_rad")
        return cls(r * math.cos(angle), r * math.sin(angle))

    def _coerce_other(self, other: Union["ComplexNumber", RealLike]) -> "ComplexNumber":
        """Convert another operand into a ComplexNumber or raise InvalidNumberError."""
        if isinstance(other, ComplexNumber):
            return other
        return ComplexNumber(_validate_real(other, "operand"), 0.0)

    def __add__(self, other: Union["ComplexNumber", RealLike]) -> "ComplexNumber":
        """Return the sum of this complex number and another complex or real number."""
        rhs = self._coerce_other(other)
        return ComplexNumber(self._real + rhs._real, self._imag + rhs._imag)

    def __sub__(self, other: Union["ComplexNumber", RealLike]) -> "ComplexNumber":
        """Return the difference between this complex number and another number."""
        rhs = self._coerce_other(other)
        return ComplexNumber(self._real - rhs._real, self._imag - rhs._imag)

    def __mul__(self, other: Union["ComplexNumber", RealLike]) -> "ComplexNumber":
        """Return the product of this complex number and another complex or real number."""
        rhs = self._coerce_other(other)
        real_part = self._real * rhs._real - self._imag * rhs._imag
        imag_part = self._real * rhs._imag + self._imag * rhs._real
        return ComplexNumber(real_part, imag_part)

    def __truediv__(self, other: Union["ComplexNumber", RealLike]) -> "ComplexNumber":
        """Return the quotient of this complex number divided by a non-zero number."""
        rhs = self._coerce_other(other)
        denom = rhs.magnitude_squared()
        if denom == 0.0:
            raise MathDivisionByZeroError("Cannot divide a ComplexNumber by zero.")
        real_part = (self._real * rhs._real + self._imag * rhs._imag) / denom
        imag_part = (self._imag * rhs._real - self._real * rhs._imag) / denom
        return ComplexNumber(real_part, imag_part)

    def __neg__(self) -> "ComplexNumber":
        """Return the additive inverse -z."""
        return ComplexNumber(-self._real, -self._imag)

    def conjugate(self) -> "ComplexNumber":
        """Return the complex conjugate real - i * imag."""
        return ComplexNumber(self._real, -self._imag)

    def magnitude_squared(self) -> float:
        """Return |z|^2 = real^2 + imag^2 (used for quantum probability density)."""
        return self._real * self._real + self._imag * self._imag

    def magnitude(self) -> float:
        """Return the Euclidean modulus |z|."""
        return math.sqrt(self.magnitude_squared())

    def phase(self) -> float:
        """Return the principal argument arg(z) in radians within (-pi, pi]."""
        return math.atan2(self._imag, self._real)

    def is_close(self, other: "ComplexNumber", tol: RealLike = 1e-9) -> bool:
        """Check whether another ComplexNumber is equal within a positive tolerance."""
        if not isinstance(other, ComplexNumber):
            raise InvalidNumberError("other must be a ComplexNumber.")
        valid_tol = _validate_real(tol, "tol")
        if valid_tol <= 0.0:
            raise InvalidNumberError("tol must be strictly positive.")
        return (
            math.isclose(self._real, other._real, rel_tol=valid_tol, abs_tol=valid_tol)
            and math.isclose(self._imag, other._imag, rel_tol=valid_tol, abs_tol=valid_tol)
        )

    def __eq__(self, other: object) -> bool:
        """Compare two ComplexNumber instances for approximate equality."""
        if not isinstance(other, ComplexNumber):
            return False
        return self.is_close(other)

    def __repr__(self) -> str:
        """Return an unambiguous developer representation."""
        return f"ComplexNumber(real={self._real}, imag={self._imag})"

    def __str__(self) -> str:
        """Return a human-readable string representation."""
        sign = "+" if self._imag >= 0 else "-"
        return f"{self._real:.4f} {sign} {abs(self._imag):.4f}i"