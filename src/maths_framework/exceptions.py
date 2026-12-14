"""Custom exceptions for the custom mathematics framework."""


class MathFrameworkError(Exception):
    """Base exception for all mathematics framework errors."""


class InvalidNumberError(MathFrameworkError, TypeError):
    """Raised when a non-numeric, boolean, NaN, or infinite value is supplied."""


class MathDivisionByZeroError(MathFrameworkError, ZeroDivisionError):
    """Raised when attempting to divide by zero in the math framework."""


class InvalidMatrixError(MathFrameworkError, ValueError):
    """Raised when a matrix has invalid dimensions, indices, or projection parameters."""


class NumericalInstabilityError(MathFrameworkError, ValueError):
    """Raised when PDE solver parameters violate the CFL numerical stability condition."""