"""Unit tests for the custom ComplexNumber class."""

import math
import pytest

from src.maths_framework.complex_number import ComplexNumber
from src.maths_framework.exceptions import InvalidNumberError, MathDivisionByZeroError


def test_init_and_properties():
    z = ComplexNumber(3, -4.5)
    assert z.real == 3.0
    assert z.imag == -4.5
    assert ComplexNumber(5).imag == 0.0


@pytest.mark.parametrize(
    "bad_real, bad_imag",
    [
        ("3", 0),
        (1, None),
        (True, 0),
        (0, False),
        (float("nan"), 0),
        (0, float("inf")),
        (float("-inf"), 0),
    ],
)
def test_init_rejects_invalid_values(bad_real, bad_imag):
    with pytest.raises(InvalidNumberError):
        ComplexNumber(bad_real, bad_imag)


def test_unit_phasor_and_polar():
    phasor = ComplexNumber.unit_phasor(math.pi / 2)
    assert phasor.is_close(ComplexNumber(0.0, 1.0))

    polar = ComplexNumber.from_polar(2.0, math.pi)
    assert polar.is_close(ComplexNumber(-2.0, 0.0))

    with pytest.raises(InvalidNumberError):
        ComplexNumber.from_polar(-1.0, 0.0)


def test_arithmetic_operations():
    a = ComplexNumber(3, 4)
    b = ComplexNumber(1, -2)

    assert (a + b) == ComplexNumber(4, 2)
    assert (a + 2) == ComplexNumber(5, 4)
    assert (a - b) == ComplexNumber(2, 6)
    assert (a - 1.5) == ComplexNumber(1.5, 4)
    assert (a * b) == ComplexNumber(11, -2)
    assert (a * 2) == ComplexNumber(6, 8)
    assert (a / b) == ComplexNumber(-1.0, 2.0)
    assert (a / 2) == ComplexNumber(1.5, 2.0)
    assert (-a) == ComplexNumber(-3, -4)


def test_invalid_operand_and_division_by_zero():
    z = ComplexNumber(1, 2)
    with pytest.raises(InvalidNumberError):
        _ = z + "invalid"
    with pytest.raises(MathDivisionByZeroError):
        _ = z / ComplexNumber(0, 0)
    with pytest.raises(MathDivisionByZeroError):
        _ = z / 0


def test_conjugate_magnitude_and_phase():
    z = ComplexNumber(3, 4)
    assert z.conjugate() == ComplexNumber(3, -4)
    assert z.magnitude_squared() == 25.0
    assert math.isclose(z.magnitude(), 5.0)
    assert math.isclose(ComplexNumber(0, 1).phase(), math.pi / 2)


def test_equality_is_close_and_strings():
    z1 = ComplexNumber(1.0, 2.0)
    z2 = ComplexNumber(1.0, -2.0)

    assert z1 == ComplexNumber(1.0, 2.0)
    assert z1 != z2
    assert (z1 == "not a complex") is False

    with pytest.raises(InvalidNumberError):
        z1.is_close("not a complex")  # type: ignore[arg-type]
    with pytest.raises(InvalidNumberError):
        z1.is_close(z2, tol=0.0)

    assert repr(z1) == "ComplexNumber(real=1.0, imag=2.0)"
    assert str(z1) == "1.0000 + 2.0000i"
    assert str(z2) == "1.0000 - 2.0000i"