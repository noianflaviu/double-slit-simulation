"""Unit tests for the custom 2D FDTD WaveEquation2DSolver."""

import pytest

from src.maths_framework.exceptions import InvalidNumberError, NumericalInstabilityError
from src.maths_framework.wave_pde import WaveEquation2DSolver


def test_init_and_validation():
    solver = WaveEquation2DSolver(width=10, height=8, wave_speed=1.0, dx=1.0, dt=0.5, damping=0.01)
    assert solver.width == 10
    assert solver.height == 8
    assert solver.time_step == 0
    assert solver.total_energy() == 0.0

    with pytest.raises(InvalidNumberError):
        WaveEquation2DSolver(width=True, height=8)
    with pytest.raises(InvalidNumberError):
        WaveEquation2DSolver(width=4, height=8)
    with pytest.raises(InvalidNumberError):
        WaveEquation2DSolver(width=10, height=8, wave_speed=0.0)
    with pytest.raises(InvalidNumberError):
        WaveEquation2DSolver(width=10, height=8, damping=1.0)
    with pytest.raises(NumericalInstabilityError):
        WaveEquation2DSolver(width=10, height=8, wave_speed=2.0, dx=1.0, dt=0.5)


def test_barrier_source_propagation_and_reset():
    solver = WaveEquation2DSolver(width=9, height=9, wave_speed=1.0, dx=1.0, dt=0.5, damping=0.0)
    solver.set_barrier(4, 4, True)
    solver.inject_source(4, 4, 5.0)
    assert solver.grid[4][4] == 0.0

    solver.set_barrier(4, 4, False)
    solver.set_barrier(6, 4, True)
    solver.inject_source(4, 4, 2.0)
    assert solver.grid[4][4] == 2.0
    assert solver.total_energy() == 4.0

    solver.step()
    assert solver.time_step == 1
    assert solver.grid[4][5] > 0.0
    assert solver.grid[4][6] == 0.0

    solver.reset()
    assert solver.time_step == 0
    assert solver.total_energy() == 0.0


def test_coordinate_and_barrier_type_validation():
    solver = WaveEquation2DSolver(width=7, height=7)
    with pytest.raises(InvalidNumberError):
        solver.set_barrier(-1, 2, True)
    with pytest.raises(InvalidNumberError):
        solver.set_barrier(True, 2, True)
    with pytest.raises(InvalidNumberError):
        solver.set_barrier(2, 2, "yes")  # type: ignore[arg-type]
    with pytest.raises(InvalidNumberError):
        solver.inject_source(10, 2, 1.0)