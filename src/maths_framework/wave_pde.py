"""Custom 2D scalar wave PDE solver using Finite-Difference Time-Domain (FDTD)."""

import math
from typing import List

from src.maths_framework.complex_number import RealLike, _validate_real
from src.maths_framework.exceptions import InvalidNumberError, NumericalInstabilityError


def _validate_int_min(value: object, name: str, minimum: int) -> int:
    """Validate that a value is an integer (not bool) at least equal to minimum."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidNumberError(f"{name} must be an integer.")
    if value < minimum:
        raise InvalidNumberError(f"{name} must be at least {minimum}.")
    return value


class WaveEquation2DSolver:
    """Solves d^2u/dt^2 = c^2 * (d^2u/dx^2 + d^2u/dy^2) on a 2D grid with barriers."""

    def __init__(
        self,
        width: int,
        height: int,
        wave_speed: RealLike = 1.0,
        dx: RealLike = 1.0,
        dt: RealLike = 0.5,
        damping: RealLike = 0.002,
    ) -> None:
        """Initialize the 2D wave PDE grid and enforce the 2D CFL stability criterion."""
        self._width = _validate_int_min(width, "width", 5)
        self._height = _validate_int_min(height, "height", 5)
        c = _validate_real(wave_speed, "wave_speed")
        step_x = _validate_real(dx, "dx")
        step_t = _validate_real(dt, "dt")
        damp = _validate_real(damping, "damping")

        if c <= 0.0 or step_x <= 0.0 or step_t <= 0.0:
            raise InvalidNumberError("wave_speed, dx, and dt must be strictly positive.")
        if not (0.0 <= damp < 1.0):
            raise InvalidNumberError("damping must satisfy 0.0 <= damping < 1.0.")

        courant = (c * step_t) / step_x
        cfl_limit = 1.0 / math.sqrt(2.0)
        if courant > cfl_limit:
            raise NumericalInstabilityError(
                f"Courant number {courant:.4f} exceeds 2D CFL stability limit {cfl_limit:.4f}."
            )

        self._c2 = courant * courant
        self._damping = damp
        self._time_step = 0
        self._u_prev: List[List[float]] = [[0.0] * self._width for _ in range(self._height)]
        self._u_curr: List[List[float]] = [[0.0] * self._width for _ in range(self._height)]
        self._barrier: List[List[bool]] = [[False] * self._width for _ in range(self._height)]

    @property
    def width(self) -> int:
        """Return grid width in cells."""
        return self._width

    @property
    def height(self) -> int:
        """Return grid height in cells."""
        return self._height

    @property
    def time_step(self) -> int:
        """Return the number of elapsed FDTD simulation steps."""
        return self._time_step

    @property
    def grid(self) -> List[List[float]]:
        """Return a safe copy of the current wave amplitude field."""
        return [row[:] for row in self._u_curr]

    def _validate_coords(self, x: int, y: int) -> None:
        """Validate that (x, y) are integer coordinates inside the grid."""
        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or not isinstance(x, int)
            or not isinstance(y, int)
            or not (0 <= x < self._width and 0 <= y < self._height)
        ):
            raise InvalidNumberError("Grid coordinates (x, y) must be valid integers inside bounds.")

    def set_barrier(self, x: int, y: int, blocked: bool = True) -> None:
        """Mark or unmark a cell as a solid reflective barrier (amplitude clamped to 0)."""
        self._validate_coords(x, y)
        if not isinstance(blocked, bool):
            raise InvalidNumberError("blocked must be a boolean.")
        self._barrier[y][x] = blocked
        if blocked:
            self._u_curr[y][x] = 0.0
            self._u_prev[y][x] = 0.0

    def inject_source(self, x: int, y: int, amplitude: RealLike) -> None:
        """Inject a wave displacement at (x, y) if the cell is not blocked by a barrier."""
        self._validate_coords(x, y)
        amp = _validate_real(amplitude, "amplitude")
        if not self._barrier[y][x]:
            self._u_curr[y][x] = amp

    def step(self) -> None:
        """Advance the 2D wave field by one discrete time step dt."""
        u_next = [[0.0] * self._width for _ in range(self._height)]
        damp_factor = 1.0 - self._damping
        c2 = self._c2

        for y in range(1, self._height - 1):
            for x in range(1, self._width - 1):
                if self._barrier[y][x]:
                    continue
                laplacian = (
                    self._u_curr[y][x + 1]
                    + self._u_curr[y][x - 1]
                    + self._u_curr[y + 1][x]
                    + self._u_curr[y - 1][x]
                    - 4.0 * self._u_curr[y][x]
                )
                u_next[y][x] = (
                    2.0 * self._u_curr[y][x] - self._u_prev[y][x] + c2 * laplacian
                ) * damp_factor

        self._u_prev = self._u_curr
        self._u_curr = u_next
        self._time_step += 1

    def reset(self) -> None:
        """Clear wave amplitudes and reset time step to zero while preserving barriers."""
        self._u_prev = [[0.0] * self._width for _ in range(self._height)]
        self._u_curr = [[0.0] * self._width for _ in range(self._height)]
        self._time_step = 0

    def total_energy(self) -> float:
        """Return the discrete L2 wave energy sum(u^2) across the entire grid."""
        return sum(val * val for row in self._u_curr for val in row)