"""Core double-slit quantum interference simulator and 2D wave PDE orchestrator."""

import bisect
import math
import random
from typing import Dict, List, Optional

from src.maths_framework.complex_number import ComplexNumber
from src.maths_framework.vector3d import Vector3D
from src.maths_framework.wave_pde import WaveEquation2DSolver
from src.services.models import ConfigValidationError, ExperimentConfig, ParticleHit
from src.services.validator import ExperimentValidator

PRESETS: Dict[str, ExperimentConfig] = {
    "Green Laser (532 nm)": ExperimentConfig(
        wavelength_nm=532.0, slit_separation_mm=0.25, slit_width_mm=0.05, screen_distance_m=1.0
    ),
    "Red He-Ne Laser (633 nm)": ExperimentConfig(
        wavelength_nm=633.0, slit_separation_mm=0.30, slit_width_mm=0.05, screen_distance_m=1.2
    ),
    "Blue Diode (450 nm)": ExperimentConfig(
        wavelength_nm=450.0, slit_separation_mm=0.22, slit_width_mm=0.04, screen_distance_m=1.0
    ),
    "Detector Active (Classical)": ExperimentConfig(
        wavelength_nm=532.0,
        slit_separation_mm=0.25,
        slit_width_mm=0.05,
        screen_distance_m=1.0,
        detector_on=True,
    ),
    "Single Slit Diffraction": ExperimentConfig(
        wavelength_nm=532.0,
        slit_separation_mm=0.25,
        slit_width_mm=0.06,
        screen_distance_m=1.0,
        slit_mode="left",
    ),
}


class DoubleSlitSimulator:
    """Computes quantum interference probabilities, samples particle hits, and steps the 2D wave PDE."""

    def __init__(
        self,
        config: Optional[ExperimentConfig] = None,
        seed: Optional[int] = None,
        pde_width: int = 48,
        pde_height: int = 32,
    ) -> None:
        """Initialize the simulator with a validated ExperimentConfig and 2D wave grid."""
        self._config = ExperimentValidator.validate_config(
            ExperimentConfig() if config is None else config
        )
        self._rng = random.Random(seed)
        self._pde = WaveEquation2DSolver(
            width=pde_width, height=pde_height, wave_speed=1.0, dx=1.0, dt=0.45, damping=0.005
        )
        self._y_positions_mm: List[float] = []
        self._probabilities: List[float] = []
        self._cdf: List[float] = []
        self._hits: List[ParticleHit] = []
        self._histogram: List[int] = []
        self._rebuild_state()

    @property
    def config(self) -> ExperimentConfig:
        """Return the active validated ExperimentConfig."""
        return self._config

    @property
    def y_positions_mm(self) -> List[float]:
        """Return screen sampling positions in millimeters."""
        return list(self._y_positions_mm)

    @property
    def probabilities(self) -> List[float]:
        """Return normalized theoretical detection probabilities per screen bin."""
        return list(self._probabilities)

    @property
    def hits(self) -> List[ParticleHit]:
        """Return all recorded particle impacts for the current run."""
        return list(self._hits)

    @property
    def histogram(self) -> List[int]:
        """Return raw hit counts per screen bin."""
        return list(self._histogram)

    @property
    def pde_grid(self) -> List[List[float]]:
        """Return the current 2D FDTD wave amplitude field."""
        return self._pde.grid

    @staticmethod
    def _single_slit_envelope(
        delta_y: float, distance: float, wavelength_m: float, slit_width_m: float
    ) -> float:
        """Compute the single-slit Fraunhofer diffraction envelope sinc(beta)."""
        beta = (math.pi * slit_width_m / wavelength_m) * (delta_y / distance)
        if abs(beta) < 1e-12:
            return 1.0
        return math.sin(beta) / beta

    def _slit_wave(
        self,
        slit_pos: Vector3D,
        screen_pos: Vector3D,
        wavelength_m: float,
        slit_width_m: float,
    ) -> ComplexNumber:
        """Compute the complex wave amplitude arriving at screen_pos from a single slit."""
        r = slit_pos.distance_to(screen_pos)
        k = (2.0 * math.pi) / wavelength_m
        envelope = self._single_slit_envelope(
            screen_pos.y - slit_pos.y, r, wavelength_m, slit_width_m
        )
        return ComplexNumber.unit_phasor(k * r) * envelope

    def _configure_pde_barriers(self) -> None:
        """Configure the solid barrier and slit openings inside the 2D wave PDE grid."""
        self._pde.reset()
        wall_x = self._pde.width // 2
        mid_y = self._pde.height // 2
        sep_cells = max(
            4,
            min(
                self._pde.height // 2 - 2,
                int(round(4.0 + self._config.slit_separation_mm * 3.0)),
            ),
        )
        half_gap = max(1, min(2, int(round(self._config.slit_width_mm * 4.0))))
        top_center = max(2, mid_y - sep_cells // 2)
        bot_center = min(self._pde.height - 3, mid_y + sep_cells // 2)

        for y in range(1, self._pde.height - 1):
            in_left = self._config.slit_mode in ("both", "left") and abs(y - top_center) < half_gap
            in_right = self._config.slit_mode in ("both", "right") and abs(y - bot_center) < half_gap
            self._pde.set_barrier(wall_x, y, not (in_left or in_right))

    def _rebuild_state(self) -> None:
        """Recompute the theoretical intensity distribution, CDF, and reset empirical data."""
        wl_m = self._config.wavelength_nm * 1e-9
        d_m = self._config.slit_separation_mm * 1e-3
        a_m = self._config.slit_width_mm * 1e-3
        dist_m = self._config.screen_distance_m
        half_w_mm = self._config.screen_half_width_mm
        bins = self._config.num_bins

        slit_left = Vector3D(0.0, d_m / 2.0, 0.0)
        slit_right = Vector3D(0.0, -d_m / 2.0, 0.0)
        step_mm = (2.0 * half_w_mm) / (bins - 1)

        y_mm_list: List[float] = []
        raw_intensities: List[float] = []

        for i in range(bins):
            y_mm = -half_w_mm + i * step_mm
            y_mm_list.append(y_mm)
            point = Vector3D(dist_m, y_mm * 1e-3, 0.0)

            psi_l = self._slit_wave(slit_left, point, wl_m, a_m)
            psi_r = self._slit_wave(slit_right, point, wl_m, a_m)

            if self._config.slit_mode == "left":
                intensity = psi_l.magnitude_squared()
            elif self._config.slit_mode == "right":
                intensity = psi_r.magnitude_squared()
            elif self._config.detector_on:
                intensity = psi_l.magnitude_squared() + psi_r.magnitude_squared()
            else:
                intensity = (psi_l + psi_r).magnitude_squared()

            raw_intensities.append(intensity)

        total = sum(raw_intensities)
        self._y_positions_mm = y_mm_list
        self._probabilities = [val / total for val in raw_intensities]

        cdf: List[float] = []
        running = 0.0
        for prob in self._probabilities:
            running += prob
            cdf.append(running)
        cdf[-1] = 1.0
        self._cdf = cdf

        self.reset_particles()
        self._configure_pde_barriers()

    def update_config(self, new_config: ExperimentConfig) -> None:
        """Validate and apply a new ExperimentConfig, resetting particle and wave state."""
        self._config = ExperimentValidator.validate_config(new_config)
        self._rebuild_state()

    def reset_particles(self) -> None:
        """Clear accumulated particle hits and histogram counts."""
        self._hits = []
        self._histogram = [0] * self._config.num_bins

    def emit_particles(self, count: int) -> List[ParticleHit]:
        """Sample `count` new particle hits from the quantum probability distribution."""
        valid_count = ExperimentValidator.validate_particle_count(count)
        new_hits: List[ParticleHit] = []
        for _ in range(valid_count):
            u = self._rng.random()
            idx = bisect.bisect_left(self._cdf, u)
            hit = ParticleHit(
                y_mm=self._y_positions_mm[idx],
                z_norm=self._rng.uniform(-1.0, 1.0),
                bin_index=idx,
            )
            self._hits.append(hit)
            self._histogram[idx] += 1
            new_hits.append(hit)
        return new_hits

    def step_wave_field(self, steps: int = 1) -> List[List[float]]:
        """Inject a continuous plane wave source and advance the 2D FDTD wave PDE."""
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ConfigValidationError("steps must be a positive integer.")
        omega = (2.0 * math.pi) / max(4.0, self._config.wavelength_nm / 100.0)
        for _ in range(steps):
            amplitude = math.sin(omega * self._pde.time_step)
            for y in range(2, self._pde.height - 2):
                self._pde.inject_source(2, y, amplitude)
            self._pde.step()
        return self._pde.grid

    def normalized_histogram(self) -> List[float]:
        """Return the empirical hit frequency per bin (zeros if no hits recorded)."""
        total = len(self._hits)
        if total == 0:
            return [0.0] * self._config.num_bins
        return [count / total for count in self._histogram]

    def summary_metrics(self) -> Dict[str, float]:
        """Return physical summary metrics (fringe spacing, central probability, total hits)."""
        wl_m = self._config.wavelength_nm * 1e-9
        d_m = self._config.slit_separation_mm * 1e-3
        fringe_spacing_mm = ((wl_m * self._config.screen_distance_m) / d_m) * 1e3
        center_idx = self._config.num_bins // 2
        return {
            "total_hits": float(len(self._hits)),
            "fringe_spacing_mm": fringe_spacing_mm,
            "central_probability": self._probabilities[center_idx],
            "max_probability": max(self._probabilities),
            "pde_energy": self._pde.total_energy(),
        }

    def export_profile_csv(self) -> str:
        """Serialize the theoretical and empirical screen profiles as CSV text."""
        empirical = self.normalized_histogram()
        lines = ["y_mm,theoretical_prob,empirical_hits,empirical_prob"]
        for y_mm, prob, count, emp in zip(
            self._y_positions_mm, self._probabilities, self._histogram, empirical
        ):
            lines.append(f"{y_mm:.4f},{prob:.6f},{count},{emp:.6f}")
        return "\n".join(lines)
