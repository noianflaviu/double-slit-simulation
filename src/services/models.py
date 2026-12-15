"""Domain models and service-layer exceptions for the double-slit simulation."""

from dataclasses import dataclass


class ServiceError(Exception):
    """Base exception for all service-layer simulation errors."""


class ConfigValidationError(ServiceError, ValueError):
    """Raised when user-supplied simulation or camera parameters are invalid."""


@dataclass(frozen=True)
class ExperimentConfig:
    """Immutable validated configuration for the double-slit experiment."""

    wavelength_nm: float = 532.0
    slit_separation_mm: float = 0.25
    slit_width_mm: float = 0.05
    screen_distance_m: float = 1.0
    slit_mode: str = "both"
    detector_on: bool = False
    screen_half_width_mm: float = 15.0
    num_bins: int = 300


@dataclass(frozen=True)
class ParticleHit:
    """Represents a single particle impact recorded on the detection screen."""

    y_mm: float
    z_norm: float
    bin_index: int


@dataclass(frozen=True)
class ProjectedPoint:
    """Represents a 3D scene point projected onto 2D viewport pixel coordinates."""

    x: float
    y: float
    depth: float
