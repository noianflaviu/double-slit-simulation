"""Strict input validation and safe parsing for all simulation parameters."""

import math
from typing import List, Mapping, Optional

from src.services.models import ConfigValidationError, ExperimentConfig

VALID_SLIT_MODES = frozenset({"both", "left", "right"})


class ExperimentValidator:
    """Validates ExperimentConfig objects, raw GUI inputs, and emission counts."""

    @staticmethod
    def _check_float_range(
        value: object, name: str, low: float, high: float, errors: List[str]
    ) -> Optional[float]:
        """Validate a finite numeric value within [low, high], appending errors if invalid."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{name} must be a real number.")
            return None
        numeric = float(value)
        if not math.isfinite(numeric):
            errors.append(f"{name} must be finite.")
            return None
        if not (low <= numeric <= high):
            errors.append(f"{name} must be between {low} and {high}.")
            return None
        return numeric

    @staticmethod
    def _parse_float(raw_value: object, name: str) -> float:
        """Safely parse a string or number from GUI controls into a finite float."""
        if isinstance(raw_value, bool):
            raise ConfigValidationError(f"{name} must be a valid number, not a boolean.")
        if isinstance(raw_value, (int, float)):
            val = float(raw_value)
        elif isinstance(raw_value, str):
            text = raw_value.strip()
            if not text:
                raise ConfigValidationError(f"{name} cannot be empty.")
            try:
                val = float(text)
            except ValueError as exc:
                raise ConfigValidationError(f"{name} must be a valid number.") from exc
        else:
            raise ConfigValidationError(f"{name} must be a valid number.")
        if not math.isfinite(val):
            raise ConfigValidationError(f"{name} must be finite.")
        return val

    @staticmethod
    def _parse_int(raw_value: object, name: str) -> int:
        """Safely parse a string or integer from GUI controls into an int."""
        if isinstance(raw_value, bool):
            raise ConfigValidationError(f"{name} must be a valid integer, not a boolean.")
        if isinstance(raw_value, int):
            return raw_value
        if isinstance(raw_value, str):
            text = raw_value.strip()
            if not text:
                raise ConfigValidationError(f"{name} cannot be empty.")
            try:
                return int(text)
            except ValueError as exc:
                raise ConfigValidationError(f"{name} must be a valid integer.") from exc
        raise ConfigValidationError(f"{name} must be a valid integer.")

    @classmethod
    def validate_config(cls, config: object) -> ExperimentConfig:
        """Validate all physical bounds and inter-parameter constraints of an ExperimentConfig."""
        if not isinstance(config, ExperimentConfig):
            raise ConfigValidationError("config must be an ExperimentConfig instance.")

        errors: List[str] = []
        wl = cls._check_float_range(config.wavelength_nm, "wavelength_nm", 100.0, 2000.0, errors)
        sep = cls._check_float_range(
            config.slit_separation_mm, "slit_separation_mm", 0.02, 5.0, errors
        )
        width = cls._check_float_range(config.slit_width_mm, "slit_width_mm", 0.005, 2.0, errors)
        dist = cls._check_float_range(
            config.screen_distance_m, "screen_distance_m", 0.1, 10.0, errors
        )
        half_w = cls._check_float_range(
            config.screen_half_width_mm, "screen_half_width_mm", 1.0, 100.0, errors
        )

        if sep is not None and width is not None and width >= sep:
            errors.append("slit_width_mm must be strictly smaller than slit_separation_mm.")

        if not isinstance(config.slit_mode, str) or config.slit_mode not in VALID_SLIT_MODES:
            errors.append(f"slit_mode must be one of {sorted(VALID_SLIT_MODES)}.")

        if not isinstance(config.detector_on, bool):
            errors.append("detector_on must be a boolean.")

        if isinstance(config.num_bins, bool) or not isinstance(config.num_bins, int):
            errors.append("num_bins must be an integer.")
        elif not (20 <= config.num_bins <= 2000):
            errors.append("num_bins must be between 20 and 2000.")

        if errors:
            raise ConfigValidationError(" | ".join(errors))

        return ExperimentConfig(
            wavelength_nm=wl,  # type: ignore[arg-type]
            slit_separation_mm=sep,  # type: ignore[arg-type]
            slit_width_mm=width,  # type: ignore[arg-type]
            screen_distance_m=dist,  # type: ignore[arg-type]
            slit_mode=config.slit_mode,
            detector_on=config.detector_on,
            screen_half_width_mm=half_w,  # type: ignore[arg-type]
            num_bins=config.num_bins,
        )

    @classmethod
    def parse_raw_config(cls, raw: Mapping[str, object]) -> ExperimentConfig:
        """Parse and validate a dictionary of raw GUI values without risking crashes."""
        if not isinstance(raw, Mapping):
            raise ConfigValidationError("raw configuration must be a mapping.")

        defaults = ExperimentConfig()
        mode_raw = raw.get("slit_mode", defaults.slit_mode)
        mode = mode_raw.strip().lower() if isinstance(mode_raw, str) else mode_raw
        detector_raw = raw.get("detector_on", defaults.detector_on)

        config = ExperimentConfig(
            wavelength_nm=cls._parse_float(
                raw.get("wavelength_nm", defaults.wavelength_nm), "wavelength_nm"
            ),
            slit_separation_mm=cls._parse_float(
                raw.get("slit_separation_mm", defaults.slit_separation_mm), "slit_separation_mm"
            ),
            slit_width_mm=cls._parse_float(
                raw.get("slit_width_mm", defaults.slit_width_mm), "slit_width_mm"
            ),
            screen_distance_m=cls._parse_float(
                raw.get("screen_distance_m", defaults.screen_distance_m), "screen_distance_m"
            ),
            slit_mode=mode,  # type: ignore[arg-type]
            detector_on=detector_raw,  # type: ignore[arg-type]
            screen_half_width_mm=cls._parse_float(
                raw.get("screen_half_width_mm", defaults.screen_half_width_mm),
                "screen_half_width_mm",
            ),
            num_bins=cls._parse_int(raw.get("num_bins", defaults.num_bins), "num_bins"),
        )
        return cls.validate_config(config)

    @staticmethod
    def validate_particle_count(count: object) -> int:
        """Validate the number of particles requested for a single emission batch."""
        if isinstance(count, bool) or not isinstance(count, int):
            raise ConfigValidationError("particle count must be an integer.")
        if not (1 <= count <= 50000):
            raise ConfigValidationError("particle count must be between 1 and 50000.")
        return count
