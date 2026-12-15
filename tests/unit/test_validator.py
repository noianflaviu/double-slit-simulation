"""Unit tests for strict simulation input validation and raw GUI parsing."""

import pytest

from src.services.models import ConfigValidationError, ExperimentConfig
from src.services.validator import ExperimentValidator


def test_validate_config_accepts_valid_config():
    cfg = ExperimentValidator.validate_config(ExperimentConfig())
    assert cfg.wavelength_nm == 532.0
    assert cfg.slit_mode == "both"
    assert cfg.detector_on is False


def test_validate_config_rejects_bad_types_and_bounds():
    with pytest.raises(ConfigValidationError):
        ExperimentValidator.validate_config("not a config")

    bad_cfg = ExperimentConfig(
        wavelength_nm=True,  # type: ignore[arg-type]
        slit_separation_mm=float("inf"),
        slit_width_mm=10.0,
        screen_distance_m=0.01,
        slit_mode="invalid",
        detector_on="yes",  # type: ignore[arg-type]
        screen_half_width_mm=0.5,
        num_bins=True,  # type: ignore[arg-type]
    )
    with pytest.raises(ConfigValidationError) as exc_info:
        ExperimentValidator.validate_config(bad_cfg)
    msg = str(exc_info.value)
    assert "wavelength_nm" in msg
    assert "slit_separation_mm" in msg
    assert "slit_mode" in msg
    assert "detector_on" in msg
    assert "num_bins" in msg

    with pytest.raises(ConfigValidationError):
        ExperimentValidator.validate_config(
            ExperimentConfig(slit_separation_mm=0.1, slit_width_mm=0.1)
        )
    with pytest.raises(ConfigValidationError):
        ExperimentValidator.validate_config(ExperimentConfig(num_bins=5))


def test_parse_raw_config_valid_and_invalid_inputs():
    parsed = ExperimentValidator.parse_raw_config(
        {
            "wavelength_nm": " 633.0 ",
            "slit_separation_mm": 0.3,
            "slit_width_mm": "0.05",
            "screen_distance_m": "1.5",
            "slit_mode": " LEFT ",
            "detector_on": True,
            "screen_half_width_mm": "20",
            "num_bins": "200",
        }
    )
    assert parsed.wavelength_nm == 633.0
    assert parsed.slit_mode == "left"
    assert parsed.num_bins == 200
    assert ExperimentValidator.parse_raw_config({"num_bins": 150}).num_bins == 150

    with pytest.raises(ConfigValidationError):
        ExperimentValidator.parse_raw_config("bad")  # type: ignore[arg-type]
    for bad_raw in (
        {"wavelength_nm": True},
        {"wavelength_nm": "   "},
        {"wavelength_nm": "abc"},
        {"wavelength_nm": None},
        {"wavelength_nm": "nan"},
        {"num_bins": False},
        {"num_bins": "   "},
        {"num_bins": "12.5"},
        {"num_bins": [100]},
    ):
        with pytest.raises(ConfigValidationError):
            ExperimentValidator.parse_raw_config(bad_raw)


def test_validate_particle_count():
    assert ExperimentValidator.validate_particle_count(500) == 500
    for bad in (True, "10", 0, -5, 50001):
        with pytest.raises(ConfigValidationError):
            ExperimentValidator.validate_particle_count(bad)
