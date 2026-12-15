"""Unit tests for the DoubleSlitSimulator service."""

import math
import pytest

from src.services.models import ConfigValidationError, ExperimentConfig
from src.services.simulator import PRESETS, DoubleSlitSimulator


def test_quantum_interference_vs_detector_classical_distribution():
    sim_wave = DoubleSlitSimulator(PRESETS["Green Laser (532 nm)"], seed=42)
    sim_det = DoubleSlitSimulator(PRESETS["Detector Active (Classical)"], seed=42)

    assert len(sim_wave.y_positions_mm) == 300
    assert math.isclose(sum(sim_wave.probabilities), 1.0, rel_tol=1e-9)
    assert math.isclose(sum(sim_det.probabilities), 1.0, rel_tol=1e-9)

    assert min(sim_wave.probabilities) < min(sim_det.probabilities)
    assert sim_wave.config.detector_on is False


def test_single_slit_modes_and_exact_sinc_zero_branch():
    cfg_left = ExperimentConfig(
        slit_separation_mm=2.0,
        slit_width_mm=0.2,
        screen_half_width_mm=1.0,
        num_bins=21,
        slit_mode="left",
    )
    sim = DoubleSlitSimulator(cfg_left, seed=1)
    assert math.isclose(sum(sim.probabilities), 1.0, rel_tol=1e-9)

    cfg_right = ExperimentConfig(
        slit_separation_mm=2.0,
        slit_width_mm=0.2,
        screen_half_width_mm=1.0,
        num_bins=21,
        slit_mode="right",
    )
    sim.update_config(cfg_right)
    assert math.isclose(sum(sim.probabilities), 1.0, rel_tol=1e-9)


def test_particle_emission_histogram_reset_and_csv_export():
    sim = DoubleSlitSimulator(seed=7)
    assert all(v == 0.0 for v in sim.normalized_histogram())

    batch = sim.emit_particles(200)
    assert len(batch) == 200
    assert len(sim.hits) == 200
    assert sum(sim.histogram) == 200
    assert math.isclose(sum(sim.normalized_histogram()), 1.0, rel_tol=1e-9)

    csv_text = sim.export_profile_csv()
    lines = csv_text.splitlines()
    assert lines[0] == "y_mm,theoretical_prob,empirical_hits,empirical_prob"
    assert len(lines) == 301

    metrics = sim.summary_metrics()
    assert metrics["total_hits"] == 200.0
    assert metrics["fringe_spacing_mm"] > 0.0

    sim.reset_particles()
    assert len(sim.hits) == 0


def test_wave_pde_stepping_and_validation():
    sim = DoubleSlitSimulator(seed=3, pde_width=24, pde_height=18)
    grid = sim.step_wave_field(steps=5)
    assert len(grid) == 18
    assert len(sim.pde_grid) == 18
    assert sim.summary_metrics()["pde_energy"] > 0.0

    with pytest.raises(ConfigValidationError):
        sim.step_wave_field(steps=0)
    with pytest.raises(ConfigValidationError):
        sim.step_wave_field(steps=True)
