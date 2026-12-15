"""Integration tests verifying maths_framework + services end-to-end pipeline."""

from src.maths_framework.vector3d import Vector3D
from src.services.scene_projector import SceneProjector3D, wavelength_to_hex
from src.services.simulator import DoubleSlitSimulator
from src.services.validator import ExperimentValidator


def test_full_gui_to_physics_to_3d_projection_pipeline():
    raw_gui_inputs = {
        "wavelength_nm": "532",
        "slit_separation_mm": "0.25",
        "slit_width_mm": "0.05",
        "screen_distance_m": "1.0",
        "slit_mode": "both",
        "detector_on": False,
        "screen_half_width_mm": "15.0",
        "num_bins": "120",
    }
    config = ExperimentValidator.parse_raw_config(raw_gui_inputs)
    sim = DoubleSlitSimulator(config, seed=99, pde_width=28, pde_height=20)
    hits = sim.emit_particles(300)
    sim.step_wave_field(steps=4)

    projector = SceneProjector3D(viewport_width=800, viewport_height=500)
    screen_points_3d = [
        Vector3D(1.5, hit.y_mm / 15.0, hit.z_norm * 0.6) for hit in hits[:20]
    ]
    projected = projector.project_polyline(screen_points_3d)

    assert len(projected) == 20
    assert wavelength_to_hex(config.wavelength_nm).startswith("#")
    assert sim.summary_metrics()["total_hits"] == 300.0
    assert sim.summary_metrics()["pde_energy"] > 0.0
