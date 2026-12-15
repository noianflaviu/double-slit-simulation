"""Unit tests for 3D camera projection and spectral wavelength color mapping."""

import math
import pytest

from src.maths_framework.vector3d import Vector3D
from src.services.models import ConfigValidationError
from src.services.scene_projector import SceneProjector3D, wavelength_to_hex


@pytest.mark.parametrize(
    "wavelength, expected_prefix",
    [
        (250.0, "#8b5cf6"),
        (400.0, "#"),
        (465.0, "#"),
        (500.0, "#"),
        (545.0, "#"),
        (610.0, "#"),
        (700.0, "#ff0000"),
        (900.0, "#991b1b"),
    ],
)
def test_wavelength_to_hex_all_bands(wavelength, expected_prefix):
    color = wavelength_to_hex(wavelength)
    assert color.startswith(expected_prefix)
    assert len(color) == 7


def test_wavelength_to_hex_validation():
    for bad in (True, "532", 0.0, -100.0, float("inf")):
        with pytest.raises(ConfigValidationError):
            wavelength_to_hex(bad)  # type: ignore[arg-type]


def test_scene_projector_projection_and_validation():
    projector = SceneProjector3D(800, 600, yaw_deg=0.0, pitch_deg=0.0, camera_distance=5.0)
    center = projector.project(Vector3D(0.0, 0.0, 0.0))
    assert math.isclose(center.x, 400.0, abs_tol=1e-6)
    assert math.isclose(center.y, 300.0, abs_tol=1e-6)

    projector.set_angles(-30.0, 20.0)
    poly = projector.project_polyline([Vector3D(-1, 0, 0), Vector3D(1, 0, 0)])
    assert len(poly) == 2

    with pytest.raises(ConfigValidationError):
        SceneProjector3D(50, 600)
    with pytest.raises(ConfigValidationError):
        SceneProjector3D(800, 600, camera_distance=True)  # type: ignore[arg-type]
    with pytest.raises(ConfigValidationError):
        SceneProjector3D(800, 600, camera_distance=0.5)
    with pytest.raises(ConfigValidationError):
        SceneProjector3D(800, 600, fov_deg=170.0)
    with pytest.raises(ConfigValidationError):
        projector.set_angles(float("nan"), 10.0)
    with pytest.raises(ConfigValidationError):
        projector.project("not a vector")  # type: ignore[arg-type]
