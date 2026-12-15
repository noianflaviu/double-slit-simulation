"""3D camera projection service (built on custom Matrix4x4) and spectral color mapping."""

import math
from typing import List, Sequence

from src.maths_framework.matrix4x4 import Matrix4x4
from src.maths_framework.vector3d import Vector3D
from src.services.models import ConfigValidationError, ProjectedPoint


def wavelength_to_hex(wavelength_nm: float) -> str:
    """Convert a light wavelength in nanometers to an approximate RGB hex color string."""
    if isinstance(wavelength_nm, bool) or not isinstance(wavelength_nm, (int, float)):
        raise ConfigValidationError("wavelength_nm must be a real number.")
    wl = float(wavelength_nm)
    if not math.isfinite(wl) or wl <= 0.0:
        raise ConfigValidationError("wavelength_nm must be strictly positive and finite.")

    if wl < 380.0:
        return "#8b5cf6"
    if wl > 780.0:
        return "#991b1b"

    if wl < 440.0:
        r, g, b = -(wl - 440.0) / 60.0, 0.0, 1.0
    elif wl < 490.0:
        r, g, b = 0.0, (wl - 440.0) / 50.0, 1.0
    elif wl < 510.0:
        r, g, b = 0.0, 1.0, -(wl - 510.0) / 20.0
    elif wl < 580.0:
        r, g, b = (wl - 510.0) / 70.0, 1.0, 0.0
    elif wl < 645.0:
        r, g, b = 1.0, -(wl - 645.0) / 65.0, 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0

    return f"#{int(round(r * 255)):02x}{int(round(g * 255)):02x}{int(round(b * 255)):02x}"


class SceneProjector3D:
    """Projects 3D double-slit apparatus coordinates onto a 2D viewport using Matrix4x4."""

    def __init__(
        self,
        viewport_width: int,
        viewport_height: int,
        yaw_deg: float = -32.0,
        pitch_deg: float = 22.0,
        camera_distance: float = 5.5,
        fov_deg: float = 50.0,
    ) -> None:
        """Initialize the 3D camera projector and precompute the MVP matrix."""
        for val, name in ((viewport_width, "viewport_width"), (viewport_height, "viewport_height")):
            if isinstance(val, bool) or not isinstance(val, int) or val < 100:
                raise ConfigValidationError(f"{name} must be an integer >= 100.")
        for val, name in (
            (camera_distance, "camera_distance"),
            (fov_deg, "fov_deg"),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ConfigValidationError(f"{name} must be a finite real number.")
        if camera_distance <= 1.0:
            raise ConfigValidationError("camera_distance must be greater than 1.0.")
        if not (10.0 <= fov_deg <= 150.0):
            raise ConfigValidationError("fov_deg must be between 10 and 150 degrees.")

        self._width = viewport_width
        self._height = viewport_height
        self._camera_distance = float(camera_distance)
        self._fov_deg = float(fov_deg)
        self._yaw_deg = 0.0
        self._pitch_deg = 0.0
        self._mvp = Matrix4x4.identity()
        self.set_angles(yaw_deg, pitch_deg)

    def set_angles(self, yaw_deg: float, pitch_deg: float) -> None:
        """Update camera yaw and pitch angles (degrees) and rebuild the projection matrix."""
        for val, name in ((yaw_deg, "yaw_deg"), (pitch_deg, "pitch_deg")):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ConfigValidationError(f"{name} must be a finite real number.")

        self._yaw_deg = float(yaw_deg)
        self._pitch_deg = float(pitch_deg)
        proj = Matrix4x4.perspective(
            math.radians(self._fov_deg),
            self._width / self._height,
            0.1,
            50.0,
        )
        view = Matrix4x4.translation(0.0, 0.0, -self._camera_distance)
        rot_x = Matrix4x4.rotation_x(math.radians(self._pitch_deg))
        rot_y = Matrix4x4.rotation_y(math.radians(self._yaw_deg))
        self._mvp = proj @ view @ rot_x @ rot_y

    def project(self, point: Vector3D) -> ProjectedPoint:
        """Project a single 3D world coordinate into 2D pixel space and normalized depth."""
        if not isinstance(point, Vector3D):
            raise ConfigValidationError("point must be a Vector3D instance.")
        ndc = self._mvp.transform_point(point)
        px = (ndc.x + 1.0) * 0.5 * self._width
        py = (1.0 - ndc.y) * 0.5 * self._height
        return ProjectedPoint(x=px, y=py, depth=ndc.z)

    def project_polyline(self, points: Sequence[Vector3D]) -> List[ProjectedPoint]:
        """Project an ordered sequence of 3D world points into 2D screen coordinates."""
        return [self.project(pt) for pt in points]
