"""A pinhole camera placed off the ice and aimed at a point on it.

World coordinates are the rink's (feet, z up). Image coordinates are pixels,
u to the right and v down, origin at the top-left corner. The camera has no
roll: the horizon is level in the image.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .rink import inside_rink

NEAR = 1e-3  # points closer than this along the view axis (ft) count as behind the camera


@dataclass(frozen=True)
class Camera:
    """Pinhole camera at `position` (x, y, z) looking at `target` (x, y) on the ice.

    Give the zoom as either `hfov_deg` (horizontal field of view) or
    `focal_px` (focal length in pixels); `focal_px` wins if both are set.
    """

    position: tuple[float, float, float]
    target: tuple[float, float]
    image_size: tuple[int, int] = (1920, 1080)
    hfov_deg: float = 45.0
    focal_px: float | None = None
    R: np.ndarray = field(init=False, repr=False, compare=False)
    K: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        x, y, z = map(float, self.position)
        if inside_rink(x, y):
            raise ValueError(f"camera at ({x}, {y}) is on the ice; put it outside the boards")
        if z <= 0:
            raise ValueError(f"camera height must be above the ice, got z={z}")

        c = np.array([x, y, z])
        t = np.array([float(self.target[0]), float(self.target[1]), 0.0])
        fwd = t - c
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        if np.linalg.norm(right) < 1e-9:
            raise ValueError("camera looks straight down; the target must be off to the side")
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        object.__setattr__(self, "R", np.vstack([right, down, fwd]))

        w, h = self.image_size
        f = self.focal_px if self.focal_px is not None else (w / 2) / np.tan(np.deg2rad(self.hfov_deg) / 2)
        object.__setattr__(self, "K", np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]))

    @property
    def center(self) -> np.ndarray:
        return np.asarray(self.position, float)

    @property
    def focal(self) -> float:
        return float(self.K[0, 0])

    def with_target(self, target, **changes) -> "Camera":
        """Same camera aimed somewhere else (and optionally re-zoomed): the pan/tilt/zoom hook for later steps."""
        return Camera(self.position, tuple(target), changes.get("image_size", self.image_size),
                      changes.get("hfov_deg", self.hfov_deg), changes.get("focal_px", self.focal_px))

    def to_camera(self, pts) -> np.ndarray:
        """World points (..., 3) to camera coordinates (..., 3): x right, y down, z = depth along the view axis."""
        return (np.asarray(pts, float) - self.center) @ self.R.T

    def project(self, pts) -> tuple[np.ndarray, np.ndarray]:
        """World points (..., 3) to pixels (..., 2) and depth (...). Pixels are NaN where depth <= NEAR."""
        pc = self.to_camera(pts)
        depth = pc[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = pc[..., :2] / depth[..., None] * self.focal + self.K[:2, 2]
        uv[depth <= NEAR] = np.nan
        return uv, depth

    def ray(self, uv) -> np.ndarray:
        """Unit world-space ray directions (..., 3) through pixels (..., 2)."""
        uv = np.asarray(uv, float)
        d = np.concatenate([(uv - self.K[:2, 2]) / self.focal, np.ones(uv.shape[:-1] + (1,))], axis=-1)
        d = d @ self.R
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def pixel_to_ice(self, uv, z: float = 0.0) -> np.ndarray:
        """Back-project pixels (..., 2) onto the plane at height z. Returns (..., 2) rink xy, NaN above the horizon."""
        d = self.ray(uv)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (z - self.center[2]) / d[..., 2]
        s = np.where(s > 0, s, np.nan)
        return self.center[:2] + s[..., None] * d[..., :2]

    def in_image(self, uv) -> np.ndarray:
        w, h = self.image_size
        uv = np.asarray(uv, float)
        return (uv[..., 0] >= 0) & (uv[..., 0] <= w) & (uv[..., 1] >= 0) & (uv[..., 1] <= h)

    def footprint(self, n_per_edge: int = 20, max_range: float = 400.0) -> np.ndarray:
        """Outline of the image on the ice, (N, 2). Edges above the horizon are cut off at `max_range` ft."""
        w, h = self.image_size
        s = np.linspace(0, 1, n_per_edge)
        edge = np.vstack([np.c_[s * w, np.zeros_like(s)], np.c_[np.full_like(s, w), s * h],
                          np.c_[(1 - s) * w, np.full_like(s, h)], np.c_[np.zeros_like(s), (1 - s) * h]])
        d = self.ray(edge)
        flat = d[:, :2] / np.linalg.norm(d[:, :2], axis=1, keepdims=True)
        xy = self.pixel_to_ice(edge)
        far = np.isnan(xy[:, 0]) | (np.linalg.norm(xy - self.center[:2], axis=1) > max_range)
        xy[far] = self.center[:2] + max_range * flat[far]
        return xy

    def project_polyline(self, pts) -> list[np.ndarray]:
        """Project a world polyline (N, 3), split where it passes behind the camera. Returns pixel segments."""
        pts = np.asarray(pts, float)
        dense = np.vstack([np.linspace(a, b, 8, endpoint=False) for a, b in zip(pts[:-1], pts[1:])] + [pts[-1:]])
        uv, depth = self.project(dense)
        ok = depth > NEAR
        segs, start = [], None
        for i, k in enumerate(np.append(ok, False)):
            if k and start is None:
                start = i
            elif not k and start is not None:
                if i - start >= 2:
                    segs.append(uv[start:i])
                start = None
        return segs
