"""Film a frame: what a tracker looking through a camera would see, before any noise.

Each player is an upright cylinder standing on their rink position. Its
projection gives a box per player, the foot point the tracker would project
back to the ice, a depth, how much of the box falls inside the image and how
much is hidden behind nearer players' boxes. That is step 2 of the
synthetic-camera-noise plan; the noise layers (step 4) take a CameraView,
perturb its boxes and project them back with Camera.pixel_to_ice.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .camera import NEAR, Camera
from .scene import Frame, Player


@dataclass(frozen=True)
class Body:
    """Shape every player is drawn as."""
    height: float = 6.0     # ft
    radius: float = 1.0     # ft (2 ft wide)
    n_around: int = 16      # points sampled around each end of the cylinder


@dataclass(frozen=True)
class CameraView:
    """One frame as seen by one camera. Row i of every array is players[i]."""
    camera: Camera
    frame: Frame
    players: tuple[Player, ...]
    boxes: np.ndarray           # (N, 4) x1, y1, x2, y2 px, full (unclipped) box; NaN if behind the camera
    foot_px: np.ndarray         # (N, 2) projected base centre of the cylinder
    depth: np.ndarray           # (N,) ft along the view axis to the player's centre
    distance: np.ndarray        # (N,) ft from the camera to the player's rink position, along the ice
    in_view_frac: np.ndarray    # (N,) share of the box inside the image (0 = out of shot)
    occluded_frac: np.ndarray   # (N,) share of the box covered by nearer players' boxes
    occluded_bottom_frac: np.ndarray  # (N,) same, for the bottom quarter of the box (skates)
    occluders: tuple[tuple[str, ...], ...]  # slots of the nearer players overlapping each box
    puck_px: np.ndarray | None  # (2,) puck on the ice, or None

    @property
    def visible(self) -> np.ndarray:
        """Players at least partly in shot. Misses are out of scope, so later steps use every player regardless."""
        return self.in_view_frac > 0

    def to_frame(self) -> pd.DataFrame:
        """One row per player, for the rest of the pipeline or for inspection."""
        return pd.DataFrame({
            "slot": [p.slot for p in self.players],
            "team": [p.team for p in self.players],
            "position": [p.position for p in self.players],
            "rink_x": [p.x for p in self.players],
            "rink_y": [p.y for p in self.players],
            "x1": self.boxes[:, 0], "y1": self.boxes[:, 1], "x2": self.boxes[:, 2], "y2": self.boxes[:, 3],
            "foot_u": self.foot_px[:, 0], "foot_v": self.foot_px[:, 1],
            "depth": self.depth, "distance": self.distance,
            "in_view_frac": self.in_view_frac,
            "occluded_frac": self.occluded_frac,
            "occluded_bottom_frac": self.occluded_bottom_frac,
            "occluders": [",".join(o) for o in self.occluders],
        })


def cylinder_points(xy: np.ndarray, body: Body) -> np.ndarray:
    """(N, 2) rink positions to (N, 2 * n_around, 3) points on each player's cylinder rim, bottom then top."""
    a = np.linspace(0, 2 * np.pi, body.n_around, endpoint=False)
    ring = np.c_[body.radius * np.cos(a), body.radius * np.sin(a)]
    rims = []
    for z in (0.0, body.height):
        p = xy[:, None, :] + ring[None]
        rims.append(np.concatenate([p, np.full(p.shape[:2] + (1,), z)], axis=-1))
    return np.concatenate(rims, axis=1)


def _covered_frac(box: np.ndarray, covers: np.ndarray, v_from: float = 0.0, grid=(24, 48)) -> float:
    """Share of `box` (rows v_from..1 of its height) lying inside any of `covers` (K, 4)."""
    if len(covers) == 0:
        return 0.0
    x1, y1, x2, y2 = box
    gu = x1 + (np.arange(grid[0]) + 0.5) / grid[0] * (x2 - x1)
    gv = y1 + (v_from + (np.arange(grid[1]) + 0.5) / grid[1] * (1 - v_from)) * (y2 - y1)
    u, v = np.meshgrid(gu, gv)
    u, v = u.ravel()[:, None], v.ravel()[:, None]
    inside = (u >= covers[:, 0]) & (u <= covers[:, 2]) & (v >= covers[:, 1]) & (v <= covers[:, 3])
    return float(inside.any(axis=1).mean())


def film(frame: Frame, camera: Camera, body: Body = Body()) -> CameraView:
    """Project every player in `frame` through `camera`."""
    players = frame.players
    xy = frame.xy()
    n = len(players)

    uv, d = camera.project(cylinder_points(xy, body))
    behind = (d <= NEAR).any(axis=1)
    with warnings.catch_warnings():  # players behind the camera have no pixels: all-NaN rows, masked just below
        warnings.simplefilter("ignore", RuntimeWarning)
        boxes = np.c_[np.nanmin(uv[..., 0], 1), np.nanmin(uv[..., 1], 1),
                      np.nanmax(uv[..., 0], 1), np.nanmax(uv[..., 1], 1)] if n else np.zeros((0, 4))
    boxes[behind] = np.nan

    base = np.c_[xy, np.zeros(n)]
    foot_px, _ = camera.project(base)
    _, depth = camera.project(base + [0.0, 0.0, body.height / 2])
    distance = np.linalg.norm(xy - camera.center[:2], axis=1)

    w, h = camera.image_size
    with np.errstate(invalid="ignore"):
        iw = np.clip(np.minimum(boxes[:, 2], w) - np.maximum(boxes[:, 0], 0), 0, None)
        ih = np.clip(np.minimum(boxes[:, 3], h) - np.maximum(boxes[:, 1], 0), 0, None)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        in_view = np.nan_to_num(iw * ih / area)

    occ, occ_bottom, occluders = np.zeros(n), np.zeros(n), []
    for i in range(n):
        if behind[i]:
            occluders.append(())
            continue
        b = boxes[i]
        nearer = (depth < depth[i]) & ~behind
        overlap = nearer & (boxes[:, 0] < b[2]) & (boxes[:, 2] > b[0]) & (boxes[:, 1] < b[3]) & (boxes[:, 3] > b[1])
        overlap[i] = False
        occ[i] = _covered_frac(b, boxes[overlap])
        occ_bottom[i] = _covered_frac(b, boxes[overlap], v_from=0.75)
        occluders.append(tuple(players[j].slot for j in np.flatnonzero(overlap)))

    puck_px = None
    if frame.puck is not None:
        puck_px = camera.project(np.array([*frame.puck, 0.0]))[0]

    return CameraView(camera, frame, players, boxes, foot_px, depth, distance,
                      in_view, occ, occ_bottom, tuple(occluders), puck_px)
