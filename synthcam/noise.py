"""Noise layers applied to a filmed clip, in pixels, then projected back to the ice.

Only box jitter so far. Its defaults are hand-set guesses, not fitted values:
every parameter is a knob to tune against our own output later.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import Camera
from .film import Body, CameraView, film
from .scene import Frame

FRAME_SECONDS = 0.1  # processed_ppt time_stamp ticks are tenths of a second


@dataclass
class ClipView:
    """A filmed clip as arrays: frame t, player p. Players are keyed by slot; NaN where a slot is empty or behind the camera."""
    views: list[CameraView]
    slots: list[str]
    dt: np.ndarray          # (T,) seconds since the previous frame (first frame: FRAME_SECONDS)
    boxes: np.ndarray       # (T, P, 4) clean boxes, px
    foot_px: np.ndarray     # (T, P, 2) clean foot points, px
    rink_xy: np.ndarray     # (T, P, 2) clean rink positions, ft
    in_view: np.ndarray     # (T, P) at least part of the box is inside the image

    @property
    def box_height(self) -> np.ndarray:
        return self.boxes[..., 3] - self.boxes[..., 1]

    def to_ice(self, foot_px: np.ndarray) -> np.ndarray:
        """Project (T, P, 2) foot pixels back onto the ice through each frame's camera."""
        return np.stack([v.camera.pixel_to_ice(foot_px[t]) for t, v in enumerate(self.views)])


def film_clip(frames: list[Frame], cameras, body: Body = Body(), follow_puck: bool = False) -> ClipView:
    """Film every frame. `cameras` is one Camera for all frames, or a function frame -> Camera.

    With follow_puck, each frame's camera is re-aimed at that frame's puck; where a frame has no puck it keeps its own target.
    """
    def camera(f: Frame) -> Camera:
        cam = cameras(f) if callable(cameras) else cameras
        return cam.with_target(f.puck) if follow_puck and f.puck is not None else cam

    views = [film(f, camera(f), body) for f in frames]
    slots = sorted({p.slot for v in views for p in v.players})
    col = {s: i for i, s in enumerate(slots)}
    T, P = len(views), len(slots)
    boxes, foot, xy = np.full((T, P, 4), np.nan), np.full((T, P, 2), np.nan), np.full((T, P, 2), np.nan)
    in_view = np.zeros((T, P), bool)
    for t, v in enumerate(views):
        idx = [col[p.slot] for p in v.players]
        boxes[t, idx], foot[t, idx] = v.boxes, v.foot_px
        xy[t, idx] = [(p.x, p.y) for p in v.players]
        in_view[t, idx] = v.visible
    ts = np.array([f.time_stamp for f in frames], float)
    dt = np.r_[FRAME_SECONDS, np.diff(ts) * FRAME_SECONDS] if T else np.zeros(0)
    return ClipView(views, slots, dt, boxes, foot, xy, in_view)


def _unit_t(rng: np.random.Generator, df: float, shape) -> np.ndarray:
    """Student-t draws scaled to unit variance (heavy tails: occasional big misses)."""
    if not np.isfinite(df):
        return rng.standard_normal(shape)
    return rng.standard_t(df, shape) * np.sqrt((df - 2) / df)


@dataclass(frozen=True)
class BoxJitter:
    """Detector jitter on each box edge: correlated over time, in units of box height, heavier when the player moves fast.

    Per edge, a unit-variance AR(1) process  e_t = rho_t e_{t-1} + sqrt(1 - rho_t^2) n_t,  rho_t = exp(-dt / tau),
    with n_t Student-t(df). The edge moves by  sigma_t * box_height_t * e_t  pixels, where
    sigma_t = strength * sigma * (1 + blur_gain * speed_t) and speed_t is the foot point's image speed in box heights per second.
    """
    sigma: float = 0.03       # edge error sd at rest, as a share of box height (guess: ~3 px on a 100 px box)
    tau: float = 0.2          # s; how long an error persists (guess)
    df: float = 4.0           # Student-t degrees of freedom; inf = Gaussian (guess)
    blur_gain: float = 0.1    # extra sd per box height/s of image speed (guess: ~1.5x for a player crossing 5 box heights/s)
    strength: float = 1.0     # overall knob

    def offsets(self, clip: ClipView, rng: np.random.Generator) -> np.ndarray:
        """(T, P, 4) pixel offsets for x1, y1, x2, y2."""
        T, P = clip.boxes.shape[:2]
        h = clip.box_height
        step = np.linalg.norm(np.diff(clip.foot_px, axis=0, prepend=clip.foot_px[:1]), axis=-1)
        speed = np.nan_to_num(step / h / clip.dt[:, None])          # box heights per second
        sd = self.strength * self.sigma * (1 + self.blur_gain * speed) * h
        rho = np.exp(-clip.dt / self.tau)
        n = _unit_t(rng, self.df, (T, P, 4))
        e = np.zeros((T, P, 4))
        e[0] = n[0]
        for t in range(1, T):
            e[t] = rho[t] * e[t - 1] + np.sqrt(1 - rho[t] ** 2) * n[t]
        return e * sd[..., None]

    def apply(self, clip: ClipView, rng: np.random.Generator):
        """Noisy boxes (T, P, 4), noisy foot pixels (T, P, 2) and noisy rink positions (T, P, 2).

        The foot point moves with the bottom-centre of the box, so with zero jitter it lands exactly on the clean position.
        Players out of shot have no detection to jitter: their outputs are NaN.
        """
        off = self.offsets(clip, rng)
        off[~clip.in_view] = np.nan
        boxes = clip.boxes + off
        foot = clip.foot_px + np.stack([(off[..., 0] + off[..., 2]) / 2, off[..., 3]], axis=-1)
        return boxes, foot, clip.to_ice(foot)
