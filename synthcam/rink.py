"""NHL rink geometry in the coordinates of processed_ppt.csv.

Feet, centre ice at the origin, x along the length (goal lines at x = ±89),
y across the width, z up from the ice.
"""
from __future__ import annotations

import numpy as np

HALF_LENGTH = 100.0
HALF_WIDTH = 42.5
CORNER_RADIUS = 28.0
BOARD_HEIGHT = 3.5

GOAL_LINE_X = 89.0
BLUE_LINE_X = 25.0
FACEOFF_RADIUS = 15.0
END_DOT_X, END_DOT_Y = 69.0, 22.0
CREASE_RADIUS = 6.0
NET_HALF_WIDTH, NET_HEIGHT, NET_DEPTH = 3.0, 4.0, 3.33


def inside_rink(x, y) -> np.ndarray:
    """True where (x, y) is on the ice, inside the boards and their rounded corners."""
    ax, ay = np.abs(np.asarray(x, float)), np.abs(np.asarray(y, float))
    in_box = (ax <= HALF_LENGTH) & (ay <= HALF_WIDTH)
    cx, cy = HALF_LENGTH - CORNER_RADIUS, HALF_WIDTH - CORNER_RADIUS
    in_corner_zone = (ax > cx) & (ay > cy)
    in_corner_arc = (ax - cx) ** 2 + (ay - cy) ** 2 <= CORNER_RADIUS ** 2
    return in_box & (~in_corner_zone | in_corner_arc)


def boards_outline(n_per_corner: int = 24, z: float = 0.0) -> np.ndarray:
    """Closed outline of the boards as an (N, 3) array."""
    cx, cy = HALF_LENGTH - CORNER_RADIUS, HALF_WIDTH - CORNER_RADIUS
    pts = []
    for sx, sy, a0 in [(1, 1, 0.0), (-1, 1, 90.0), (-1, -1, 180.0), (1, -1, 270.0)]:
        a = np.deg2rad(np.linspace(a0, a0 + 90.0, n_per_corner))
        pts.append(np.c_[sx * cx + CORNER_RADIUS * np.cos(a), sy * cy + CORNER_RADIUS * np.sin(a)])
    xy = np.vstack(pts + [pts[0][:1]])
    return np.c_[xy, np.full(len(xy), z)]


def _circle(x0, y0, r, a0=0.0, a1=360.0, n=48):
    a = np.deg2rad(np.linspace(a0, a1, n))
    return np.c_[x0 + r * np.cos(a), y0 + r * np.sin(a), np.zeros(n)]


def _line_across(x, n=24):
    """Line across the ice at x, clipped to the boards."""
    y = np.linspace(-HALF_WIDTH, HALF_WIDTH, n)
    keep = inside_rink(np.full(n, x), y)
    return np.c_[np.full(keep.sum(), x), y[keep], np.zeros(keep.sum())]


def markings() -> list[tuple[str, np.ndarray]]:
    """Rink lines as (kind, (N, 3) polyline) pairs. kind is the colour family: boards, red, blue, net."""
    out: list[tuple[str, np.ndarray]] = [
        ("boards", boards_outline(z=0.0)),
        ("boards", boards_outline(z=BOARD_HEIGHT)),
        ("red", _line_across(0.0)),
        ("blue", _circle(0.0, 0.0, FACEOFF_RADIUS)),
    ]
    for s in (-1, 1):
        out.append(("blue", _line_across(s * BLUE_LINE_X)))
        out.append(("red", _line_across(s * GOAL_LINE_X)))
        for dy in (-END_DOT_Y, END_DOT_Y):
            out.append(("red", _circle(s * END_DOT_X, dy, FACEOFF_RADIUS)))
        a0 = 90.0 if s > 0 else -90.0
        out.append(("blue", _circle(s * GOAL_LINE_X, 0.0, CREASE_RADIUS, a0, a0 + 180.0, 24)))
        gx, bx = s * GOAL_LINE_X, s * (GOAL_LINE_X + NET_DEPTH)
        out.append(("net", np.array([
            [gx, -NET_HALF_WIDTH, 0], [gx, -NET_HALF_WIDTH, NET_HEIGHT],
            [gx, NET_HALF_WIDTH, NET_HEIGHT], [gx, NET_HALF_WIDTH, 0],
            [bx, NET_HALF_WIDTH, 0], [bx, -NET_HALF_WIDTH, 0], [gx, -NET_HALF_WIDTH, 0],
        ], float)))
    return out
