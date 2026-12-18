"""Matplotlib drawing for a CameraView: the camera's image and a top-down rink."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

from . import rink
from .film import CameraView

LINE_COLOURS = {"boards": "#555555", "red": "#d62728", "blue": "#1f5fbf", "net": "#d62728"}
TEAM_COLOURS = ("#ff7f0e", "#2ca02c")


def team_colours(view: CameraView) -> dict[str, str]:
    teams = sorted({p.team for p in view.players})
    return {t: TEAM_COLOURS[i % len(TEAM_COLOURS)] for i, t in enumerate(teams)}


def draw_image(view: CameraView, ax=None, boxes=None, foot_px=None, title: str | None = None):
    """What the camera sees.

    `boxes` and `foot_px` override the clean ones, e.g. with noisy ones; the clean box is then drawn
    underneath as a thin grey outline for comparison.
    """
    ax = ax or plt.gca()
    cam = view.camera
    w, h = cam.image_size
    noisy = boxes is not None
    boxes = view.boxes if boxes is None else boxes
    foot_px = view.foot_px if foot_px is None else foot_px
    ax.add_patch(Rectangle((0, 0), w, h, color="#eef3f7", zorder=0))
    for kind, pts in rink.markings():
        for seg in cam.project_polyline(pts):
            ax.plot(seg[:, 0], seg[:, 1], color=LINE_COLOURS[kind], lw=1.2, zorder=1)

    colours = team_colours(view)
    order = np.argsort(-view.depth)  # far players first so near ones are drawn on top
    for i in order:
        if not view.visible[i]:
            continue
        p, (x1, y1, x2, y2) = view.players[i], boxes[i]
        c = colours[p.team]
        if noisy:
            cx1, cy1, cx2, cy2 = view.boxes[i]
            ax.add_patch(Rectangle((cx1, cy1), cx2 - cx1, cy2 - cy1, fill=False, edgecolor="#777777",
                                   lw=0.8, zorder=2.5))
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, facecolor=c, alpha=0.25, zorder=2))
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=c, lw=1.5, zorder=3,
                               linestyle="--" if view.occluded_frac[i] > 0.3 else "-"))
        ax.plot(*foot_px[i], "o", color=c, ms=3, zorder=4)
        label = f"{p.sweater:.0f}" if p.sweater == p.sweater else p.position
        ax.text(x1, y1, label, fontsize=7, color=c, va="bottom", zorder=5, clip_on=True)
    if view.puck_px is not None and cam.in_image(view.puck_px):
        ax.plot(*view.puck_px, "ko", ms=4, zorder=6)

    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title or "camera view")
    return ax


def draw_rink(view: CameraView, ax=None, title: str | None = None, extent=None):
    """Top-down rink with the players, the camera and the patch of ice it sees.

    extent: (xmin, xmax, ymin, ymax) in rink feet to show; default fits the rink and the camera.
    """
    ax = ax or plt.gca()
    cam = view.camera
    for kind, pts in rink.markings():
        if kind != "net" and not np.allclose(pts[:, 2], rink.BOARD_HEIGHT):
            ax.plot(pts[:, 0], pts[:, 1], color=LINE_COLOURS[kind], lw=1)
    ax.add_patch(Polygon(cam.footprint(), closed=True, color="#9467bd", alpha=0.15, zorder=0))

    colours = team_colours(view)
    for i, p in enumerate(view.players):
        ax.plot(p.x, p.y, "o", color=colours[p.team], ms=7,
                markeredgecolor="k" if view.visible[i] else "none")
    if view.frame.puck is not None:
        ax.plot(*view.frame.puck, "ko", ms=4)
    cx, cy, cz = cam.position
    ax.plot(cx, cy, "s", color="#9467bd", ms=9)
    ax.plot([cx, cam.target[0]], [cy, cam.target[1]], ":", color="#9467bd")
    ax.plot(*cam.target, "x", color="#9467bd")

    if extent is None:
        xs = [-rink.HALF_LENGTH, rink.HALF_LENGTH, cx]
        ys = [-rink.HALF_WIDTH, rink.HALF_WIDTH, cy]
        extent = (min(xs) - 10, max(xs) + 10, min(ys) - 10, max(ys) + 10)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    if title != "":
        ax.set_title(title or "rink (shaded: what the camera sees)")
    return ax


def draw(view: CameraView, path: str | None = None):
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [1.15, 1]})
    f = view.frame
    draw_image(view, a, title=f"{f.shot_id} @ {f.time_stamp}: camera view (dashed = >30% hidden)")
    draw_rink(view, b)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig
