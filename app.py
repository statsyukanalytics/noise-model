"""Local demo: pick a goal, place a camera on the rink, and see what it films, with or without jitter.

    .venv/bin/streamlit run app.py
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.patches import Polygon
from streamlit_image_coordinates import streamlit_image_coordinates

from synthcam import Camera, Frame
from synthcam import rink
from synthcam.clips import build_cache, cache_ready, load_clip, load_goals
from synthcam.draw import draw_image, draw_rink
from synthcam.noise import BoxJitter, film_clip

HERE = Path(__file__).parent
CACHE = HERE / "data" / "cache"
CSV_CANDIDATES = [HERE / "data" / "processed_ppt.csv", HERE.parent / "motion_model" / "data" / "processed_ppt.csv"]
EXTENT = (-130.0, 130.0, -80.0, 80.0)   # rink feet shown in the clickable map
PX_PER_FT = 4
SEASONS = {20232024: "2023-24", 20242025: "2024-25", 20252026: "2025-26"}
SEASON_TYPES = {2: "Regular season", 3: "Playoffs"}
J0 = BoxJitter()
DEFAULTS = dict(cam_x=0.0, cam_y=-75.0, cam_z=40.0, aim_x=0.0, aim_y=0.0, follow_puck=True, hfov=45.0,
                click_mode="Camera position",
                jitter_on=True, j_strength=1.0, j_seed=0, j_sigma=J0.sigma, j_tau=J0.tau, j_df=J0.df,
                j_blur=J0.blur_gain, magnify=1)

st.set_page_config(page_title="synthcam", layout="wide")


# ---------- state: clicks land here first, then are applied before the widgets exist ----------
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
if "_pending" in st.session_state:
    st.session_state.update(st.session_state.pop("_pending"))


# ---------- data ----------
if not cache_ready(CACHE):
    st.title("synthcam")
    csv = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv is None:
        st.error(f"No processed_ppt.csv found. Put it at {CSV_CANDIDATES[0]}.")
        st.stop()
    st.info(f"First run: building a goal cache from {csv} (a few minutes, once).")
    if st.button("Build cache"):
        bar = st.progress(0.0, "reading…")
        build_cache(csv, CACHE, progress=lambda n: bar.progress(min(n / 1.66e6, 1.0), f"{n:,} rows"))
        st.rerun()
    st.stop()


@st.cache_data
def goals():
    return load_goals(CACHE)


@st.cache_data(max_entries=32)
def clip(game_id: int, ev_id: int):
    return load_clip(CACHE, game_id, ev_id)


@st.cache_data(max_entries=8, show_spinner=False)
def filmed(game_id: int, ev_id: int, cam: tuple, aim: tuple, follow: bool):
    """The whole clip through the camera. cam = (x, y, z, hfov); aim is used when not following the puck."""
    frames = [Frame.from_row(r) for _, r in clip(game_id, ev_id).iterrows()]
    x, y, z, hfov = cam

    def camera(f: Frame) -> Camera:
        target = f.puck if (follow and f.puck is not None) else aim
        return Camera((x, y, z), target, (1920, 1080), hfov)

    return film_clip(frames, camera)


@st.cache_data(max_entries=8, show_spinner=False)
def jittered(game_id: int, ev_id: int, cam: tuple, aim: tuple, follow: bool, params: tuple, seed: int):
    """Noisy boxes, feet and rink positions for the whole clip (each (T, P, ...), players in clip.slots order)."""
    jitter = BoxJitter(*params)
    return jitter.apply(filmed(game_id, ev_id, cam, aim, follow), np.random.default_rng([seed, game_id, ev_id]))


def goal_label(g) -> str:
    m, s = divmod(int(g.seconds), 60)
    return f"{g.away} @ {g.home} · game {int(g.game_id) % 100000} · P{int(g.period)} {m}:{s:02d} · {g.scoring_team} goal (xG {g.xG:.2f})"


# ---------- sidebar ----------
G = goals()
with st.sidebar:
    st.header("Goal")
    seasons = [s for s in SEASONS if s in set(G.season)]
    season = st.selectbox("Season", seasons, index=len(seasons) - 1, format_func=SEASONS.get)
    types = sorted(set(G.loc[G.season == season, "season_type"]))
    stype = st.radio("Games", types, format_func=lambda t: SEASON_TYPES.get(t, str(t)), horizontal=True)
    pool = G[(G.season == season) & (G.season_type == stype)]
    teams = ["All teams"] + sorted(set(pool.scoring_team.dropna()))
    team = st.selectbox("Scoring team", teams)
    if team != "All teams":
        pool = pool[pool.scoring_team == team]
    pool = pool.sort_values(["game_id", "period", "seconds"])
    if pool.empty:
        st.warning("No goals match.")
        st.stop()
    shot = st.selectbox(f"Goal ({len(pool):,})", pool.shot_id.tolist(),
                        format_func=lambda sid: goal_label(pool.set_index("shot_id").loc[sid]))
    g = pool.set_index("shot_id").loc[shot]
    n = len(clip(int(g.game_id), int(g.ev_id)))
    if st.session_state.get("_shot") != shot:
        st.session_state["_shot"] = shot
        st.session_state["frame"] = n - 1
    st.session_state["frame"] = min(st.session_state.get("frame", n - 1), n - 1)
    st.slider("Frame", 0, n - 1, key="frame")
    c1, c2 = st.columns([1, 1])
    play = c1.button("▶ Play clip", width="stretch")
    step = c2.selectbox("Every n-th frame", [1, 2, 3, 5], index=1, label_visibility="collapsed")

    st.header("Camera")
    st.radio("Clicking the rink sets", ["Camera position", "Aim point"], key="click_mode", horizontal=True)
    a, b = st.columns(2)
    a.number_input("Camera x (ft)", -EXTENT[1], EXTENT[1], step=5.0, key="cam_x")
    b.number_input("Camera y (ft)", EXTENT[2], EXTENT[3], step=5.0, key="cam_y")
    st.slider("Camera height (ft)", 5.0, 150.0, step=1.0, key="cam_z")
    st.slider("Horizontal field of view (°)", 8.0, 100.0, step=1.0, key="hfov")
    st.checkbox("Aim follows the puck", key="follow_puck")
    a, b = st.columns(2)
    a.number_input("Aim x (ft)", -100.0, 100.0, step=5.0, key="aim_x", disabled=st.session_state.follow_puck)
    b.number_input("Aim y (ft)", -42.5, 42.5, step=5.0, key="aim_y", disabled=st.session_state.follow_puck)

    st.header("Noise")
    st.toggle("Box jitter", key="jitter_on")
    off = not st.session_state.jitter_on
    st.slider("Strength", 0.0, 5.0, step=0.25, key="j_strength", disabled=off)
    st.number_input("Random seed", 0, 10_000, step=1, key="j_seed", disabled=off)
    with st.expander("Jitter settings"):
        st.slider("Edge error at rest (share of box height)", 0.0, 0.2, step=0.005, key="j_sigma", disabled=off)
        st.slider("How long an error lasts (s)", 0.05, 2.0, step=0.05, key="j_tau", disabled=off)
        st.slider("Tail heaviness (lower = more big misses)", 2.5, 30.0, step=0.5, key="j_df", disabled=off)
        st.slider("Extra error per box height/s of motion", 0.0, 0.5, step=0.01, key="j_blur", disabled=off)
    st.select_slider("Magnify errors on the rink map", [1, 2, 5, 10, 20], key="magnify", disabled=off)


# ---------- drawing ----------
def to_rgb(fig) -> np.ndarray:
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def rink_image(view, noisy_xy=None, magnify: float = 1.0) -> np.ndarray:
    """Top-down rink. noisy_xy: (players in view order, 2) jittered positions, drawn as red lines from the true spot."""
    w, h = (EXTENT[1] - EXTENT[0]) * PX_PER_FT, (EXTENT[3] - EXTENT[2]) * PX_PER_FT
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#c9ced6")
    ax.add_patch(Polygon(rink.boards_outline()[:, :2], closed=True, color="white", zorder=-1))
    draw_rink(view, ax, title="", extent=EXTENT)
    if noisy_xy is not None:
        for p, q in zip(view.players, noisy_xy):
            if np.isfinite(q).all():
                end = np.array([p.x, p.y]) + magnify * (q - [p.x, p.y])
                ax.plot([p.x, end[0]], [p.y, end[1]], "-", color="#d62728", lw=1.5, zorder=5)
                ax.plot(*end, "x", color="#d62728", ms=6, mew=1.5, zorder=6)
    ax.set_aspect("auto")  # the figure already has the extent's shape, so pixels map linearly to feet
    ax.set_xticks([])
    ax.set_yticks([])
    return to_rgb(fig)


def camera_image(view, boxes=None, foot_px=None) -> np.ndarray:
    fig = plt.figure(figsize=(9.6, 5.4), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    draw_image(view, ax, boxes=boxes, foot_px=foot_px)
    ax.set_title("")
    return to_rgb(fig)


def click_to_rink(c) -> tuple[float, float]:
    x = EXTENT[0] + c["x"] / c["width"] * (EXTENT[1] - EXTENT[0])
    y = EXTENT[3] - c["y"] / c["height"] * (EXTENT[3] - EXTENT[2])
    return round(x, 1), round(y, 1)


# ---------- main ----------
s = st.session_state
key = (int(g.game_id), int(g.ev_id), (s.cam_x, s.cam_y, s.cam_z, s.hfov), (s.aim_x, s.aim_y), s.follow_puck)
try:
    C = filmed(*key)
except ValueError as e:
    st.error(str(e))
    st.stop()
noise = jittered(*key, (s.j_sigma, s.j_tau, s.j_df, s.j_blur, s.j_strength), s.j_seed) if s.jitter_on else None

st.markdown(f"**{goal_label(g)}**")
left, right = st.columns([1, 1.15])
with left:
    rink_slot = st.empty()
with right:
    cam_slot = st.empty()


def noisy_for(i: int, view):
    """This frame's noisy boxes, feet and rink positions, in the view's player order."""
    if noise is None:
        return None, None, None
    idx = [C.slots.index(p.slot) for p in view.players]
    return tuple(a[i, idx] for a in noise)


def show(i: int, clickable: bool):
    view = C.views[i]
    boxes, feet, xy = noisy_for(i, view)
    cam_slot.image(camera_image(view, boxes, feet), width="stretch")
    img = rink_image(view, xy, s.magnify)
    if not clickable:
        rink_slot.image(img, width="stretch")
        return None
    with rink_slot:
        return view, xy, streamlit_image_coordinates(img, key="rink", use_column_width="always",
                                                     image_format="JPEG", jpeg_quality=90)


if play:
    start = 0 if s.frame >= n - 1 else s.frame
    for i in range(start, n, step):
        t0 = time.time()
        show(i, clickable=False)
        time.sleep(max(0.0, 0.1 * step - (time.time() - t0)))
    s["_pending"] = {"frame": n - 1}
    st.rerun()

view, xy, click = show(s.frame, clickable=True)
if click and click.get("unix_time") != s.get("_last_click"):
    s["_last_click"] = click.get("unix_time")
    x, y = click_to_rink(click)
    if s.click_mode == "Camera position":
        if rink.inside_rink(x, y):
            st.toast("The camera has to be off the ice: click in the grey area.")
        else:
            s["_pending"] = {"cam_x": x, "cam_y": y}
            st.rerun()
    else:
        if rink.inside_rink(x, y):
            s["_pending"] = {"aim_x": x, "aim_y": y, "follow_puck": False}
            st.rerun()
        else:
            st.toast("Aim at a point on the ice.")

with st.expander("Per-player numbers"):
    table = view.to_frame()
    if xy is not None:
        table["noisy_x"], table["noisy_y"] = xy[:, 0], xy[:, 1]
        table["error_ft"] = np.linalg.norm(xy - table[["rink_x", "rink_y"]].to_numpy(), axis=1)
    st.dataframe(table.round(2), width="stretch", hide_index=True)
