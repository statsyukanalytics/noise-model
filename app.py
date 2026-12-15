"""Local demo: pick a goal, place a camera on the rink, and see what it films.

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

from synthcam import Camera, Frame, film
from synthcam import rink
from synthcam.clips import build_cache, cache_ready, load_clip, load_goals
from synthcam.draw import draw_image, draw_rink

HERE = Path(__file__).parent
CACHE = HERE / "data" / "cache"
CSV_CANDIDATES = [HERE / "data" / "processed_ppt.csv", HERE.parent / "motion_model" / "data" / "processed_ppt.csv"]
EXTENT = (-130.0, 130.0, -80.0, 80.0)   # rink feet shown in the clickable map
PX_PER_FT = 4
SEASONS = {20232024: "2023-24", 20242025: "2024-25", 20252026: "2025-26"}
SEASON_TYPES = {2: "Regular season", 3: "Playoffs"}
DEFAULTS = dict(cam_x=0.0, cam_y=-75.0, cam_z=40.0, aim_x=0.0, aim_y=0.0, follow_puck=True, hfov=45.0,
                click_mode="Camera position")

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
    rows = clip(int(g.game_id), int(g.ev_id))
    n = len(rows)
    if st.session_state.get("_shot") != shot:
        st.session_state["_shot"] = shot
        st.session_state["frame"] = n - 1
    st.session_state["frame"] = min(st.session_state.get("frame", n - 1), n - 1)
    st.slider("Frame (0.1 s each; last = puck in net)", 0, n - 1, key="frame")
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


# ---------- drawing ----------
def to_rgb(fig) -> np.ndarray:
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def make_camera(frame: Frame) -> Camera:
    s = st.session_state
    aim = frame.puck if (s.follow_puck and frame.puck is not None) else (s.aim_x, s.aim_y)
    return Camera((s.cam_x, s.cam_y, s.cam_z), aim, (1920, 1080), s.hfov)


def rink_image(view) -> np.ndarray:
    w, h = (EXTENT[1] - EXTENT[0]) * PX_PER_FT, (EXTENT[3] - EXTENT[2]) * PX_PER_FT
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#c9ced6")
    ax.add_patch(Polygon(rink.boards_outline()[:, :2], closed=True, color="white", zorder=-1))
    draw_rink(view, ax, title="", extent=EXTENT)
    ax.set_aspect("auto")  # the figure already has the extent's shape, so pixels map linearly to feet
    ax.set_xticks([])
    ax.set_yticks([])
    return to_rgb(fig)


def camera_image(view) -> np.ndarray:
    fig = plt.figure(figsize=(9.6, 5.4), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    draw_image(view, ax)
    ax.set_title("")
    return to_rgb(fig)


def click_to_rink(c) -> tuple[float, float]:
    x = EXTENT[0] + c["x"] / c["width"] * (EXTENT[1] - EXTENT[0])
    y = EXTENT[3] - c["y"] / c["height"] * (EXTENT[3] - EXTENT[2])
    return round(x, 1), round(y, 1)


# ---------- main ----------
st.markdown(f"**{goal_label(g)}** · every clip is flipped so the scoring team attacks the right-hand net")
left, right = st.columns([1, 1.15])
with left:
    st.caption("Rink: click to place the camera or the aim point (grey = off the ice). "
               "Black-edged dots are in shot; the purple patch is the ice the camera sees.")
    rink_slot = st.empty()
with right:
    st.caption("What the camera sees: one box per player (dashed = more than 30% hidden), dot = foot point")
    cam_slot = st.empty()
    info_slot = st.empty()


def show(i: int, clickable: bool):
    frame = Frame.from_row(rows.iloc[i])
    try:
        view = film(frame, make_camera(frame))
    except ValueError as e:
        cam_slot.error(str(e))
        return None
    cam_slot.image(camera_image(view), width="stretch")
    in_shot = int(view.visible.sum())
    hidden = int((view.visible & (view.occluded_frac > 0.3)).sum())
    info_slot.caption(f"Frame {i + 1}/{n} · {in_shot}/{len(view.players)} players in shot · "
                      f"{hidden} more than 30% hidden · camera {view.camera.position[2]:.0f} ft up")
    img = rink_image(view)
    if not clickable:
        rink_slot.image(img, width="stretch")
        return None
    with rink_slot:
        return view, streamlit_image_coordinates(img, key="rink", use_column_width="always",
                                                 image_format="JPEG", jpeg_quality=90)


if play:
    start = 0 if st.session_state.frame >= n - 1 else st.session_state.frame
    for i in range(start, n, step):
        t0 = time.time()
        show(i, clickable=False)
        time.sleep(max(0.0, 0.1 * step - (time.time() - t0)))
    st.session_state["_pending"] = {"frame": n - 1}
    st.rerun()

out = show(st.session_state.frame, clickable=True)
if out is not None:
    view, click = out
    if click and click.get("unix_time") != st.session_state.get("_last_click"):
        st.session_state["_last_click"] = click.get("unix_time")
        x, y = click_to_rink(click)
        if st.session_state.click_mode == "Camera position":
            if rink.inside_rink(x, y):
                st.toast("The camera has to be off the ice: click in the grey area.")
            else:
                st.session_state["_pending"] = {"cam_x": x, "cam_y": y}
                st.rerun()
        else:
            if rink.inside_rink(x, y):
                st.session_state["_pending"] = {"aim_x": x, "aim_y": y, "follow_puck": False}
                st.rerun()
            else:
                st.toast("Aim at a point on the ice.")

    with st.expander("Per-player numbers"):
        st.dataframe(view.to_frame().round(2), width="stretch", hide_index=True)
