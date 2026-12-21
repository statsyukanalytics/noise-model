import marimo

__generated_with = "0.17.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    from synthcam import Camera, Frame, read_frames
    from synthcam.noise import BoxJitter, film_clip
    return BoxJitter, Camera, Frame, film_clip, np, pd


@app.cell
def _(pd):
    game = 2025020341

    goals = pd.read_parquet("data/cache/goals.parquet")
    goals = goals[goals["game_id"]==game]
    goals
    return (game,)


@app.cell
def _(Frame, game, pd):
    ev_id = 393
    frames = pd.read_parquet("data/cache/frames.parquet")
    frames = frames[(frames["game_id"]==game) & (frames["ev_id"]==ev_id)]
    frames = [Frame.from_row(r) for _, r in frames.iterrows()]
    return (frames,)


@app.cell
def _(BoxJitter, Camera, film_clip, frames, np):
    cam  = Camera(position=(0, -43.5, 6), target=(0, 0), hfov_deg=45)
    clip = film_clip(frames, cam, follow_puck=True)
    true_rink_xy = clip.rink_xy.copy()  # (T, P, 2) clean rink positions, ft
    boxes, foot_px, jittered_rink_xy = BoxJitter().apply(clip, np.random.default_rng(0))
    return


if __name__ == "__main__":
    app.run()
