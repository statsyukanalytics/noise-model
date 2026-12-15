# noise-model
 Repo to generate realistic noise and apply it to ground truth data. BAsed on tracker data so it takes in a camera position, and projects the rink-psoition sensor data into pixel space, then adds typical noise, and then reprojects onto the rink.

## synthcam

Step 1 of that: place a camera off the ice (x, y outside the boards, z up), aim it at a point on the rink, and see one frame of `processed_ppt.csv` the way a tracker would. Each player is a 6 ft × 2 ft cylinder, and for each one you get a box, foot point, depth, how much of the box is in view and how much is hidden behind nearer players. `Camera.pixel_to_ice` projects pixels back onto the rink for the noise step.

```python
from synthcam import Camera, Frame, film, read_frames
row  = read_frames("data/processed_ppt.csv", rows=30).iloc[0]
cam  = Camera(position=(0, -70, 40), target=(row.puck_x, row.puck_y), hfov_deg=45)
view = film(Frame.from_row(row), cam)
view.to_frame()   # one row per player
```

Demo (saves the camera view next to a top-down rink):

```bash
pip install -r requirements.txt
python -m synthcam --csv data/processed_ppt.csv --row 30 --camera 0 -70 40 --out view.png
```

`data/` isn't tracked: put `processed_ppt.csv` there or pass `--csv`.

## Demo app (local only)

Pick any goal from 2023-24 to 2025-26, click the rink to place the camera (off the ice) or its aim point, set its height and zoom, and see what it films next to the top-down rink. ▶ Play runs the clip with the camera following the puck.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

The first run converts `processed_ppt.csv` (from `data/`, or `../motion_model/data/`) into `data/cache/` (about 3 minutes, once) so each goal loads instantly.
