"""Demo: film one frame of processed_ppt.csv and save the picture.

    python -m synthcam --row 120 --camera 0 -70 40 --out view.png
    python -m synthcam --shot-id 2023020001_154 --frame 30 --camera -60 -65 30 --target 70 0 --hfov 30
"""
from __future__ import annotations

import argparse

from . import Camera, Frame, film, read_frames
from .draw import draw


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="data/processed_ppt.csv")
    ap.add_argument("--row", type=int, default=0, help="row of the CSV to film (ignored with --shot-id)")
    ap.add_argument("--shot-id", help="clip to film, e.g. 2023020001_154")
    ap.add_argument("--frame", type=int, default=0, help="frame within --shot-id")
    ap.add_argument("--camera", type=float, nargs=3, default=[0.0, -70.0, 40.0], metavar=("X", "Y", "Z"),
                    help="camera position in rink feet; x, y must be off the ice (default: centre, 27.5 ft back, 40 ft up)")
    ap.add_argument("--target", type=float, nargs=2, metavar=("X", "Y"), help="point on the ice to aim at (default: the puck)")
    ap.add_argument("--hfov", type=float, default=45.0, help="horizontal field of view, degrees")
    ap.add_argument("--size", type=int, nargs=2, default=[1920, 1080], metavar=("W", "H"))
    ap.add_argument("--out", default="synthcam_view.png")
    a = ap.parse_args(argv)

    rows = read_frames(a.csv, shot_id=a.shot_id) if a.shot_id else read_frames(a.csv, rows=a.row)
    frame = Frame.from_row(rows.iloc[a.frame if a.shot_id else 0])
    target = a.target or frame.puck or (0.0, 0.0)
    cam = Camera(tuple(a.camera), tuple(target), tuple(a.size), a.hfov)
    view = film(frame, cam)

    print(view.to_frame().round(2).to_string(index=False))
    draw(view, a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
