"""Synthetic cameras over clean NHL tracking data (Plans/CV/cv-synthetic-camera-noise).

    from synthcam import Camera, Frame, film, read_frames
    row = read_frames("data/processed_ppt.csv", rows=0).iloc[0]
    view = film(Frame.from_row(row), Camera(position=(0, -70, 40), target=(row.puck_x, row.puck_y)))
    view.to_frame()
"""
from .camera import Camera
from .film import Body, CameraView, film
from .scene import Frame, Player, read_frames

__all__ = ["Body", "Camera", "CameraView", "Frame", "Player", "film", "read_frames"]
