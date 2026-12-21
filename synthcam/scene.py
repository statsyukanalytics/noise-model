"""Read one frame of processed_ppt.csv into the players and puck on the ice."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SIDES = ("home", "away")
SLOTS = range(1, 7)


@dataclass(frozen=True)
class Player:
    slot: str               # e.g. "home_on_ice_3": stable within a frame, the key every later step uses
    tracking_id: float
    player_id: float
    team: str
    sweater: float
    position: str           # C, L, R, D or G
    x: float
    y: float


@dataclass(frozen=True)
class Frame:
    shot_id: str
    time_stamp: int
    players: tuple[Player, ...]
    puck: tuple[float, float] | None

    @classmethod
    def from_row(cls, row: pd.Series) -> "Frame":
        """One row of processed_ppt.csv. Empty slots (no player id or position) are skipped."""
        players = []
        for side in SIDES:
            for n in SLOTS:
                s = f"{side}_on_ice_{n}"
                x, y = row.get(f"{s}_x"), row.get(f"{s}_y")
                if pd.isna(row.get(f"{s}_id")) or pd.isna(x) or pd.isna(y):
                    continue
                players.append(Player(
                    slot=s,
                    tracking_id=row.get(f"{s}_tracking_id"),
                    player_id=row.get(f"{s}_id"),
                    team=str(row.get(f"{s}_team_abbr", side)),
                    sweater=row.get(f"{s}_sweater_number"),
                    position=str(row.get(f"{s}_pos", "")),
                    x=float(x), y=float(y),
                ))
        px, py = row.get("puck_x"), row.get("puck_y")
        puck = None if pd.isna(px) or pd.isna(py) else (float(px), float(py))
        return cls(str(row.get("shot_id", "")), int(row.get("time_stamp", 0)), tuple(players), puck)

    @classmethod
    def from_df(cls, df: pd.DataFrame) -> list["Frame"]:
        """One Frame per row of df, in row order (e.g. every row of one clip)."""
        return [cls.from_row(r) for _, r in df.iterrows()]

    def xy(self) -> np.ndarray:
        return np.array([[p.x, p.y] for p in self.players], float).reshape(-1, 2)


def read_frames(path: str, rows=None, shot_id: str | None = None, chunksize: int = 50_000) -> pd.DataFrame:
    """Load rows of processed_ppt.csv without reading all 1.7 GB.

    rows: row positions (ints) to load, read from the top of the file.
    shot_id: instead, every frame of that clip, scanning the file in chunks.
    """
    if shot_id is not None:
        hits = []
        for chunk in pd.read_csv(path, index_col=0, chunksize=chunksize, low_memory=False):
            hit = chunk[chunk["shot_id"] == shot_id]
            if len(hit):
                hits.append(hit)
            elif hits:  # the file is sorted by clip, so the clip has ended
                break
        if not hits:
            raise KeyError(f"shot_id {shot_id!r} not in {path}")
        return pd.concat(hits).sort_values("time_stamp")
    rows = sorted([rows] if isinstance(rows, int) else list(rows if rows is not None else [0]))
    df = pd.read_csv(path, index_col=0, nrows=rows[-1] + 1, low_memory=False)
    return df.iloc[rows]
