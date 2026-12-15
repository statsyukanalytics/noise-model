"""Goal clips from processed_ppt.csv, cached as parquet so one clip loads in a blink.

build_cache() reads the 1.7 GB CSV once (a few minutes) and writes
    <cache>/frames.parquet  only the columns synthcam needs, row groups in file order
    <cache>/goals.parquet   one row per goal clip, for picking one
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SLOT_NUM = ["tracking_id", "id", "x", "y", "sweater_number", "team_id"]
SLOT_STR = ["team_abbr", "pos"]
SLOTS = [f"{side}_on_ice_{n}" for side in ("home", "away") for n in range(1, 7)]
CLIP_INT = ["game_id", "ev_id", "time_stamp", "season", "season_type"]
CLIP_NUM = ["puck_x", "puck_y", "xG", "periodNumber", "secondsElapsedInPeriod", "eventOwnerTeamId"]
CLIP_STR = ["shot_id"]


def _dtypes() -> dict[str, object]:
    d: dict[str, object] = {c: "int64" for c in CLIP_INT}
    d.update({c: "float64" for c in CLIP_NUM})
    d.update({c: "string" for c in CLIP_STR})
    for s in SLOTS:
        d.update({f"{s}_{c}": "float64" for c in SLOT_NUM})
        d.update({f"{s}_{c}": "string" for c in SLOT_STR})
    return d


def build_cache(csv: str | Path, cache: str | Path, chunksize: int = 100_000, progress=None) -> None:
    """Write frames.parquet and goals.parquet under `cache`. `progress(rows_done)` is called per chunk."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    dtypes = _dtypes()
    schema = pa.schema([(c, pa.int64() if t == "int64" else pa.float64() if t == "float64" else pa.string())
                        for c, t in dtypes.items()])
    tmp = cache / "frames.parquet.tmp"
    writer, done, goals = pq.ParquetWriter(tmp, schema), 0, []
    try:
        for chunk in pd.read_csv(csv, usecols=list(dtypes), dtype=dtypes, chunksize=chunksize):
            chunk = chunk[list(dtypes)]
            writer.write_table(pa.Table.from_pandas(chunk, schema=schema, preserve_index=False),
                               row_group_size=20_000)
            goals.append(_goal_rows(chunk))
            done += len(chunk)
            if progress:
                progress(done)
    finally:
        writer.close()
    tmp.replace(cache / "frames.parquet")

    g = pd.concat(goals)
    agg = g.groupby("shot_id", sort=False).agg(
        game_id=("game_id", "first"), ev_id=("ev_id", "first"), season=("season", "first"),
        season_type=("season_type", "first"), period=("periodNumber", "first"),
        seconds=("secondsElapsedInPeriod", "first"), xG=("xG", "first"),
        scoring_team=("scoring_team", "first"), home=("home", "first"), away=("away", "first"),
        n_frames=("n", "sum"),
    ).reset_index()
    agg.to_parquet(cache / "goals.parquet", index=False)


def _goal_rows(chunk: pd.DataFrame) -> pd.DataFrame:
    """Per clip in this chunk: its metadata, teams and frame count."""
    home = chunk[[f"home_on_ice_{n}_team_abbr" for n in range(1, 7)]].bfill(axis=1).iloc[:, 0]
    away = chunk[[f"away_on_ice_{n}_team_abbr" for n in range(1, 7)]].bfill(axis=1).iloc[:, 0]
    home_id = chunk[[f"home_on_ice_{n}_team_id" for n in range(1, 7)]].bfill(axis=1).iloc[:, 0]
    scoring = np.where(chunk["eventOwnerTeamId"] == home_id, home, away)
    out = chunk[["shot_id", "game_id", "ev_id", "season", "season_type", "periodNumber",
                 "secondsElapsedInPeriod", "xG"]].assign(home=home, away=away, scoring_team=scoring, n=1)
    return out.groupby("shot_id", sort=False).agg(
        {c: "first" for c in out.columns if c not in ("shot_id", "n")} | {"n": "sum"}).reset_index()


def cache_ready(cache: str | Path) -> bool:
    cache = Path(cache)
    return (cache / "frames.parquet").exists() and (cache / "goals.parquet").exists()


def load_goals(cache: str | Path) -> pd.DataFrame:
    return pd.read_parquet(Path(cache) / "goals.parquet")


def load_clip(cache: str | Path, game_id: int, ev_id: int) -> pd.DataFrame:
    """Every frame of one goal clip, in time order. Rows work with Frame.from_row."""
    t = pq.read_table(Path(cache) / "frames.parquet",
                      filters=[("game_id", "==", int(game_id)), ("ev_id", "==", int(ev_id))])
    return t.to_pandas().sort_values("time_stamp").reset_index(drop=True)
