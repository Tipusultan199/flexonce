"""From the stored recordings to what every method works with: features, wears and windows of 2 seconds.

Files in the data folder, all made in one pass over the recordings:

``wears.csv.gz``     one row per wear (one session, one wrist), ``wears.npz``: its dead electrodes and fingerprints
``windows.csv.gz``   one row per window, ``summaries.npy``: its 16 x 48 numbers, ``poses.npy``: how the hand moved (for training only)
"""

from __future__ import annotations

import os
import time
from concurrent.futures import as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .archive import POSE_RATE, RATE
from .machine import pool
from .metric import describe_pose
from .signals import ELECTRODES, KINDS, WINDOW, features, summary
from .signs import SIGNS, windows
from .wear import Wear, fingerprint, register

HOP = {"signs": 50, "practice": 50, "free": 50, "daily": 20}  # time steps between two windows (50 per second)
BENCHMARK = ("HookEmHornsOKScissors", "ShakaVulcanPeace", "CountingUpDownFaceSideAway", "CountingUpDownFingerWigglingSpreading")
WORN = (10, 20, 30, 60, 120, 300)  # seconds; how well is the position known after this time?
ENOUGH = 180  # seconds of ordinary movement that a wear must have before its first new sign; otherwise all its other recordings are used


def write_at(path: str | Path, position: int, a: np.ndarray) -> None:
    """Write an array into the middle of a large file; several processes may do this at once."""
    fd = os.open(path, os.O_WRONLY | getattr(os, "O_BINARY", 0))
    try:
        os.lseek(fd, position, os.SEEK_SET)
        view = memoryview(np.ascontiguousarray(a).tobytes())
        while view:
            view = view[os.write(fd, view):]
    finally:
        os.close(fd)


def usual(g: pd.DataFrame) -> np.ndarray:
    """Which recordings of a wear show what is usual: ordinary movement before the first new sign was made."""
    ordinary = g.group.isin(["practice", "free"]).values
    signs = g.start[g.group == "signs"]
    if len(signs):
        before = ordinary & (g.end.values <= signs.min() + 1)
        if g.frames[before].sum() >= ENOUGH * POSE_RATE:
            return before
    return ordinary if ordinary.any() else np.ones(len(g), bool)


def _one_wear(job: tuple) -> dict:
    g, folder = job
    s = RATE // POSE_RATE
    emg = np.memmap(f"{folder}/emg.raw", np.int16, "r").reshape(-1, ELECTRODES)
    pose = np.memmap(f"{folder}/pose.raw", np.int16, "r").reshape(-1, 20)
    feats, rows, z, q = [], [], [], []
    for r in g.itertuples():
        f = features(np.asarray(emg[r.at * s : (r.at + r.frames) * s]))
        p = np.asarray(pose[r.at : r.at + r.frames])
        feats.append(f)
        n = len(f) - WINDOW + 1
        found = [("window", -1, a) for a in range(0, n, HOP[r.group])] if r.group in HOP and r.group != "signs" else []
        if r.group == "signs":
            found += [("sign", SIGNS.index(name), a) for name, a in windows(p, r.stage, hop=HOP["signs"] / POSE_RATE) if a < n]
        if r.stage in BENCHMARK and r.benchmark:
            found += [("type", BENCHMARK.index(r.stage), a) for a in range(0, n, WINDOW)]
        if found:
            at = np.array([a for *_, a in found])
            d, seen = describe_pose(p, at)
            z.append(summary(f, at))
            q.append(d.astype(np.float16))
            rows += [(r.Index, kind, label, a, float(v)) for (kind, label, a), v in zip(found, seen)]
    k = np.flatnonzero(usual(g))
    ordinary = np.concatenate([feats[i] for i in k])[::5]
    prints = [fingerprint(ordinary)] + [fingerprint(ordinary[: t * POSE_RATE // 5]) for t in WORN]
    return dict(wear=g.wear.iloc[0], rows=rows, z=np.concatenate(z) if z else np.zeros((0, ELECTRODES, 2 * KINDS), np.float32), q=np.concatenate(q) if q else np.zeros((0, 60), np.float16),
                prints=np.stack([a for a, _ in prints]), dead=np.stack([b for _, b in prints]), usual=[int(g.index[i]) for i in k], seconds=len(ordinary) * 5 / POSE_RATE)


def build(folder: Path, d: pd.DataFrame, workers: int = 4) -> None:
    """Make all files listed above from ``emg.raw`` and ``pose.raw``."""
    t0 = time.time()
    groups = sorted(((g, str(folder)) for _, g in d.groupby("wear", sort=False)), key=lambda j: -int(j[0].frames.sum()))
    got: dict[str, dict] = {}
    with pool(workers) as workers_:
        for n, r in enumerate(as_completed([workers_.submit(_one_wear, j) for j in groups]), 1):
            r = r.result()
            got[r["wear"]] = r
            if n % max(1, len(groups) // 10) == 0:
                print(f"  {n} of {len(groups)} wears, {time.time() - t0:.0f} s", flush=True)
    w = d.groupby("wear").agg(hand=("hand", "first"), user=("user", "first"), side=("side", "first"), start=("start", "min"), signs=("group", lambda s: (s == "signs").any()), daily=("group", lambda s: (s == "daily").any()))
    w = w.sort_values(["hand", "start"]).reset_index()
    order = [got[n] for n in w.wear]
    w["seconds"] = [r["seconds"] for r in order]
    win = pd.DataFrame([row for r in order for row in r["rows"]], columns=["rec", "kind", "label", "start", "seen"])
    win["wear"] = np.repeat(np.arange(len(w)), [len(r["rows"]) for r in order])
    known = {i for r in order for i in r["usual"]}
    win["usual"] = win.rec.isin(known) & (win.kind == "window")
    # the first wear of a wrist is its reference; all later ones are turned to it
    prints, dead = np.stack([r["prints"] for r in order]), np.stack([r["dead"] for r in order])
    first = {h: i for i, h in reversed(list(enumerate(w.hand)))}
    fit = [register(Wear(dead[i, 0], prints[i, 0]), Wear(dead[first[h], 0], prints[first[h], 0])) if first[h] != i else (Wear(dead[i, 0], prints[i, 0]), 1.0) for i, h in enumerate(w.hand)]
    w["reference"], w["turn"], w["mirrored"], w["likeness"] = [first[h] for h in w.hand], [a.turn for a, _ in fit], [a.mirrored for a, _ in fit], [b for _, b in fit]
    np.save(folder / "summaries.npy", np.concatenate([r["z"] for r in order]))
    np.save(folder / "poses.npy", np.concatenate([r["q"] for r in order]))
    np.savez(folder / "wears.npz", prints=prints, dead=dead)
    win.to_csv(folder / "windows.csv.gz", index=False)
    w.to_csv(folder / "wears.csv.gz", index=False)
    print(f"  {len(w)} wears of {w.hand.nunique()} wrists, {len(win)} windows, {time.time() - t0:.0f} s", flush=True)


@dataclass
class Data:
    """Everything the study needs, opened from the data folder."""

    folder: Path
    recordings: pd.DataFrame
    wears: pd.DataFrame
    windows: pd.DataFrame
    z: np.ndarray  # windows x 16 x 48
    q: np.ndarray  # windows x 60
    prints: np.ndarray  # wears x 7 x 16 x 36 (all ordinary movement, then only the first 10 ... 300 s)
    dead: np.ndarray  # wears x 7 x 16

    def wear(self, i: int) -> Wear:
        return Wear(self.dead[i, 0], self.prints[i, 0], float(self.wears.turn[i]), bool(self.wears.mirrored[i]))


def load(folder: Path) -> Data:
    p = np.load(folder / "wears.npz")
    rec, win = pd.read_csv(folder / "recordings.csv.gz"), pd.read_csv(folder / "windows.csv.gz")
    w = pd.read_csv(folder / "wears.csv.gz")
    win["stage"], win["group"] = rec.stage.values[win.rec], rec.group.values[win.rec]
    return Data(folder, rec, w, win, np.load(folder / "summaries.npy", mmap_mode="r"), np.load(folder / "poses.npy", mmap_mode="r"), p["prints"], p["dead"])
