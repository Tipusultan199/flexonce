"""Made-up people for tests and for trying the code without the dataset: a few muscles around a wrist and a band that can be turned.

Every person has eight muscles at slightly different places. How strongly they work follows from the hand pose in the same way for
everybody. Each electrode mixes the muscles nearby. Between two wears the band is turned by a known number of electrodes. This is only a
stage prop: nothing measured with it says anything about real people.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt

from .archive import EMG_UNIT, POSE_RATE, POSE_UNIT, RATE, RATE_IN
from .dataset import BENCHMARK

# bend of index, middle, ring, pinky; gap between middle and ring finger; thumb (all in degrees)
SHAPES = {
    "rest": (20, 20, 20, 20, 0, 20), "fist": (80, 80, 80, 80, 0, 50), "flat": (3, 3, 3, 3, 4, 0), "point": (3, 80, 80, 80, 0, 50),
    "three": (3, 3, 3, 80, 0, 50), "pinch": (50, 42, 25, 20, 0, 40), "claw": (55, 55, 55, 55, 3, 10), "thumb": (80, 80, 80, 80, 0, 0),
    "half": (40, 40, 40, 40, 0, 25), "grip": (60, 70, 80, 85, 0, 45),
    "shaka": (75, 75, 75, 5, 0, 0), "vulcan": (5, 5, 5, 5, 24, 10), "peace": (4, 4, 75, 75, 0, 50), "horns": (4, 75, 75, 4, 0, 40), "ok": (60, 12, 8, 5, 3, 45),
}
STAGES = {
    "HandClawGraspFlicks": ("claw", "grip", "flat"), "FingerWigglingSpreading": ("flat", "half", "rest"), "PokePinchCloseFar": ("point", "pinch", "rest"),
    "IndividualFingerPointingSnap": ("point", "three", "thumb"), "GraspPunchCloseFar": ("grip", "fist", "flat"),
    "ShakaVulcanPeace": ("shaka", "vulcan", "peace"), "HookEmHornsOKScissors": ("horns", "ok", "peace"),
    "CoffeePanicPete": ("grip", "rest", "pinch"), "DoorknobFingerGraspFistGrab": ("half", "grip", "claw"),
    "CountingUpDownFaceSideAway": ("point", "three", "flat"), "CountingUpDownFingerWigglingSpreading": ("fist", "three", "half"),
}
MUSCLES = 8
_rule = np.random.default_rng(5).normal(size=(MUSCLES, 6))  # how the pose drives the muscles: the same for everybody
_band = butter(2, [30, 350], "bandpass", fs=RATE, output="sos")


def _pose(shape: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """frames x 6 numbers -> frames x 20 joint angles (degrees) in the order of the dataset"""
    p = np.zeros((len(shape), 20))
    p[:, :4] = shape[:, 5:6] * np.array([1, 0.8, 0.6, 0.5])
    for f in range(4):
        p[:, 5 + 4 * f : 8 + 4 * f] = shape[:, f : f + 1] * np.array([1, 1, 0.7])
    p[:, 8] += shape[:, 4] / 2
    p[:, 12] -= shape[:, 4] / 2
    return p + rng.normal(0, 0.8, p.shape)


def _record(stage: str, seconds: float, person: dict, turn: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    n = int(seconds * POSE_RATE)
    names = STAGES[stage]
    aim = np.stack([SHAPES[names[min(int(i * 3 / n), 2)]] for i in range(n)]).astype(float)
    wobble = np.cumsum(rng.normal(0, 1, (n, 6)), 0)
    wobble -= pd.DataFrame(wobble).rolling(75, min_periods=1, center=True).mean().values
    shape = pd.DataFrame(aim).rolling(15, min_periods=1, center=True).mean().values + 0.5 * wobble
    drive = np.log1p(np.exp((shape / 40 - 0.8) @ _rule.T * 1.2 + person["bias"])) * person["strength"]
    slow = np.repeat(drive, RATE // POSE_RATE, 0)
    noise = sosfilt(_band, rng.normal(size=(len(slow) + 200, MUSCLES)), axis=0)[200:]
    place = 2 * np.pi * (np.arange(16) + turn) / 16
    away = np.abs((place[:, None] - person["place"][None] + np.pi) % (2 * np.pi) - np.pi)
    mix = np.exp(-((away / person["width"]) ** 2))
    return _pose(shape, rng), (slow * noise) @ mix.T * 60 + rng.normal(0, 2, (len(slow), 16))


def make(folder: Path, people: int = 8, seed: int = 0, seconds: float = 18.0) -> pd.DataFrame:
    """Writes ``emg.raw``, ``pose.raw`` and ``recordings.csv.gz`` as if the recordings had been fetched. The column ``truth`` holds the turn."""
    folder.mkdir(parents=True, exist_ok=True)
    rng, rows, emgs, poses, at = np.random.default_rng(seed), [], [], [], 0
    practice = list(STAGES)[:5]
    for u in range(people):
        user = f"p{u:02d}"
        split, held_out = ("val", True) if u < max(2, people // 4) else ("test", True) if u < max(3, people // 2) else ("train", False)
        for side in ("left", "right") if u in (0, people - 1) else ("right",):
            person = dict(place=2 * np.pi * np.arange(MUSCLES) / MUSCLES + rng.normal(0, 0.12, MUSCLES), strength=np.exp(rng.normal(0, 0.45, MUSCLES)), bias=rng.normal(0, 0.15, MUSCLES), width=rng.uniform(0.45, 0.6))
            clock = 1.6e9 + u * 1e5
            for k in range(3):  # two wears with the new signs, one with everyday activities
                turn = 0 if k == 0 else int(rng.integers(-2, 3))
                dead = rng.choice(16) if rng.random() < 0.3 else None
                todo = [(s, "practice") for s in practice] + ([("ShakaVulcanPeace", "signs"), ("HookEmHornsOKScissors", "signs")] if k < 2 else [("CoffeePanicPete", "daily"), ("DoorknobFingerGraspFistGrab", "daily")])
                todo += [(s, "types") for s in BENCHMARK[2:]] if held_out and k < 2 else []
                for stage, group in todo:
                    t = seconds * (5 / 3 if group == "signs" else 1)
                    p, x = _record(stage, t, person, turn, rng)
                    if dead is not None:
                        x[:, dead] = rng.normal(0, 0.3, len(x))
                    poses.append(np.round(np.radians(p) / POSE_UNIT).astype(np.int16))
                    emgs.append(np.clip(np.round(x / EMG_UNIT), -32767, 32767).astype(np.int16))
                    session = f"s{u:02d}{k}"
                    rows.append(dict(lost_ms=0, session=session, user=user, stage=stage, start=clock, end=clock + t, side=side, filename=f"{session}-{len(rows)}_{side}", held_out_user=held_out, split=split, group=group, benchmark=held_out and stage in BENCHMARK,
                                     hand=f"{user}_{side}", wear=f"{session}_{side}", at=at, frames=len(p), truth=turn, dead=-1 if dead is None else dead))
                    at += len(p)
                    clock += t + 5
    np.concatenate(emgs).tofile(folder / "emg.raw")
    np.concatenate(poses).tofile(folder / "pose.raw")
    d = pd.DataFrame(rows)
    d.to_csv(folder / "recordings.csv.gz", index=False)
    return d


def recording_file(emg: np.ndarray, pose: np.ndarray, extra_field: bool = False, lost: tuple[tuple[int, float], ...] = ()) -> bytes:
    """A stand-in for one recording file of the archive: the same signature, field descriptions, layout message and table.

    ``lost``: (row, seconds), the band lost so many seconds of signal before this row."""
    row = 156 if extra_field else 152
    a, b = (12, 92) if extra_field else (8, 88)

    def field(name: bytes, position: int, size: int) -> bytes:
        return name + b"\0" * (8 - len(name) % 8) + struct.pack("<I", position) + b"\x1a\0\0\0" + struct.pack("<I", size)

    kind = np.dtype({"names": ["time", "pose", "emg"], "formats": ["<f8", ("<f4", 20), ("<f4", 16)], "offsets": [0, a, b], "itemsize": row})
    r = np.zeros(len(emg), kind)
    r["time"], r["emg"], r["pose"] = 1.6e9 + np.arange(len(emg)) / RATE_IN, emg, pose
    for at, seconds in lost:
        r["time"][at:] += seconds
    head = b"\x89HDF\r\n\x1a\n" + bytes(200) + field(b"joint_angles", a, 80) + field(b"emg", b, 64) + bytes(40)
    head += b"\x08\x00\x18\x00\x00\x00\x00\x00\x03\x01" + struct.pack("<QQ", 2048, r.nbytes)
    return head + bytes(2048 - len(head)) + r.tobytes()
