"""Fetches the recordings that the study needs and stores them in one compact form (a ninth of the size).

``emg.raw``            all recordings one after the other: 16 electrodes, 1 kHz, 16-bit whole numbers (0.25 microvolts)
``pose.raw``           the tracked hand pose for the same time: 20 joint angles, 50 Hz (0.0001 radians)
``recordings.csv.gz``  one row per recording: who, which session, which hand, what was done, and where it is in these files

Every finished recording is noted in ``done.txt``, so an interrupted download continues where it stopped.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from . import archive
from .archive import POSE_RATE, RATE, RATE_IN
from .dataset import BENCHMARK, write_at
from .machine import pool

GROUPS = {
    # five new signs, never used for training
    "signs": ("ShakaVulcanPeace", "HookEmHornsOKScissors"),
    # everyday activities: the source of false activations
    "daily": ("CoffeePanicPete", "PlayBlocksChess", "DoorknobFingerGraspFistGrab", "PokeDrawPinchRotateclosefar", "HandDeskSeparateClaspedChest"),
    # free movement, no instruction
    "free": ("OneHandedFreeStyle", "TwoHandedFreeStyle"),
    # prompted finger and hand movements for training
    "practice": ("ThumbsUpDownThumbRotationsCWCCWP", "ThumbsSwipesWholeHand", "FingerWigglingSpreading", "FingerAbductionSeries",
                 "WristFlexionAbduction", "FingerPinchesSingleFingerPinchesMultiple", "IndividualFingerPointingSnap", "HandClawGraspFlicks",
                 "IndexPinchesMiddlePinchesThumbswipes", "FastPongFronthandBackhandThrowing", "PokePinchCloseFar", "GraspPunchCloseFar",
                 "AllFingerPinchesThumbSwipeThumbRotate", "FingerTouchPalmClapmrburns", "HandOverHandAllFingerPinchesThumbSwipeThumbRotate"),
}
LONGEST = {"signs": 240.0, "types": 240.0}  # seconds; of all other recordings at most the first 80 seconds are fetched
USUAL_LENGTH = 80.0
HEAD = 4096  # bytes that surely contain the header of a recording
ROW = (152, 156)  # bytes per time step in the two layouts of the archive


def choose(meta: pd.DataFrame, people: int | None = None) -> pd.DataFrame:
    """The recordings of the study, with their place in the archive and in the compact files.

    The four recording types of Apple's CPEP benchmark are added for the 35 official validation and test people ("types" are the two of
    them that the study does not need otherwise).
    """
    what = {stage: g for g, stages in GROUPS.items() for stage in stages}
    group = meta.stage.map(what)
    benchmark = meta.held_out_user & meta.stage.isin(BENCHMARK)
    d = meta.assign(group=group.where(group.notna(), "types"), benchmark=benchmark)[group.notna() | benchmark]
    d = d.merge(archive.index(), on="filename", how="inner", validate="one_to_one")
    if people:
        d = d[d.user.isin(some_people(meta, people))]
    d = d.assign(hand=d.user + "_" + d.side, wear=d.session + "_" + d.side)
    d = d.sort_values(["user", "start", "side"], kind="stable").reset_index(drop=True)
    longest = d.group.map(LONGEST).fillna(USUAL_LENGTH).values * RATE_IN
    d["fetch"] = np.minimum(d["size"], HEAD + longest.astype(np.int64) * ROW[1])
    room = np.minimum(d["size"] // ROW[0], longest).astype(np.int64) // (RATE_IN // POSE_RATE) + 1  # pose frames
    d["at"], d["frames"], d["room"] = np.concatenate([[0], np.cumsum(room.values)[:-1]]), 0, room
    return d


def some_people(meta: pd.DataFrame, n: int) -> list[str]:
    """A small mixed group for trial runs: the development people first."""
    dev = sorted(meta[meta.held_out_user & (meta.split != "test")].user.unique())
    rest = sorted(set(meta.user) - set(dev))
    return (dev[: max(2, n // 3)] + rest)[:n]


def _store(job: tuple) -> tuple[int, int, int, int]:
    """Fetch, read, shrink and store one recording. Returns its row number, the stored frames, the lost milliseconds and the bytes fetched."""
    k, url, offset, size, fetch, at, room, out = job
    raw = archive.fetch(url, offset, fetch)
    r = archive.table(raw, whole=fetch == size)
    emg, pose = archive.compact(r)
    s = RATE // POSE_RATE
    n = min(len(pose), len(emg) // s, room)
    write_at(f"{out}/emg.raw", at * 16 * s * 2, emg[: n * s])
    write_at(f"{out}/pose.raw", at * 20 * 2, pose[:n])
    return k, n, archive.lost_ms(r), fetch


def _many(jobs: list[tuple], threads: int) -> list[tuple]:
    def one(job):
        try:
            return _store(job)
        except Exception as e:  # one bad recording must not stop thousands of good ones; it is listed at the end
            return job[0], -1, isinstance(e, OSError), f"{type(e).__name__}: {e}"

    with ThreadPoolExecutor(threads) as t:
        return list(t.map(one, jobs))


def fetch_all(d: pd.DataFrame, out: Path, url: str = archive.URL, processes: int = 4, threads: int = 8) -> pd.DataFrame:
    """Store all recordings of the table ``d``. Safe to interrupt and to run again."""
    out.mkdir(parents=True, exist_ok=True)
    frames = int(d["at"].iloc[-1] + d.room.iloc[-1])
    for name, per in (("emg", 16 * RATE // POSE_RATE), ("pose", 20)):  # reserve the room once (a sparse file)
        path = out / f"{name}.raw"
        if not path.exists() or path.stat().st_size != frames * per * 2:
            with open(path, "wb") as f:
                f.truncate(frames * per * 2)
            (out / "done.txt").unlink(missing_ok=True)
    log = out / "done.txt"
    done: dict[str, tuple[int, int]] = {}  # stored frames and lost milliseconds
    if log.exists():
        for line in log.read_text().splitlines():
            name, *numbers = line.rsplit(",", 2)
            if len(numbers) == 2 and all(n.isdigit() for n in numbers):
                done[name] = int(numbers[0]), int(numbers[1])
    todo = [k for k, f in enumerate(d.filename) if f not in done]
    jobs = [(k, url, int(d.offset[k]), int(d["size"][k]), int(d.fetch[k]), int(d["at"][k]), int(d.room[k]), str(out)) for k in todo]
    total, got, t0, said, bad = sum(j[4] for j in jobs), 0, time.time(), 0.0, []
    if jobs:
        print(f"  {len(jobs)} recordings to fetch, {total / 1e9:.0f} GB ({len(done)} are already here)", flush=True)
    pack = max(4, threads)
    with pool(processes) as p, open(log, "a", encoding="utf-8") as f:
        for r in as_completed([p.submit(_many, jobs[i : i + pack], threads) for i in range(0, len(jobs), pack)]):
            for k, n, lost, size in r.result():
                if n < 0:
                    bad.append((d.filename[k], lost, size))
                    continue
                done[d.filename[k]] = n, lost
                got += size
                f.write(f"{d.filename[k]},{n},{lost}\n")
            f.flush()
            spent = time.time() - t0
            if spent - said > 60:
                said, speed = spent, max(got, 1) / spent
                print(f"  {got / 1e9:6.1f} of {total / 1e9:.0f} GB, {speed / 1e6:.0f} MB/s, about {(total - got) / speed / 60:.0f} min left", flush=True)
    for name, _, why in bad[:20]:
        print(f"  could not read {name}: {why}")
    connection = sum(network for _, network, _ in bad)
    if connection > max(2, len(d) // 200) or len(bad) - connection > max(2, len(d) // 20):
        raise SystemExit(f"  {len(bad)} recordings are missing. Run the same command again: finished recordings are kept.")
    d = d.assign(frames=[done.get(f, (0, 0))[0] for f in d.filename], lost_ms=[done.get(f, (0, 0))[1] for f in d.filename])
    return d[d.frames > 0].reset_index(drop=True)
