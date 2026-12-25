"""Finds the five new hand signs in the recordings, using only the tracked hand pose.

The two recordings with new signs are prompted in a fixed order, about 20 s per sign:
``ShakaVulcanPeace`` and ``HookEmHornsOKScissors``. The borders are found from the finger angles, and every window is checked:
the hand tracking must really show the sign. "Scissors" is left out because it is the hand shape of "peace" with moving fingers.
"""

from __future__ import annotations

import numpy as np

from .archive import POSE_RATE, POSE_UNIT

SIGNS = ("shaka", "vulcan", "peace", "horns", "ok")
EMOJI = {"shaka": "🤙", "vulcan": "🖖", "peace": "✌️", "horns": "🤘", "ok": "👌"}
ORDER = {"ShakaVulcanPeace": ("shaka", "vulcan", "peace"), "HookEmHornsOKScissors": ("horns", "ok", "scissors")}

# joint order in the archive: 4 thumb angles, then for index, middle, ring and pinky: sideways, first, second and last bend
BEND = {"index": (5, 6), "middle": (9, 10), "ring": (13, 14), "pinky": (17, 18)}
SIDE = {"index": 4, "middle": 8, "ring": 12, "pinky": 16}


def fingers(pose: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Bend of the four fingers and gap between middle and ring finger (degrees), and where the hand was tracked at all."""
    seen = np.abs(pose).sum(1) > 0
    deg = np.degrees(pose.astype(np.float32) * POSE_UNIT)
    f = {name: deg[:, list(j)].mean(1) for name, j in BEND.items()}
    f["gap"] = deg[:, SIDE["middle"]] - deg[:, SIDE["ring"]]
    return f, seen


def shown(pose: np.ndarray, sign: str) -> np.ndarray:
    """For every pose frame: does the hand show this sign? (False where the hand was not tracked)"""
    f, seen = fingers(pose)
    i, m, r, p = f["index"], f["middle"], f["ring"], f["pinky"]
    if sign == "shaka":
        ok = np.minimum(np.minimum(i, m), r) - p > 20
    elif sign == "vulcan":
        ok = (np.max([i, m, r, p], 0) < 35) & (f["gap"] > 8)
    elif sign in ("peace", "scissors"):
        ok = np.minimum(r, p) - np.maximum(i, m) > 20
    elif sign == "horns":
        ok = np.minimum(m, r) - np.maximum(i, p) > 15
    elif sign == "ok":
        ok = i - np.max([m, r, p], 0) > 10
    else:
        raise ValueError(sign)
    return ok & seen


def _evidence(pose: np.ndarray, sign: str) -> np.ndarray:
    """Graded version of ``shown`` for finding the borders: positive where the hand looks like the sign."""
    f, seen = fingers(pose)
    i, m, r, p = f["index"], f["middle"], f["ring"], f["pinky"]
    peace = (r + p - i - m) / 2
    shaka = (i + m + r) / 3 - p
    v = {"shaka": shaka, "peace": peace, "scissors": peace, "vulcan": 20 - np.maximum(np.abs(shaka), np.abs(peace)),
         "horns": (m + r - i - p) / 2, "ok": i - (m + r + p) / 3}[sign]
    return np.where(seen, np.clip(v, -40, 40), 0)


def borders(pose: np.ndarray, stage: str, step: int = 5) -> list[tuple[str, int, int]]:
    """(sign, first frame, last frame + 1) of the three prompted parts: the two borders that fit the hand pose best."""
    names = ORDER[stage]
    total = np.vstack([np.zeros(3), np.cumsum(np.stack([_evidence(pose, s) for s in names], 1), 0)])
    at = np.arange(0, len(pose) + 1, step)
    first = total[at, 0] - total[at, 1]  # value of ending part 1 here
    second = total[at, 1] - total[at, 2]  # value of ending part 2 here
    best = np.maximum.accumulate(first)
    where = np.maximum.accumulate(np.where(first == best, np.arange(len(at)), 0))
    k = int(np.argmax(best + second))
    a, b = int(at[where[k]]), int(at[k])
    return [(names[0], 0, a), (names[1], a, b), (names[2], b, len(pose))]


def windows(pose: np.ndarray, stage: str, length: float = 2.0, hop: float = 1.0, share: float = 0.5) -> list[tuple[str, int]]:
    """(sign, first pose frame) of all windows inside the prompted parts in which the tracked hand shows the sign long enough."""
    n, h, out = int(length * POSE_RATE), int(hop * POSE_RATE), []
    for sign, a, b in borders(pose, stage):
        if sign not in SIGNS or b - a < 8 * POSE_RATE:
            continue
        good = np.concatenate([[0], np.cumsum(shown(pose, sign))])
        for start in range(a + POSE_RATE, b - n - POSE_RATE // 2 + 1, h):
            if good[start + n] - good[start] >= share * n:
                out.append((sign, start))
    return out
