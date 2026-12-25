"""Builds the demo page from ``demo_clip.npz``: one file, no server. The whole method runs in it live, in plain JavaScript.

The clip shows the test person with the median accuracy, and the comparison in it was learned without this person.
"""

from __future__ import annotations

import base64
import itertools
import json
from importlib.resources import files
from pathlib import Path

import numpy as np

from .archive import EMG_UNIT, POSE_UNIT
from .band import Band
from .metric import Metric
from .ondevice import SAMPLES
from .signals import ELECTRODES, HOP, WINDOW, _bands, _f, _taper
from .signs import EMOJI, SIGNS, _evidence, shown
from .study import OWN, TRUST, TYPICAL, Typical, usual_level
from .wear import Wear, mirror, register, straighten

CHOICES = 4  # taught examples to choose from, per sign
SECONDS = 11  # of every sign in the second wear
STEP = 5  # time steps between two decisions of the page (0.1 s)


def _b64(x: np.ndarray, kind=np.float32) -> str:
    return base64.b64encode(np.ascontiguousarray(x).astype(kind).tobytes()).decode("ascii")


def squeeze(emg: np.ndarray, top: float) -> np.ndarray:
    """Muscle signals in 8 bits, with small steps for small values (as in telephony): quiet signals keep their detail."""
    x = np.clip(emg / top, -1, 1)
    return np.round(127 * np.sign(x) * np.log1p(255 * np.abs(x)) / np.log(256)).astype(np.int8)


def unsqueeze(q: np.ndarray, top: float) -> np.ndarray:
    v = q.astype(np.float64) / 127
    return np.sign(v) * (np.exp(np.abs(v) * np.log(256)) - 1) / 255 * top


def taught_examples(d: dict) -> list[dict]:
    """For every sign some moments of the first wear that do not overlap."""
    out = []
    for g, _ in enumerate(SIGNS):
        found = [(j, int(a)) for j in range(2) if f"0_{j}_label" in d for a, y in zip(d[f"0_{j}_start"], d[f"0_{j}_label"]) if y == g]
        apart: list[tuple[int, int]] = []
        for j, a in found:
            if all(i != j or abs(a - b) >= WINDOW for i, b in apart):
                apart.append((j, a))
        chosen = [apart[i] for i in np.unique(np.linspace(0, len(apart) - 1, CHOICES).round().astype(int))] if apart else []
        out += [dict(sign=g, rec=j, start=a) for j, a in chosen]
    return out


def parts(d: dict) -> list[dict]:
    """The piece of the second wear that is played for every sign: the moments that really show it, at most ``SECONDS`` of them."""
    out = []
    for g, _ in enumerate(SIGNS):
        for j in range(2):
            if f"1_{j}_label" not in d or g not in d[f"1_{j}_label"]:
                continue
            start = np.sort(d[f"1_{j}_start"][d[f"1_{j}_label"] == g])
            length = SECONDS * 50

            def inside(s: int, start: np.ndarray = start, length: int = length) -> int:
                return int(((start >= s) & (start + WINDOW <= s + length)).sum())

            # the stretch of this length with the most checked moments
            a = max(range(int(start[0]), max(int(start[0]) + 1, int(start[-1]) + WINDOW - length + 1), 10), key=inside)
            end = min(a + length, len(d[f"1_{j}_emg"]) // HOP - 4, int(start[-1]) + WINDOW)
            out.append(dict(sign=g, rec=j, start=a, end=end))
    return out


def turned(wear: Wear, by: int, flip: bool) -> Wear:
    """The band as it would report the wrist if it sat ``by`` electrodes further round, or the wrong way round (as in ``study.straight``)."""
    dead, prints = (wear.dead[::-1], mirror(wear.fingerprint)) if flip else (wear.dead, wear.fingerprint)
    return Wear(np.roll(dead, by).copy(), np.roll(prints, by, 0))


def position(found: Wear, by: int, flip: bool) -> tuple[int, bool]:
    """The found position compared with the recorded one, in half electrodes, and whether it is mirrored against it."""
    return int(round(2 * (found.turn - by if found.mirrored else found.turn + by))) % (2 * ELECTRODES), bool(found.mirrored) != flip


def usual_levels(d: dict) -> dict[str, np.ndarray]:
    """What is usual in the second wear, for every position that the band finds for itself in one of the 32 ways to put it on."""
    second, first = Wear(d["1_dead"], d["1_print"]), Wear(d["reference_dead"], d["reference_print"])
    z, out = d["ordinary"].astype(np.float32), {}
    for flip in (False, True):
        v = mirror(z) if flip else z
        for by in range(ELECTRODES):
            found, _ = register(turned(second, by, flip), first)
            half, against = position(found, by, flip)
            key = f"{half}{'m' if against else ''}"
            if key not in out:
                out[key] = np.stack(usual_level(straighten(np.roll(v, by, 1), found.matrix()), np.ones(len(z), bool), tuple(d["earlier"])))
    return out


def _put_on(emg: np.ndarray, by: int, flip: bool) -> np.ndarray:
    """The signals of the electrodes when the band sits differently (they are renumbered)."""
    return np.roll(emg[:, ::-1] if flip else emg, by, 1)


def typical_choice(similar: np.ndarray, of: np.ndarray, sign: np.ndarray, aim: float) -> list[int]:
    """Which examples the page starts with: the first set whose result is closest to the average result of this wrist, not the best set.

    ``similar``: decisions x examples, ``of``: the sign of every example, ``sign``: the sign that the hand shows at every decision.
    """
    groups = [np.flatnonzero(of == g) for g in range(len(SIGNS))]
    best = (9.0, [0] * len(SIGNS))
    for chosen in itertools.product(*(range(len(g)) for g in groups)):
        answer = np.argmax(similar[:, [g[c] for g, c in zip(groups, chosen)]], 1)
        away = abs(np.mean([(answer[sign == g] == g).mean() for g in np.unique(sign)]) - aim)
        if away < best[0] - 1e-9:
            best = (away, list(chosen))
    return best[1]


def build(clip: Path, out: Path, note: str = "") -> dict:
    d = dict(np.load(clip))
    band = Band(Metric(d["weights"]), Typical(d["typical_mean"], d["typical_spread"], d["typical_total"]))
    top = float(np.percentile(np.abs(np.concatenate([d[f"{k}_{j}_emg"] for k in (0, 1) for j in (0, 1) if f"{k}_{j}_emg" in d])), 99.95)) * EMG_UNIT
    examples, pieces, seen, levels = taught_examples(d), parts(d), [], usual_levels(d)
    reference, first = Wear(d["reference_dead"], d["reference_print"]), Wear(d["0_dead"], d["0_print"], float(d["0_turn"]), bool(d["0_mirrored"]))
    second = Wear(d["1_dead"], d["1_print"])
    taught_signal, vectors, gap, check = [], [], 0.0, []

    def expected(q: np.ndarray, wear: Wear, level: np.ndarray, **about) -> np.ndarray:
        """The study code's answer, for the check at the bottom of the page."""
        band.wear, band._level = wear, level
        v = band.vector(q)
        check.append(dict(about, vector=v.round(5).tolist()))
        return v

    for i, e in enumerate(examples):
        x = d[f"0_{e['rec']}_emg"][e["start"] * HOP : e["start"] * HOP + SAMPLES] * EMG_UNIT
        q = squeeze(x, top)
        taught_signal.append(q)
        v = expected(unsqueeze(q, top), first, d["0_usual"], example=i)
        vectors.append(v)
        gap = max(gap, float(np.abs(v - band.vector(x)).max()))
        move = d[f"0_{e['rec']}_pose"][e["start"] : e["start"] + WINDOW]  # for the drawing: the moment that shows the sign best
        seen.append(move[int(np.argmax(_evidence(move, SIGNS[e["sign"]]) + 100 * shown(move, SIGNS[e["sign"]])))])
    signal, pose, checked, answers, at, w = [], [], [], [], 0, len(d["ordinary"]) / (len(d["ordinary"]) + TRUST)
    for i, p in enumerate(pieces):
        a, b = p["start"], p["end"]
        q = squeeze(d[f"1_{p['rec']}_emg"][a * HOP : (b + 4) * HOP] * EMG_UNIT, top)
        move = d[f"1_{p['rec']}_pose"][a:b]
        good = np.concatenate([[0], np.cumsum(shown(move, SIGNS[p["sign"]]))])
        for s in range(0, b - a - WINDOW + 1, STEP):  # a decision counts if the hand showed the sign for at least half of its 2 seconds
            checked.append(int(good[s + WINDOW] - good[s] >= WINDOW / 2))
            band.wear, band._level = Wear(second.dead, second.fingerprint, float(d["1_turn"]), bool(d["1_mirrored"])), d["1_usual"]
            answers.append((p["sign"], band.vector(unsqueeze(q[s * HOP : s * HOP + SAMPLES], top))))
        signal.append(q)
        pose.append(move[::2])
        by, flip = 3 * i % ELECTRODES, i % 2 == 1  # every piece is checked for another way to put the band on
        x, worn = _put_on(unsqueeze(q[100 * HOP : 100 * HOP + SAMPLES], top), by, flip), turned(second, by, flip)
        found = register(worn, reference)[0]
        half, against = position(found, by, flip)
        expected(x, found, levels[f"{half}{'m' if against else ''}"], piece=i, start=100, by=by, flip=flip, find=True)
        mean, spread = np.roll(mirror(d["1_usual_as_worn"]) if flip else d["1_usual_as_worn"], by, 1)
        level = w * np.stack([mean, np.abs(spread)]) + (1 - w) * d["earlier"]
        expected(x, worn, level, piece=i, start=100, by=by, flip=flip, find=False)
        p.update(at=at, frames=b - a, pose=sum(len(v) for v in pose[:-1]))
        at += len(q)
    count = np.array(checked) == 1
    start = typical_choice(np.stack([v for _, v in answers])[count] @ np.stack(vectors).T, np.array([e["sign"] for e in examples]), np.array([g for g, _ in answers])[count], float(d["accuracy"]))
    page = dict(
        signs=[dict(name=s, emoji=EMOJI[s]) for s in SIGNS], top=top, samples=SAMPLES, hop=HOP, window=WINDOW, step=STEP, own=OWN, typicalShare=TYPICAL, trust=w, note=note,
        chosen=start, accuracy=float(d["accuracy"]), median=float(d["median"]), side=str(d["side"]), weights=_b64(d["weights"], np.float16), dims=int(d["weights"].shape[1]), typicalSpread=_b64(d["typical_spread"]),
        bands=_b64(_bands[:, (_f >= 23) & (_f < 460)]), taper=_b64(_taper), firstBin=int(np.flatnonzero(_f >= 23)[0]), bins=int(((_f >= 23) & (_f < 460)).sum()),
        first=dict(dead=[bool(v) for v in first.dead], turn=first.turn, mirrored=first.mirrored, usual=_b64(d["0_usual"])),
        second=dict(dead=[bool(v) for v in second.dead], print=_b64(second.fingerprint), asWorn=_b64(d["1_usual_as_worn"]), levels={k: _b64(v) for k, v in levels.items()}),
        earlier=_b64(d["earlier"]), reference=dict(print=_b64(d["reference_print"]), dead=[bool(v) for v in d["reference_dead"]]),
        examples=[dict(sign=e["sign"], pose=[int(v) for v in s]) for e, s in zip(examples, seen)], taught=_b64(np.stack(taught_signal), np.int8),
        pieces=[{k: p[k] for k in ("sign", "at", "frames", "pose")} for p in pieces], emg=_b64(np.concatenate(signal), np.int8), poses=_b64(np.concatenate(pose), np.int16), poseUnit=POSE_UNIT, checked=checked, check=check,
    )
    template = files("flexonce").joinpath("demo.html").read_text(encoding="utf-8")
    out.write_text(template.replace("/*DATA*/null", json.dumps(page, separators=(",", ":"))), encoding="utf-8", newline="\n")
    return dict(difference_from_8_bits=gap, megabytes=out.stat().st_size / 1e6, examples=len(examples), pieces=len(pieces), seconds=sum(p["frames"] for p in pieces) / 50, positions=sorted(levels), chosen=start)
