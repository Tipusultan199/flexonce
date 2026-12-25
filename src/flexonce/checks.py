"""Is the position of the band really found? Tests that need no hand signs at all, only the fingerprints of the wears.

``put on``   the band of a later wear is turned or mirrored in software by a known amount: is exactly this amount found?
``loops``    three wears A, B, C of one wrist: the turn A to C must equal A to B plus B to C, although nobody knows the true turns
``seconds``  the position after 10 ... 300 seconds of wearing, compared with the position from the whole wear
``who``      a side effect that matters for privacy: can the fingerprint tell who is wearing the band?
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import dataset, study
from .signals import ELECTRODES
from .wear import Wear, find_turn, mirror, register


def round_trip(a: float) -> float:
    """Distance between two turns on the ring, in electrodes."""
    return abs((a + ELECTRODES / 2) % ELECTRODES - ELECTRODES / 2)


def one_wrist(job: tuple[str, int]) -> dict:
    hand, seed = job
    data = study._data
    rows = list(data.wears.index[data.wears.hand == hand])[:4]
    w = {i: Wear(data.dead[i, 0], data.prints[i, 0]) for i in rows}
    rng = np.random.default_rng([seed, rows[0]])
    out: dict = {"natural": [], "put on": [], "loops": [], "seconds": []}
    if len(rows) < 2:
        return out
    who = dict(hand=hand, user=study.win_user(hand))
    fit = {(a, b): register(w[b], w[a]) for a, b in itertools.combinations(rows, 2)}
    for (a, b), (r, like) in fit.items():
        out["natural"].append({**who, "a": a, "b": b, "turn": r.turn, "mirrored": r.mirrored, "likeness": like})
    for a, b, c in itertools.combinations(rows, 3):
        if not any(fit[p][0].mirrored for p in ((a, b), (b, c), (a, c))):
            out["loops"].append({**who, "gap": round_trip(fit[a, b][0].turn + fit[b, c][0].turn - fit[a, c][0].turn)})
    first = w[rows[0]]
    for b in rows[1:]:
        base = fit[rows[0], b][0]
        for mirrored in (False, True):
            for k in rng.choice(np.arange(-7, 9), 2, replace=False):
                p, dead = (mirror(w[b].fingerprint), w[b].dead[::-1]) if mirrored else (w[b].fingerprint, w[b].dead)
                found, _ = register(Wear(np.roll(dead, k), np.roll(p, k, 0)), first)
                same_side = found.mirrored == (base.mirrored != mirrored)
                # turning a mirrored ring by k moves its un-mirrored picture by -k
                aim = base.turn - k if not mirrored else base.turn + k
                out["put on"].append({**who, "turned": int(k), "mirrored": mirrored, "gap": round_trip(found.turn - aim) if same_side else 8.0})
        for i, seconds in enumerate(dataset.WORN, 1):
            r, _ = register(Wear(data.dead[b, i], data.prints[b, i]), first)
            out["seconds"].append({**who, "seconds": seconds, "gap": round_trip(r.turn - base.turn) if r.mirrored == base.mirrored else 8.0})
    return out


def whose(job: tuple[str, list[str]]) -> dict:
    """The second wear of one wrist against the first wears of all wrists of that side."""
    hand, everybody = job
    data = study._data
    first = {h: g.index[0] for h, g in data.wears[data.wears.hand.isin(everybody)].groupby("hand", sort=False)}
    b = data.wears.index[data.wears.hand == hand][1]
    new = Wear(data.dead[b, 0], data.prints[b, 0])
    like = {h: find_turn(new, Wear(data.dead[i, 0], data.prints[i, 0]), reach=2)[1] for h, i in first.items()}
    order = sorted(like, key=lambda h: -like[h])
    return dict(hand=hand, side=hand.rsplit("_", 1)[1], right=order[0] == hand, place=order.index(hand) + 1, among=len(order), own=like[hand], other=float(np.median([v for h, v in like.items() if h != hand])))


def run(data: dataset.Data, people: list[str], workers: int) -> dict[str, pd.DataFrame]:
    w = data.wears[data.wears.user.isin(people)]
    many = w.groupby("hand").size()
    hands = list(many.index[many >= 2])
    out = study.gather(study.parallel(one_wrist, [(h, 0) for h in hands], data.folder, workers))
    sides = {s: [h for h in hands if h.endswith(s)] for s in ("left", "right")}
    out["who"] = pd.DataFrame(study.parallel(whose, [(h, v) for v in sides.values() for h in v], data.folder, workers))
    return out


def numbers(out: dict[str, pd.DataFrame]) -> dict:
    """The few values that the report shows."""
    n, p, l, s, w = (out[k] for k in ("natural", "put on", "loops", "seconds", "who"))
    first = n.groupby("hand").head(1)
    return dict(
        wrists=int(n.hand.nunique()), pairs=len(n), likeness_same=float(n.likeness.median()), likeness_other=float(w.other.median()),
        turned_half=float((n.turn.abs() == 0.5).mean()), turned_one=float((n.turn.abs() >= 1).mean()), called_mirrored=float(n.mirrored.mean()),
        put_on_exact=float((p.gap[~p.mirrored] < 0.01).mean()), put_on_half=float((p.gap[~p.mirrored] < 0.51).mean()), put_on=int((~p.mirrored).sum()),
        mirrored_exact=float((p.gap[p.mirrored] < 0.01).mean()), mirrored=int(p.mirrored.sum()),
        loops=len(l), loops_exact=float((l.gap < 0.01).mean()), loops_half=float((l.gap < 0.51).mean()),
        seconds={int(k): float((g.gap < 0.51).mean()) for k, g in s.groupby("seconds")},
        who={k: dict(right=float(g.right.mean()), among=int(g.among.iloc[0])) for k, g in w.groupby("side")}, first_pairs=len(first),
    )
