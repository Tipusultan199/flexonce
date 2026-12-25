"""The closed-form method, step by step, and simpler versions of it for comparison.

For every hand: turn the ring back (self-registration), remove what is usual for this wear, then compare with the metric that was learned
from other people. Each step can be switched off, so its value can be measured.
"""

from __future__ import annotations

import os
import pickle
import time
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

from . import dataset, evaluate
from .machine import pool
from .metric import Metric, Scatter
from .wear import Wear, mirror, register, straighten


@dataclass(frozen=True)
class Recipe:
    register: bool = True  # turn the ring back
    fill: bool = True  # replace dead electrodes by their neighbours
    usual: bool = True  # remove what is usual for this wear
    pairs: str = "poses"  # what counts as the same movement: "poses", "exercises", or "none" (no learning)
    across: bool = True  # matched moments come from all wears of a hand, not only from the same one
    free: bool = False  # learn also from free movement


RECIPES = {
    "FlexOnce": Recipe(),
    "without turning back": Recipe(register=False),
    "without dead-electrode repair": Recipe(fill=False),
    "without removing the usual": Recipe(usual=False),
    "learned from exercise names": Recipe(pairs="exercises"),
    "learned within one wear": Recipe(across=False),
    "signal features": Recipe(register=False, pairs="none"),
}
OWN, TYPICAL = 0.7, 0.3  # how much the spread of this wear counts, and that of a typical wear
TRUST = 60  # seconds: after this time a new wear is trusted as much as the earlier wear (before that, less)


@dataclass
class Typical:
    """What is typical over people, measured on the design people."""

    mean: np.ndarray  # 16 x 48
    spread: np.ndarray  # 48: within one wear
    total: np.ndarray  # 48: over all people and wears


_data: dataset.Data | None = None


def _open(folder: str) -> None:
    global _data
    os.environ["OMP_NUM_THREADS"] = "1"
    _data = dataset.load(Path(folder))


def parallel(function, jobs: list, folder: Path, workers: int) -> list:
    """Run independent jobs in several processes; every process opens the data once."""
    if workers <= 1:
        _open(str(folder))
        return [function(j) for j in jobs]
    with pool(workers, _open, (str(folder),)) as p:
        return list(p.map(function, jobs, chunksize=1))


def spans(data: dataset.Data) -> dict[int, tuple[int, int]]:
    """First and last + 1 window of every wear (the table is sorted by wear)."""
    w = data.windows.wear.values
    cut = np.flatnonzero(np.diff(w)) + 1
    return {int(w[a]): (int(a), int(b)) for a, b in zip([0, *cut], [*cut, len(w)])}


def straight(data: dataset.Data, i: int, span: tuple[int, int], recipe: Recipe, put_on: tuple[int, bool] = (0, False), known: int = 0, reference: int | None = None) -> tuple[np.ndarray, Wear]:
    """Window numbers of wear ``i`` with the ring turned back.

    ``put_on``: the band is turned further by this many electrodes and perhaps mirrored (simulated in software).
    ``known``: which fingerprint is used (0: all ordinary movement of the wear, 1 ... 6: only its first 10 ... 300 seconds).
    ``reference``: the wear whose position counts; normally the first wear of the same wrist.
    """
    z, dead, print_ = np.asarray(data.z[slice(*span)]), data.dead[i, known], data.prints[i, known]
    if put_on[1]:
        z, dead, print_ = mirror(z), dead[::-1], mirror(print_)
    new = Wear(np.roll(dead, put_on[0]), np.roll(print_, put_on[0], 0))
    r = int(data.wears.reference[i]) if reference is None else reference
    if recipe.register and (r != i or known or put_on != (0, False)):
        new = register(new, Wear(data.dead[r, 0], data.prints[r, 0]))[0]
    return straighten(np.roll(z, put_on[0], 1), new.matrix(recipe.fill)), new


def usual_level(z: np.ndarray, usual: np.ndarray, earlier: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Average and spread of the ordinary movement of a wear. At first there is little of it, then the earlier wear helps."""
    u = z[usual]
    mean, spread = u.mean(0), u.std(0)
    if earlier is not None:
        w = len(u) / (len(u) + TRUST)
        mean, spread = w * mean + (1 - w) * earlier[0], w * spread + (1 - w) * earlier[1]
    return mean, spread


def remove_usual(z: np.ndarray, level: tuple[np.ndarray, np.ndarray], typical: Typical, recipe: Recipe) -> np.ndarray:
    """How unusual is every number for this wear? (windows x 768)"""
    if not recipe.usual:
        return ((z - typical.mean) / (typical.total + 1e-3)).reshape(len(z), -1)
    return ((z - level[0]) / (OWN * level[1] + TYPICAL * typical.spread + 1e-3)).reshape(len(z), -1)


def view(data: dataset.Data, hand: str, recipe: Recipe, typical: Typical, seconds: int = 0, reference: int | None = None, **how) -> tuple[pd.DataFrame, np.ndarray]:
    """All windows of one hand, and their numbers after the steps of the recipe. ``seconds``: what is usual comes only from the
    first seconds of every wear (0: from all its ordinary movement before the first new sign)."""
    at, rows, out = spans(data), [], []
    mine = [i for i in data.wears.index[data.wears.hand == hand] if i in at]
    first = mine[0] if reference is None else reference
    usual = {i: data.windows.usual.values[slice(*at[i])] for i in {first, *mine}}
    earlier = usual_level(straight(data, first, at[first], recipe)[0], usual[first])
    for i in mine:
        z, u = straight(data, i, at[i], recipe, reference=reference, **how)[0], usual[i]
        if seconds:
            u = u & (np.cumsum(u) <= max(2, seconds - 1))  # windows of 2 s that start every second
        out.append(remove_usual(z, usual_level(z, u, None if i == first and not seconds else earlier), typical, recipe))
        rows.append(np.arange(*at[i]))
    rows = np.concatenate(rows)
    return data.windows.iloc[rows].assign(row=rows).reset_index(drop=True), np.concatenate(out)


def typical(data: dataset.Data, people: list[str]) -> Typical:
    at, means, spreads, squares = spans(data), [], [], []
    for i in data.wears.index[data.wears.user.isin(people)]:
        if i in at:
            z = np.asarray(data.z[slice(*at[i])])[data.windows.usual.values[slice(*at[i])]]
            means.append(z.mean(0))
            spreads.append(z.std(0))
            squares.append((z**2).mean(0))
    mean, spread = np.mean(means, 0), np.mean(spreads, 0)
    return Typical(mean.astype(np.float32), spread.mean(0).astype(np.float32), np.sqrt(np.maximum(np.mean(squares, 0) - mean**2, 0)).mean(0).astype(np.float32))


# ---------------------------------------------------------------- learning

def learn_hand(job: tuple[str, Recipe, Typical]) -> Scatter:
    """The two kinds of differences in the exercises of one training hand."""
    hand, recipe, t = job
    win, z = view(_data, hand, recipe, t)
    k = np.flatnonzero((win.kind == "window") & win.group.isin(["practice", "free"] if recipe.free else ["practice"]))
    w, z, s = win.iloc[k], z[k], Scatter(z.shape[1])
    if len(k) == 0:
        return s
    if recipe.pairs == "exercises":
        third = (w.start.values + 50) * 3 // np.maximum(_data.recordings.frames.values[w.rec], 1)
        return s.add_exercises(z, np.array([f"{a}{b}" for a, b in zip(w.stage, third)]))
    return s.add_hand(z, np.asarray(_data.q[w.row.values]), w.seen.values, w.wear.values, w.stage.values, evaluate.moments(w), recipe.across)


def folds(recordings: pd.DataFrame, n: int, design: list[str], seed: int = 0) -> list[list[str]]:
    """Test people of every fold. The 20 official test people of the dataset are all in the first fold; design people are in none."""
    people = recordings[~recordings.user.isin(design)].drop_duplicates("user")
    official = sorted(people.user[people.split == "test"][people.held_out_user])
    others = list(np.random.default_rng(seed).permutation(sorted(set(people.user) - set(official))))
    size = int(np.ceil(len(people) / n))
    out = [official[:size] + others[: max(0, size - len(official))]]
    others = official[size:] + others[max(0, size - len(official)):]
    return out + [list(map(str, p)) for p in np.array_split(others, n - 1)] if n > 1 else [out[0] + others]


def total(scatters: dict[str, Scatter], hands: list[str]) -> Scatter:
    s = Scatter(len(next(iter(scatters.values())).same))
    for h in hands:
        s += scatters[h]
    return s


# ---------------------------------------------------------------- testing

def vectors(z: np.ndarray, metric: Metric | None) -> np.ndarray:
    return evaluate.unit(z) if metric is None else metric(z)


def test_hand(job: tuple) -> dict:
    """Everything that is measured on one test hand with one method. ``parts``: which measurements."""
    hand, recipe, t, metric, parts = job
    win, z = view(_data, hand, recipe, t)
    y, out = vectors(z, metric), {}
    who = dict(hand=hand, user=win_user(hand))
    if "accuracy" in parts:
        c = np.zeros((5, 5))
        out["accuracy"] = [{**who, **r} for r in evaluate.accuracy(win, y, confusion=c)]
        out["confusion"] = [{**who, "table": c}]
    if "one example" in parts:
        out["accuracy"] = [{**who, **r} for r in evaluate.accuracy(win, y, examples=(1,)) if not r["same"]]
    if "always on" in parts:
        out["always on"] = [{**who, **r} for r in evaluate.always_on(win, y)]
    if "sure" in parts:
        out["sure"] = [{**who, **r} for r in evaluate.when_sure(win, y)]
    if "types" in parts:  # for the benchmark: the numbers before the comparison step
        out["types"] = [{**who, "label": int(win.label[i]), "vector": z[i].astype(np.float16)} for i in np.flatnonzero(win.kind == "type")]
    if "careless" in parts:  # the band of the tested wear is put on turned further, or the wrong way round (in software)
        out["careless"] = []
        for put_on in PUT_ON:
            later = vectors(view(_data, hand, recipe, t, put_on=put_on)[1], metric)
            out["careless"] += [{**who, "turned": put_on[0], "mirrored": put_on[1], **r} for r in evaluate.accuracy(win, y, later, examples=(1,)) if not r["same"]]
    if "worn" in parts:  # position and usual level are known from the first seconds of the tested wear only
        out["worn"] = []
        for i, seconds in enumerate(dataset.WORN, 1):
            later = vectors(view(_data, hand, recipe, t, seconds=seconds, known=i)[1], metric)
            out["worn"] += [{**who, "seconds": seconds, **r} for r in evaluate.accuracy(win, y, later, examples=(1,)) if not r["same"]]
    return out


PUT_ON = [(k, False) for k in range(-7, 9)] + [(k, True) for k in range(-7, 9, 3)]  # turned by k electrodes of 16; mirrored


def other_wrist(job: tuple) -> list[dict]:
    """Taught on one wrist, used on the other: the fingerprint of the second wrist is turned to that of the first."""
    user, recipe, t, metric = job
    sides, out = {}, []
    for side in ("left", "right"):
        hand = f"{user}_{side}"
        wears = _data.wears.index[_data.wears.hand == hand]
        if len(wears) == 0:
            return []
        win, z = view(_data, hand, recipe, t)
        sides[side] = (hand, wears[0], win, vectors(z, metric))
    for a, b in (("left", "right"), ("right", "left")):
        hand, reference, win, y = sides[a]
        other = vectors(view(_data, sides[b][0], recipe, t, reference=reference)[1], metric)
        both = pd.concat([win, sides[b][2]], ignore_index=True)
        session = _data.wears.wear.str.rsplit("_", n=1).str[0]
        for r in evaluate.accuracy(both, np.concatenate([y, other]), examples=(1, 5)):
            if (r["teach"] in set(win.wear)) and (r["test"] in set(sides[b][2].wear)):
                out.append(dict(hand=hand, user=user, session="same" if session[r["teach"]] == session[r["test"]] else "other", **r))
    return out


def win_user(hand: str) -> str:
    return hand.rsplit("_", 1)[0]


def gather(parts: list[dict]) -> dict[str, pd.DataFrame]:
    keys = {k for p in parts for k in p}
    return {k: pd.DataFrame([r for p in parts for r in p.get(k, [])]) for k in keys}


# ---------------------------------------------------------------- the whole closed-form part of the study

FULL = ("accuracy", "always on", "sure", "careless", "worn", "types")
PARTS = {"FlexOnce": FULL, "without turning back": ("accuracy", "always on", "careless"), "signal features": ("accuracy", "always on", "sure", "types")}


def curve_hand(job: tuple) -> list[dict]:
    """One example, other wear, with metrics that were learned from fewer people."""
    hand, recipe, t, metrics = job
    win, z = view(_data, hand, recipe, t)
    return [dict(hand=hand, user=win_user(hand), people=n, draw=k, **r) for (n, k), m in metrics.items() for r in evaluate.accuracy(win, m(z), examples=(1,), draws=10) if not r["same"]]


def slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def save(path: Path, what) -> None:
    """A result file appears only when it is complete."""
    part = path.with_suffix(".part")
    part.write_bytes(pickle.dumps(what))
    part.replace(path)


def run_closed(data: dataset.Data, cfg, out: Path, workers: int) -> None:
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    design = design_people(data.recordings)
    t, groups = typical(data, design), folds(data.recordings, cfg.folds, design)
    hands = {h: win_user(h) for h in dict.fromkeys(data.wears.hand)}
    of_design = [h for h, u in hands.items() if u in design]
    for name in cfg.recipes:
        path, recipe, t0 = raw / f"closed_{slug(name)}.pkl", RECIPES[name], time.time()
        if path.exists():
            continue
        metrics: list[Metric | None] = [None] * len(groups)
        if recipe.pairs != "none":
            learners = [h for h, u in hands.items() if u not in design]
            scatters = dict(zip(learners, parallel(learn_hand, [(h, recipe, t) for h in learners], data.folder, workers)))
            metrics = [total(scatters, [h for h in learners if hands[h] not in g]).solve() for g in groups]
        parts = PARTS.get(name, ("one example",))
        jobs, tags = [], []
        for f, g in enumerate(groups):
            for h, u in hands.items():
                if u in g:
                    jobs.append((h, recipe, t, metrics[f], parts))
                    tags.append(dict(fold=f, who="test"))
            if "always on" in parts:  # the thresholds are set with the design people
                jobs += [(h, recipe, t, metrics[f], tuple(p for p in ("always on", "sure", "types") if p in parts)) for h in of_design]
                tags += [dict(fold=f, who="design")] * len(of_design)
        rows = [{k: [{**tag, **r} for r in v] for k, v in p.items()} for p, tag in zip(parallel(test_hand, jobs, data.folder, workers), tags)]
        result = gather(rows)
        if name == "FlexOnce":
            result["other wrist"] = pd.DataFrame([dict(fold=f, **r) for f, g in enumerate(groups) for p in parallel(other_wrist, [(u, recipe, t, metrics[f]) for u in g], data.folder, workers) for r in p])
            rng, few = np.random.default_rng(0), []
            for f, g in enumerate(groups):
                rest = sorted({u for u in hands.values() if u not in design and u not in g})
                ms = {}
                for n in [n for n in cfg.fewer_people if n < len(rest)]:
                    for k in range(cfg.draws_of_people):
                        chosen = set(rng.choice(rest, n, replace=False))
                        ms[n, k] = total(scatters, [h for h in learners if hands[h] in chosen]).solve()
                if ms:
                    few += [dict(fold=f, of=len(rest), **r) for p in parallel(curve_hand, [(h, recipe, t, ms) for h, u in hands.items() if u in g], data.folder, workers) for r in p]
            result["fewer people"] = pd.DataFrame(few)
            everybody = total(scatters, learners).solve()
            np.savez(out / "flexonce_model.npz", weights=everybody.weights.astype(np.float16), typical_mean=t.mean, typical_spread=t.spread, typical_total=t.total)
            save(raw / "folds.pkl", dict(metrics=metrics, typical=t, groups=groups, design=design))
        save(path, result)
        key = "accuracy"
        a = result[key]
        one = evaluate.per_person(a[(a.n == 1) & ~a.same & (a.who == "test")]).accuracy.mean()
        print(f"  {name}: {100 * one:.1f}% with one example in another wear, {time.time() - t0:.0f} s", flush=True)


def opened_before() -> dict[str, str]:
    """People whose signals were used while the method was designed, and for what (see ``data/design_phase.txt``)."""
    text = files("flexonce").joinpath("data/design_phase.txt").read_text(encoding="utf-8")
    return dict(line.split() for line in text.splitlines() if line and not line.startswith("#"))


def design_people(recordings: pd.DataFrame) -> list[str]:
    """The official validation people: all design choices were made with them, so they are never tested."""
    return sorted(recordings.user[recordings.held_out_user & (recordings.split != "test")].unique())
