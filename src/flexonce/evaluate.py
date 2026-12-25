"""How well are new signs recognized after one example? The same protocol, with the same random examples, for every method.

A method is judged only by the vectors (length 1) it gives to the windows of a hand. Teaching a sign = averaging the vectors of its
examples; recognizing = the taught sign with the largest similarity. Nothing here knows how the vectors were made.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .archive import POSE_RATE
from .signals import WINDOW
from .signs import SIGNS

EXAMPLES = (1, 2, 3, 5)
DRAWS = 20  # random choices of the examples
FEWEST_TAUGHT, FEWEST_TESTED, FEWEST_SIGNS = 5, 3, 4  # windows per sign in the first and in the second wear; signs per hand
GRID = np.round(np.arange(-1.0, 1.0001, 0.005), 3)  # thresholds of the always-on test
TOP = 0.02  # share of the usual movements that sets the zero point of the always-on score


def unit(y: np.ndarray) -> np.ndarray:
    return y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-9)


def moments(win: pd.DataFrame) -> np.ndarray:
    """A time stamp for every window; two windows of one recording overlap if their stamps are closer than ``WINDOW``."""
    return win.rec.values.astype(np.int64) * 1_000_000 + win.start.values


def pick(rows: np.ndarray, when: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` random windows that do not overlap (as far as there are enough)."""
    chosen: list[int] = []
    order = rng.permutation(rows)
    for i in order:
        if all(abs(when[i] - when[j]) >= WINDOW for j in chosen):
            chosen.append(int(i))
            if len(chosen) == n:
                return np.array(chosen)
    rest = [int(i) for i in order if i not in chosen]
    return np.array((chosen + rest)[:n])


def pairs_of_wears(win: pd.DataFrame) -> list[tuple[int, int, list[int], dict]]:
    """(wear of the examples, wear of the test, signs that both really show, rows of every sign and wear)"""
    s = win[win.kind == "sign"]
    rows = {k: s.index.values[v] for k, v in s.groupby(["wear", "label"]).indices.items()}
    wears, out = sorted(s.wear.unique()), []
    for a in wears:
        for b in wears:
            signs = [g for g in range(len(SIGNS)) if len(rows.get((a, g), ())) >= FEWEST_TAUGHT and len(rows.get((b, g), ())) >= FEWEST_TESTED]
            if len(signs) >= FEWEST_SIGNS:
                out.append((a, b, signs, rows))
    return out


def _seed(*what: int) -> np.random.Generator:
    return np.random.default_rng([7, *[int(v) for v in what]])


def accuracy(win: pd.DataFrame, y: np.ndarray, later: np.ndarray | None = None, examples: tuple[int, ...] = EXAMPLES, draws: int = DRAWS, confusion: np.ndarray | None = None) -> list[dict]:
    """Five signs, ``win`` and ``y`` for all windows of one hand (index 0, 1, 2 ...). ``later``: other vectors for the tested wear."""
    when, later, out = moments(win), y if later is None else later, []
    for a, b, signs, rows in pairs_of_wears(win):
        for n in examples:
            hits, tested = np.zeros(len(signs)), np.zeros(len(signs))
            rng = _seed(a, b, n)
            for _ in range(draws):
                chosen = [pick(rows[a, g], when, n, rng) for g in signs]
                taught = unit(np.stack([y[c].mean(0) for c in chosen]))
                for i, g in enumerate(signs):
                    test = rows[b, g]
                    if a == b:  # same wear: windows that overlap an example are not tested
                        test = test[np.abs(when[test][:, None] - when[chosen[i]][None]).min(1) >= WINDOW]
                        if len(test) == 0:  # the examples of this draw cover the whole recording
                            continue
                    said = np.argmax((y if a == b else later)[test] @ taught.T, 1)
                    hits[i] += np.mean(said == i)
                    tested[i] += 1
                    if confusion is not None and a != b and n == 1:
                        np.add.at(confusion, (g, np.array(signs)[said]), 1 / len(test) / draws)
            if tested.min() > 0:
                share = hits / tested
                out.append(dict(teach=a, test=b, same=a == b, n=n, accuracy=float(share.mean()), signs=len(signs), **{SIGNS[g]: float(h) for g, h in zip(signs, share)}))
    return out


def always_on(win: pd.DataFrame, y: np.ndarray, examples: tuple[int, ...] = (1, 5), draws: int = 6) -> list[dict]:
    """One taught sign must be found among everything else the hand does all day.

    For every threshold: which share of the windows with the sign is found in another wear, and how many of the 2-second blocks of
    everyday activities (coffee, chess, doorknobs, talking) are taken for the sign by mistake. The score of a window is its similarity to
    the taught sign minus that of the wearer's own most similar usual movements in the first wear.
    """
    day = np.flatnonzero((win.group == "daily") & (win.kind == "window"))
    if len(day) == 0:
        return []
    when = moments(win)
    block = np.unique(when[day] // 1_000_000 * 1_000_000 + win.start.values[day] // WINDOW, return_inverse=True)[1]
    hours, out = (block.max() + 1) * WINDOW / POSE_RATE / 3600, []
    for a, b, signs, rows in pairs_of_wears(win):
        if a == b:
            continue
        usual = np.flatnonzero((win.wear == a) & win.usual)
        for n in examples:
            found, false, rng = np.zeros(len(GRID)), np.zeros(len(GRID)), _seed(a, b, n, 1)
            for _ in range(draws):
                for g in signs:
                    taught = unit(y[pick(rows[a, g], when, n, rng)].mean(0))
                    near = np.sort(y[usual] @ taught)[::-1]
                    zero = near[: max(5, int(len(near) * TOP))].mean()
                    s, highest = y[rows[b, g]] @ taught - zero, np.full(block.max() + 1, -9.0)
                    np.maximum.at(highest, block, y[day] @ taught - zero)
                    found += 1 - np.searchsorted(np.sort(s), GRID, side="right") / len(s)
                    false += len(highest) - np.searchsorted(np.sort(highest), GRID, side="right")
            k = draws * len(signs)
            out.append(dict(teach=a, test=b, n=n, found=found / k, false=false / k / hours, hours=hours))
    return out


SURE = np.round(np.arange(0, 0.8001, 0.01), 2)  # lead of the best sign over the second best


def when_sure(win: pd.DataFrame, y: np.ndarray, draws: int = DRAWS) -> list[dict]:
    """One example, other wear, but the system may stay silent when the two best signs are close: how often does it answer, how often right?"""
    when, out = moments(win), []
    for a, b, signs, rows in pairs_of_wears(win):
        if a == b:
            continue
        answered, right, rng = np.zeros(len(SURE)), np.zeros(len(SURE)), _seed(a, b, 1)
        for _ in range(draws):
            taught = np.stack([y[pick(rows[a, g], when, 1, rng)[0]] for g in signs])
            for i, g in enumerate(signs):
                s = y[rows[b, g]] @ taught.T
                two = np.sort(s, 1)[:, -2:]
                lead, hit = two[:, 1] - two[:, 0], np.argmax(s, 1) == i
                yes = lead[:, None] >= SURE[None]
                answered += yes.mean(0) / len(signs) / draws
                right += (yes & hit[:, None]).mean(0) / len(signs) / draws
        out.append(dict(teach=a, test=b, answered=answered, right=right))
    return out


# ---------------------------------------------------------------- from hands to people to one number

def per_person(d: pd.DataFrame, value: str = "accuracy", by: tuple[str, ...] = ()) -> pd.DataFrame:
    """Average over the wear pairs of a hand, then over the hands of a person: every person counts the same."""
    keys = [*by, "user"]
    return d.groupby([*keys, "hand"])[value].mean().groupby(keys).mean().reset_index()


def interval(v: np.ndarray, times: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Average over people and its 95 % interval (people are drawn again with replacement)."""
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    m = np.concatenate([v[rng.integers(0, len(v), (1000, len(v)))].mean(1) for _ in range(times // 1000)])
    return float(v.mean()), *(float(q) for q in np.percentile(m, [2.5, 97.5]))


def compare(a: pd.Series, b: pd.Series, times: int = 20_000, seed: int = 0) -> dict:
    """Two methods on the same people: average difference, interval, and how often random signs give a difference this large."""
    both = pd.concat([a, b], axis=1, join="inner").dropna().values
    d = both[:, 0] - both[:, 1]
    mean, low, high = interval(d, seed=seed)
    rng = np.random.default_rng(seed + 1)
    chance = np.concatenate([np.abs((rng.choice([-1.0, 1.0], (1000, len(d))) * d).mean(1)) for _ in range(times // 1000)])
    p = (1 + (chance >= abs(mean) - 1e-12).sum()) / (1 + len(chance))
    return dict(difference=mean, low=low, high=high, p=float(p), better=int((d > 0).sum()), people=len(d))


def holm(p: list[float]) -> list[float]:
    """Correction for several comparisons (Holm)."""
    order, out, top = np.argsort(p), np.zeros(len(p)), 0.0
    for i, k in enumerate(order):
        top = max(top, min(1.0, (len(p) - i) * p[k]))
        out[k] = top
    return [float(v) for v in out]


def threshold(curves: pd.DataFrame, per_hour: float) -> float:
    """The lowest threshold with at most this many false activations per hour (averaged over the design people)."""
    false = np.stack(curves.false.values).mean(0)
    ok = np.flatnonzero(false <= per_hour)
    return float(GRID[ok[0]]) if len(ok) else float(GRID[-1])
