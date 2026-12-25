"""Three more questions, asked after the results of the study were known. They are descriptive and change nothing in the study.

``time_alone``        the signs were always shown in the same order: does the time within a recording give them away?
``fewer_electrodes``  a watch has no room for 16 electrodes: what is left with 8 or 4 of them?
``all_turns``         instead of finding its position, a network could simply learn every turn of the band: is that as good?

All of them use the people, folds, random examples and scores of the study. The modules of the study stay exactly as they ran, so everything
that is different here is changed from outside.
"""

from __future__ import annotations

import pickle
import time
from concurrent.futures import as_completed
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from . import dataset, evaluate, experiment, machine, nets, study
from .signals import ELECTRODES, LAGS, LEVELS, WINDOW, fill_matrix
from .wear import Wear, register, straighten, straightener

FREE = "TwoHandedFreeStyle"  # free movement without any order, 80 seconds in most wears
BLOCK = 1000  # time steps: 20 seconds, about as long as a sign was shown


def _blocks(job: tuple) -> list[dict]:
    """Four blocks of 20 seconds of free movement, treated as if they were four signs."""
    hand, typical, metric = job
    win, z = study.view(study._data, hand, study.Recipe(), typical)
    at = win.start.values
    whole = ((win.stage == FREE) & (win.kind == "window")).values & (at < 4 * BLOCK) & (at % BLOCK <= BLOCK - WINDOW)
    win = win.assign(kind=np.where(whole, "sign", ""), label=at // BLOCK)
    return [dict(hand=hand, user=study.win_user(hand), n=r["n"], accuracy=r["accuracy"]) for r in evaluate.accuracy(win, metric(z), examples=(1, 5)) if not r["same"]]


def time_alone(data: dataset.Data, out: Path, workers: int) -> None:
    """One block is taught in one wear and must be found in another. Right answers would show that the time leaves a trace in the vectors."""
    path = out / "raw" / "followup" / "time.pkl"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    f = pickle.loads((out / "raw" / "folds.pkl").read_bytes())
    jobs = [(h, f["typical"], m) for g, m in zip(f["groups"], f["metrics"]) for h in dict.fromkeys(data.wears.hand) if study.win_user(h) in g]
    rows = pd.DataFrame([r for p in study.parallel(_blocks, jobs, data.folder, workers) for r in p])
    study.save(path, rows)
    if len(rows):
        print(f"  four blocks of 20 seconds of free movement: {100 * evaluate.per_person(rows[rows.n == 1]).accuracy.mean():.1f}% with one example (guessing 25%)", flush=True)


# ---------------------------------------------------------------- fewer electrodes

LAYOUTS = {n: [tuple((e - start) % (ELECTRODES // n) == 0 for e in range(ELECTRODES)) for start in range(ELECTRODES // n)] for n in (8, 4)}
SETTINGS = study.Recipe(register=False)  # filling and turning back already happen in ``Thinned``


class Thinned:
    """The window numbers that a band with only some of the electrodes would have given, read wear by wear like the stored ones.

    The places without an electrode are filled from the remaining electrodes, and the ring is turned back. Both use nothing from the
    electrodes that were taken away. Comparisons exist only between two remaining electrodes that are at most three places apart.
    """

    def __init__(self, data: dataset.Data, keep: tuple[bool, ...]):
        self.data, self.numbers, self.keep = data, data.z, np.array(keep)
        lags = np.array([0] * LEVELS + list(LAGS))
        self.exist = np.array([(self.keep & np.roll(self.keep, k)).any() for k in lags])
        self.known: dict[int, np.ndarray] = {}

    def wear(self, i: int) -> Wear:
        """Its fingerprint, as far as the remaining electrodes know it. Places next to one without contact are not trusted."""
        dead = self.data.dead[i, 0] & self.keep
        gone = dead | ~self.keep
        print_, lags = self.data.prints[i, 0], [0] * 3 * LEVELS + list(LAGS)
        exist = np.concatenate([np.ones(3 * LEVELS, bool), self.exist[LEVELS:]])
        filled = np.stack([fill_matrix(gone | np.roll(gone, k)) @ print_[:, j] * exist[j] for j, k in enumerate(lags)], 1).astype(np.float32)
        return Wear((np.abs(fill_matrix(~self.keep)) @ dead) > 0, filled)

    def matrix(self, i: int) -> np.ndarray:
        if i not in self.known:
            new, r = self.wear(i), int(self.data.wears.reference[i])
            if r != i:
                new = register(new, self.wear(r))[0]
            self.known[i] = straightener(self.data.dead[i, 0] | ~self.keep, new.turn, new.mirrored)
        return self.known[i]

    def __getitem__(self, rows: slice) -> np.ndarray:
        """The windows of one wear."""
        i = self.data.windows.wear.values[rows.start]
        return straighten(np.asarray(self.numbers[rows]) * np.tile(self.exist, 2), self.matrix(int(i)))


def _open_thinned(folder: str, keep: tuple[bool, ...]) -> None:
    study._open(folder)
    study._data = replace(study._data, z=Thinned(study._data, keep))


@contextmanager
def _mapping(workers: int, *how):
    """``map`` over several processes that all see the thinned band; with one worker everything happens in this process."""
    if workers <= 1:
        _open_thinned(*how)
        yield map
    else:
        with machine.pool(workers, _open_thinned, how) as p:
            yield p.map


def fewer_electrodes(data: dataset.Data, cfg, out: Path, workers: int) -> None:
    """The whole closed-form method again, for every layout: position, dead electrodes, what is usual, and the learned comparison."""
    path = out / "raw" / "followup" / "electrodes.pkl"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    design = study.design_people(data.recordings)
    groups = study.folds(data.recordings, cfg.folds, design)
    hands = {h: study.win_user(h) for h in dict.fromkeys(data.wears.hand)}
    learners, rows = [h for h, u in hands.items() if u not in design], []
    for n, layouts in LAYOUTS.items():
        for start, keep in enumerate(layouts):
            t0 = time.time()
            t = study.typical(replace(data, z=Thinned(data, keep)), design)
            with _mapping(workers, str(data.folder), keep) as each:
                scatters = dict(zip(learners, each(study.learn_hand, [(h, SETTINGS, t) for h in learners])))
                metrics = [study.total(scatters, [h for h in learners if hands[h] not in g]).solve() for g in groups]
                jobs = [(h, SETTINGS, t, metrics[f], ("one example",)) for f, g in enumerate(groups) for h, u in hands.items() if u in g]
                found = study.gather(list(each(study.test_hand, jobs)))["accuracy"].assign(electrodes=n, start=start)
            rows.append(found)
            print(f"  {n} electrodes, layout {start + 1} of {len(layouts)}: {100 * evaluate.per_person(found).accuracy.mean():.1f}% with one example, {time.time() - t0:.0f} s", flush=True)
    study.save(path, rows)


# ---------------------------------------------------------------- a network that learns every turn

HALF = ELECTRODES // 2


def _start(folder: str, threads: int) -> None:
    """In every training process: random turns all the way round, and the test in all positions (in the study: up to 1.4 and 4 electrodes)."""
    nets.small_turns = partial(nets.small_turns, reach=float(HALF))
    experiment.TURNED = tuple(k for k in range(1 - HALF, HALF + 1) if k)
    experiment._start(folder, threads)


def all_turns(data: dataset.Data, cfg, out: Path, device: str, workers: int, threads: int) -> None:
    """The network that was best "as usual" on the design people, trained twice as long, because there is more to learn."""
    raw = out / "raw" / "followup"
    raw.mkdir(parents=True, exist_ok=True)
    design = study.design_people(data.recordings)
    plans = {goal: v for (goal, way), v in experiment.best_plans(out / "raw" / "tuning").items() if way == "as usual"}
    best = max(plans.values(), key=lambda v: v[0])[1]
    plan = replace(best, turns=HALF - 1.0, steps=2 * best.steps)  # networks "as usual" see one electrode more than this
    jobs = [(replace(plan, seed=s), "as usual", f, g, design, str(raw), False, device) for s in range(cfg.seeds) for f, g in enumerate(study.folds(data.recordings, cfg.folds, design))]
    jobs = [j for j in jobs if not (raw / f"{experiment.name_of(*j[:3])}.pkl").exists()]
    print(f"  {len(jobs)} networks to train ({workers} at a time on {device})", flush=True)
    if not jobs:
        return
    experiment.warm(data.folder / "emg.raw")
    failed = 0
    with machine.pool(min(workers, len(jobs)), _start, (str(data.folder), threads)) as p:
        for n, done in enumerate(as_completed([p.submit(experiment._job, j) for j in jobs]), 1):
            if done.result():
                failed += 1
                print(done.result(), flush=True)
            print(f"  [{n}/{len(jobs)}] {time.strftime('%H:%M:%S')}", flush=True)
    if failed:
        raise SystemExit(f"{failed} of {len(jobs)} networks failed. Start the same command again: finished ones are kept.")
