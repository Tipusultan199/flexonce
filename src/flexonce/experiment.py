"""Trains and scores the networks: one job = one goal, one way of wearing-correction, one fold, one seed.

``as usual``    the network sees the ring as it was put on, was trained with random turns, and its own vectors are compared directly
``with steps``  the ring is turned back first, and its last layer goes through the two closed-form steps of FlexOnce
"""

from __future__ import annotations

import json
import pickle
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import evaluate, machine, nets, study
from .dataset import Data, load
from .metric import Scatter

WAYS = ("as usual", "with steps")


def windows_of(data: Data, hands: list[str], what: str) -> pd.DataFrame:
    """The windows that must go through the network: to "learn" the comparison, to test "signs", or "all" for the full test.

    The usual movements of every wear are always needed. The index stays the row number in the table of all windows.
    """
    w = data.windows
    hand = data.wears.hand.values[w.wear.values]
    kind = (w.group == "practice") & (w.kind == "window") if what == "learn" else w.kind == "sign"
    if what == "all":
        kind = kind | (w.kind == "type") | (w.group == "daily")
    use = np.isin(hand, hands) & (kind | w.usual).values
    return w[use].assign(hand=hand[use])


def usual_removed(h: np.ndarray, win: pd.DataFrame, typical: np.ndarray) -> np.ndarray:
    """The same step as in the closed-form method, for the numbers of the last layer (windows of one hand)."""
    out, earlier = np.empty_like(h), None
    for i in sorted(win.wear.unique()):
        k = np.flatnonzero(win.wear.values == i)
        level = study.usual_level(h[k], win.usual.values[k], earlier)
        earlier = level if earlier is None else earlier
        out[k] = (h[k] - level[0]) / (study.OWN * level[1] + study.TYPICAL * typical + 1e-3)
    return out


class Judge:
    """Keeps what is the same for all networks of one fold: who learns, who is tested."""

    def __init__(self, data: Data, train: list[str], test: list[str], design: list[str], device: str, threads: int = 3):
        self.data, self.device, self.threads = data, device, threads
        w = data.wears
        self.hands = {k: list(dict.fromkeys(w.hand[w.user.isin(p)])) for k, p in (("train", train), ("test", test), ("design", design))}
        self.wears = np.flatnonzero(w.user.isin(train))

    def score(self, net: nets.Encoder, plan: nets.Plan, way: str, who: str, parts: tuple[str, ...] = ("accuracy",), metric=None, typical=None) -> tuple[dict, object, object]:
        inputs, d = nets.Inputs(self.data, plan.front, plan.register, self.device), self.data

        def vectors(win: pd.DataFrame, turned: int = 0) -> np.ndarray:
            h, z = nets.embed(net, inputs, win.rec.values, win.start.values, turned)
            return z if way == "as usual" else h

        if way == "with steps" and metric is None:
            win = windows_of(d, self.hands["design"], "signs")
            h = vectors(win[win.usual])
            u = win[win.usual]
            typical = np.stack([h[u.wear.values == i].std(0) for i in u.wear.unique()]).mean(0)
            win = windows_of(d, self.hands["train"], "learn")
            h = vectors(win)

            def one(k: np.ndarray) -> Scatter:
                w = win.iloc[k]
                z = usual_removed(h[k], w, typical)
                p = np.flatnonzero((w.group == "practice") & (w.kind == "window"))
                w = w.iloc[p]
                return Scatter(z.shape[1]).add_hand(z[p], np.asarray(d.q[w.index.values]), w.seen.values, w.wear.values, w.stage.values, evaluate.moments(w))

            total = Scatter(h.shape[1])
            with ThreadPoolExecutor(self.threads) as pool:
                for s in pool.map(one, list(win.reset_index(drop=True).groupby("hand").indices.values())):
                    total += s
            metric = total.solve()

        win = windows_of(d, self.hands[who], "signs" if parts == ("accuracy",) else "all")
        h = vectors(win)
        later, sign = {}, (win.kind == "sign").values
        for t in TURNED if "careless" in parts else ():  # only "as usual": with the steps of FlexOnce the ring is simply turned back
            later[t] = np.zeros_like(h)
            later[t][sign] = vectors(win[sign], t)

        def finish(h: np.ndarray, w: pd.DataFrame) -> np.ndarray:
            return evaluate.unit(h) if way == "as usual" else metric(usual_removed(h, w, typical))

        def judge(item: tuple[str, np.ndarray]) -> dict:
            hand, k = item
            w = win.iloc[k].reset_index(drop=True)
            y, name, out = finish(h[k], w), dict(hand=hand, user=study.win_user(hand)), {}
            out["accuracy"] = [{**name, **r} for r in evaluate.accuracy(w, y, examples=(1, 5)) if not r["same"]]
            if "always on" in parts:
                out["always on"] = [{**name, **r} for r in evaluate.always_on(w, y)]
            if "sure" in parts:
                out["sure"] = [{**name, **r} for r in evaluate.when_sure(w, y)]
            if "careless" in parts:
                out["careless"] = [{**name, "turned": t, **r} for t in TURNED for r in evaluate.accuracy(w, y, finish(later[t][k], w), examples=(1,)) if not r["same"]]
            if "types" in parts:
                x = h[k] if way == "as usual" else usual_removed(h[k], w, typical)
                out["types"] = [{**name, "label": int(w.label[i]), "vector": x[i].astype(np.float16)} for i in np.flatnonzero(w.kind == "type")]
            return out

        with ThreadPoolExecutor(self.threads) as pool:
            rows = list(pool.map(judge, win.reset_index(drop=True).groupby("hand").indices.items()))
        return study.gather(rows), metric, typical


TURNED = (-4, -3, -2, -1, 1, 2, 3, 4)


def name_of(plan: nets.Plan, way: str, fold: int) -> str:
    return f"{plan.goal}-{way.split()[-1]}-{plan.front}-w{plan.width}-r{plan.rate:g}-f{fold}-s{plan.seed}"


def run(data: Data, judge: Judge, plan: nets.Plan, way: str, fold: int, out: Path, tuning: bool, device: str) -> None:
    """One job. Its result file appears only when it is complete, so an interrupted study continues with the missing jobs."""
    path = out / f"{name_of(plan, way, fold)}.pkl"
    if path.exists():
        return
    t0 = time.time()
    plan = replace(plan, register=way == "with steps")
    net, log = nets.train(data, judge.wears, plan, device, say=lambda s: print(f"    {path.stem}: {s}", flush=True))
    trained = time.time() - t0
    design, metric, typical = judge.score(net, plan, way, "design", ("accuracy",) if tuning else ("accuracy", "always on", "types"))
    result = dict(plan=nets.describe(plan), way=way, fold=fold, loss=log, design=design, seconds=trained, weights=sum(p.numel() for p in net.parameters()))
    if not tuning:
        parts = ("accuracy", "always on", "types") + (("careless",) if way == "as usual" else ())
        result["test"] = judge.score(net, plan, way, "test", parts, metric, typical)[0]
        torch.save(dict(net={k: v.half().cpu() for k, v in net.state_dict().items()}, plan=nets.describe(plan)), out / f"{path.stem}.pt")
    study.save(path, result)
    a = evaluate.per_person(result["design"]["accuracy"], by=("n",)).groupby("n").accuracy.mean()
    print(f"  {path.stem}: design people {100 * a[1]:.1f}% with one example, {100 * a[5]:.1f}% with five; {trained:.0f} s training, {time.time() - t0 - trained:.0f} s scoring", flush=True)


def best_plans(folder: Path) -> dict[tuple[str, str], tuple[float, nets.Plan]]:
    """For every goal and way the settings that were best on the design people (average of one and five examples)."""
    best: dict[tuple[str, str], tuple[float, nets.Plan]] = {}
    for f in sorted(folder.glob("*.pkl")):
        r = pickle.loads(f.read_bytes())
        a = float(evaluate.per_person(r["design"]["accuracy"], by=("n",)).groupby("n").accuracy.mean().mean())
        key = (r["plan"]["goal"], r["way"])
        if key not in best or a > best[key][0]:
            best[key] = (a, nets.Plan(**r["plan"]))
    return best


_data: Data | None = None


def _start(folder: str, threads: int) -> None:
    global _data
    torch.set_num_threads(threads)
    _data = load(Path(folder))


def _job(job: tuple) -> str | None:
    plan, way, fold, test, design, out, tuning, device = job
    try:
        train = sorted(set(_data.wears.user) - set(test) - set(design))
        run(_data, Judge(_data, train, test, design, device), plan, way, fold, Path(out), tuning, device)
        return None
    except Exception:  # one failed job must not stop the others; the run ends with an error and can be started again
        return f"{name_of(plan, way, fold)}\n{traceback.format_exc()}"
    finally:
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


def _all(jobs: list[tuple], folder: Path, workers: int, threads: int, tick) -> None:
    failed, n = [], 0
    if not jobs:
        return
    if workers <= 1:
        _start(str(folder), threads)
        results = map(_job, jobs)
    else:
        pool = machine.pool(workers, _start, (str(folder), threads))
        results = (r.result() for r in as_completed([pool.submit(_job, j) for j in jobs]))
    for error in results:
        n += 1
        if error:
            failed.append(error)
            print(error, flush=True)
        print(f"  [{n}/{len(jobs)}] {time.strftime('%H:%M:%S')}", flush=True)
        tick()
    if workers > 1:
        pool.shutdown()
    if failed:
        raise SystemExit(f"{len(failed)} of {len(jobs)} networks failed. Start the same command again: finished ones are kept.")


def warm(path: Path, threads: int = 4) -> None:
    """Read a file once from start to end. Then it is in the memory of the computer, and short random pieces of it come quickly."""
    size, piece = path.stat().st_size, 1 << 26

    def read(at: int) -> None:
        with open(path, "rb", buffering=0) as f:
            f.seek(at)
            f.read(piece)

    t0 = time.time()
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(read, range(0, size, piece)))
    print(f"  read {size / 1e9:.0f} GB of signals once, {time.time() - t0:.0f} s", flush=True)


def run_all(data: Data, cfg, out: Path, device: str, workers: int, threads: int, tick=lambda: None) -> None:
    """First the settings of every network are chosen with the design people, then every fold is trained with the best ones."""
    design = study.design_people(data.recordings)
    groups = study.folds(data.recordings, cfg.folds, design)
    tuning, raw = out / "raw" / "tuning", out / "raw" / "nets"
    for p in (tuning, raw):
        p.mkdir(parents=True, exist_ok=True)
    jobs = [(plan, way, 0, groups[0], design, str(tuning), True, device) for goal in cfg.goals for way in WAYS for plan in cfg.plans(goal)]
    jobs = [j for j in jobs if not (tuning / f"{name_of(j[0], j[1], 0)}.pkl").exists()]
    print(f"  choosing the settings: {len(jobs)} networks to train", flush=True)
    if len(list(raw.glob("*.pkl"))) < cfg.seeds * len(groups) * len(cfg.goals) * len(WAYS):
        warm(data.folder / "emg.raw")
    _all(jobs, data.folder, workers, threads, tick)
    best = best_plans(tuning)
    (out / "settings.json").write_text(json.dumps([dict(way=w, design_accuracy=round(a, 4), **nets.describe(p)) for (_, w), (a, p) in best.items()], indent=1), encoding="utf-8")
    jobs = [(replace(p, seed=seed), way, f, g, design, str(raw), False, device) for seed in range(cfg.seeds) for f, g in enumerate(groups) for (_, way), (_, p) in best.items()]
    jobs = [j for j in jobs if not (raw / f"{name_of(*j[:3])}.pkl").exists()]
    print(f"  final networks: {len(jobs)} to train", flush=True)
    _all(jobs, data.folder, workers, threads, tick)
