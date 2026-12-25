"""From the raw results of all hands to the few numbers that answer the questions of the analysis plan (``summary.json``)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import benchmark, checks, dataset
from .evaluate import GRID, SURE, compare, holm, interval, per_person, threshold
from .signs import ORDER, SIGNS
from .study import RECIPES, opened_before, slug

NETS = {"classes": "exercise network", "pose": "pose network", "contrast": "contrastive network", "match": "matching network"}
ALL_TURNS = ", all turns"  # the network of ``followup.py`` that saw random turns all the way round
PER_HOUR = (2, 10)  # false activations per hour that the always-on thresholds allow
SHARES = (1.0, 0.75, 0.5, 0.25)


def name_net(goal: str, way: str) -> str:
    return NETS[goal] + ("" if way == "as usual" else " + our steps")


class Raw:
    """All raw result files: ``tables[method][kind]`` with the columns fold and who (test or design)."""

    def __init__(self, out: Path):
        self.out, self.tables = out, {}
        for name in RECIPES:
            path = out / "raw" / f"closed_{slug(name)}.pkl"
            if path.exists():
                self.tables[name] = pickle.loads(path.read_bytes())
        parts: dict[str, dict[str, list]] = {}

        def add(path: Path, tag: str = "") -> dict:
            r = pickle.loads(path.read_bytes())
            for who in ("test", "design"):
                for kind, d in r[who].items():
                    parts.setdefault(name_net(r["plan"]["goal"], r["way"]) + tag, {}).setdefault(kind, []).append(d.assign(fold=r["fold"], who=who, seed=r["plan"]["seed"]))
            return {k: r[k] for k in ("plan", "way", "fold", "loss", "seconds", "weights")}

        self.nets = [add(path) for path in sorted((out / "raw" / "nets").glob("*.pkl"))]
        later, kinds = sorted((out / "raw" / "followup").glob("*-*.pkl")), {(n["plan"]["goal"], n["way"]) for n in self.nets}
        if kinds and len(later) == len(self.nets) / len(kinds):  # only when all of them are there
            for path in later:
                add(path, ALL_TURNS)
        for name, kinds in parts.items():
            self.tables[name] = {k: pd.concat(v, ignore_index=True) for k, v in kinds.items()}
        done = {n["fold"] for n in self.nets}
        self.complete = bool(self.nets) and all(sum(m["fold"] == f for m in self.nets) == len(self.nets) / len(done) for f in done)

    def people(self, method: str, n: int = 1, same: bool = False) -> pd.Series:
        """Accuracy of every test person: average over random examples, wears, networks and hands."""
        a = self.tables[method]["accuracy"]
        a = a[(a.who == "test") & (a.n == n) & (a.same == same)]
        return per_person(a).set_index("user").accuracy


def _ci(v) -> dict:
    m, low, high = interval(np.asarray(v))
    return dict(mean=m, low=low, high=high, people=len(v))


def _always_on(d: pd.DataFrame) -> dict:
    """Thresholds from the design people of the same fold (and network), then counted on the test people."""
    out = {}
    keys = ["fold"] + (["seed"] if "seed" in d else [])
    for n in sorted(d.n.unique()):
        for rate in PER_HOUR:
            rows = []
            for _, g in d[d.n == n].groupby(keys):
                design, test = g[g.who == "design"], g[g.who == "test"]
                if len(design) and len(test):
                    i = int(np.searchsorted(GRID, threshold(design, rate) - 1e-9))
                    rows.append(test.assign(yes=[v[i] for v in test.found], wrong=[v[i] for v in test.false]))
            if rows:
                t = pd.concat(rows)
                out[f"{n} at {rate}"] = dict(found=_ci(per_person(t, "yes").yes), false_per_hour=_ci(per_person(t, "wrong").wrong))
    t = d[d.who == "test"]
    out["hours"] = float(t.drop_duplicates("hand").hours.sum())
    out["people"] = int(t.user.nunique())
    for n in sorted(d.n.unique()):
        g = t[t.n == n]
        out[f"curve {n}"] = dict(found=np.stack(g.found.values).mean(0).round(4).tolist(), false=np.stack(g.false.values).mean(0).round(3).tolist())
    return out


def _sure(d: pd.DataFrame) -> dict:
    """The lead that lets the system answer a given share of the time is set with the design people."""
    out = {}
    for share in SHARES:
        rows = []
        for _, g in d.groupby("fold"):
            design, test = g[g.who == "design"], g[g.who == "test"]
            if len(design) and len(test):
                i = int(np.argmin(np.abs(np.stack(design.answered.values).mean(0) - share)))
                rows.append(test.assign(yes=[v[i] for v in test.answered], hit=[v[i] for v in test.right]))
        if rows:
            t = pd.concat(rows)
            yes, hit = per_person(t, "yes").set_index("user").yes, per_person(t, "hit").set_index("user").hit
            ok = yes > 0
            out[f"{share:g}"] = dict(answered=_ci(yes), right=_ci((hit / yes)[ok]))
    t = d[d.who == "test"]
    a, r = np.stack(t.answered.values).mean(0), np.stack(t.right.values).mean(0)
    out["curve"] = dict(lead=SURE.tolist(), answered=a.round(4).tolist(), right=np.where(a > 0.02, r / np.maximum(a, 1e-9), np.nan).round(4).tolist())
    return out


def _benchmark(raw: Raw) -> dict:
    out = {}
    for name, t in raw.tables.items():
        if "types" not in t or not len(t["types"]):
            continue
        d = t["types"]
        d = d[d.fold == 0]
        official = set(d.user[d.who == "test"])
        scores = []
        for _, g in d.groupby("seed") if "seed" in d else [(0, d)]:
            sets = [(np.stack(k.vector.values).astype(np.float32), k.label.values, k.user.values.astype(str)) for k in (g[g.who == "design"], g[g.who == "test"])]
            if len(official) >= 4 and len(set(sets[0][2])) >= 6 and all(len(set(s[1])) == 4 for s in sets):
                scores.append(benchmark.probe(*sets))
        if scores:
            out[name] = {**scores[0], "accuracy": float(np.mean([s["accuracy"] for s in scores]))}
    return out


def _pairs(raw: Raw, method: str) -> pd.Series:
    """One example, other wear: the accuracy of every ordered pair of wears (average over the seeds of a network)."""
    a = raw.tables[method]["accuracy"]
    a = a[(a.who == "test") & (a.n == 1) & ~a.same]
    return a.groupby(["user", "hand", "teach", "test"]).accuracy.mean()


def _group(d: pd.DataFrame, without: str, also: list[str] = ()) -> dict:
    """One group of pairs of wears: every method per person, and what the step is worth there."""
    if not len(d):
        return dict(pairs=0, people=0)
    each = {m: per_person(d, m).set_index("user")[m] for m in ("FlexOnce", without, *also)}
    return dict(pairs=len(d), wrists=int(d.hand.nunique()), people=int(d.user.nunique()), methods={m: _ci(v) for m, v in each.items()}, gain=compare(each["FlexOnce"], each[without]))


def _where_needed(raw: Raw, wears: pd.DataFrame, dead: np.ndarray) -> dict:
    """Nothing is simulated here: what two steps are worth in the pairs of wears where they had something to do.

    How far apart the band really sat is known only from the fingerprints. If they were wrong, turning the ring back would do harm.
    """
    nets = [n + tag for n in NETS.values() for tag in ("", ALL_TURNS) if n + tag in raw.tables]
    d = pd.DataFrame({m: _pairs(raw, m) for m in ("FlexOnce", "without turning back", "without dead-electrode repair", *nets)}).dropna().reset_index()
    a, b = d.teach.values, d.test.values
    apart = np.abs((wears.turn.values[b] - wears.turn.values[a] + 8) % 16 - 8)
    apart[wears.mirrored.values[b] != wears.mirrored.values[a]] = 8  # found the wrong way round (very rare)
    gone = dead[a] | dead[b]
    return dict(
        sizes=[dict(electrodes=float(k), pairs=len(g), FlexOnce=float(g.FlexOnce.mean()), without=float(g["without turning back"].mean())) for k, g in d.groupby(apart)],
        position={k: _group(d[ok], "without turning back", nets) for k, ok in (("the same place", apart < 0.25), ("half an electrode apart", (apart > 0.25) & (apart < 0.75)), ("one electrode or more apart", apart > 0.75))},
        contact={k: _group(d[ok], "without dead-electrode repair") for k, ok in (("all electrodes worked in both wears", ~gone), ("an electrode without contact in at least one of them", gone))},
    )


def other_day(d: pd.DataFrame) -> list[dict]:
    """People whose wears were on different days, one by one, because there are too few for an average.

    ``d``: accuracy of every ordered pair of wears with the columns user, hand, accuracy, hours (between the two wears).
    """
    out = []
    for _, g in d.groupby("user"):
        far, near = g[g.hours > 12], g[g.hours <= 12]
        if len(far):
            out.append(dict(hours=float(far.hours.median()), pairs=len(far), accuracy=float(per_person(far).accuracy.iloc[0]), same_day_pairs=len(near), same_day=float(per_person(near).accuracy.iloc[0]) if len(near) else None))
    return sorted(out, key=lambda v: v["hours"])


def _turned(raw: Raw) -> dict:
    """The band turned in software by one electrode or more, all the way round: every method on average, and FlexOnce against each other one."""
    each = {}
    for m, t in raw.tables.items():
        c = t.get("careless", ())
        if len(c):
            c = c[(c.who == "test") & (c.turned != 0)]
            c = c[~c.mirrored.astype(bool)] if "mirrored" in c else c
            if c.turned.nunique() == 15:  # the networks of the study were only turned by up to four electrodes
                each[m] = per_person(c).set_index("user").accuracy
    return dict(methods={m: _ci(v) for m, v in each.items()}, FlexOnce_better={m: compare(each["FlexOnce"], v) for m, v in each.items() if m != "FlexOnce"})


def _fewer_electrodes(raw: Raw) -> dict[int, dict]:
    """The average over the layouts with the same number of electrodes, and what it costs."""
    path, best, out = raw.out / "raw" / "followup" / "electrodes.pkl", raw.people("FlexOnce"), {}
    if path.exists():
        for n, d in pd.concat(pickle.loads(path.read_bytes())).groupby("electrodes"):
            v = per_person(d).set_index("user").accuracy
            out[int(n)] = dict(**_ci(v), layouts=[float(per_person(g).accuracy.mean()) for _, g in d.groupby("start")], less=compare(v, best))
    return out


def _shortcuts(raw: Raw, confusion: np.ndarray) -> dict:
    """Two things other than the hand that could give a sign away: the time within its recording, and the recording itself."""
    path = raw.out / "raw" / "followup" / "time.pkl"
    d = pickle.loads(path.read_bytes()) if path.exists() else ()
    recording = np.array([next(k for k, names in ORDER.items() if g in names) for g in SIGNS])
    same = recording[:, None] == recording
    return dict(time={str(n): dict(pairs=len(g), **_ci(per_person(g).accuracy)) for n, g in d.groupby("n")} if len(d) else {},
                same_recording=float(confusion[same & ~np.eye(len(SIGNS), dtype=bool)].mean()), other_recording=float(confusion[~same].mean()))


def _sides(raw: Raw) -> dict[str, dict]:
    """One example, other wear, for the left and for the right wrists."""
    a = raw.tables["FlexOnce"]["accuracy"]
    a = a[(a.who == "test") & (a.n == 1) & ~a.same]
    return {k: _ci(per_person(g).accuracy) for k, g in a.groupby(a.hand.str.rsplit("_", n=1).str[1])}


def _seeds(raw: Raw) -> dict[str, list[float]]:
    """The average accuracy of every network for each of its random starting points."""
    out = {}
    for m, t in raw.tables.items():
        a = t["accuracy"]
        if "seed" in a:
            a = a[(a.who == "test") & (a.n == 1) & ~a.same]
            out[m] = [float(per_person(g).accuracy.mean()) for _, g in a.groupby("seed")]
    return out


def found_at(curve: dict, per_hour: float) -> float:
    """The share of signs that is found when the threshold gives exactly this many false activations per hour."""
    return float(np.interp(per_hour, curve["false"][::-1], curve["found"][::-1]))


def summarize(out: Path, folder: Path) -> dict:
    raw = Raw(out)
    main = raw.tables["FlexOnce"]
    s: dict = {"complete": raw.complete, "methods": {}, "published": benchmark.PUBLISHED}
    for name, t in raw.tables.items():
        m = s["methods"][name] = {}
        a = t["accuracy"]
        for same, tag in ((False, "other wear"), (True, "same wear")):
            for n in sorted(a.n[(a.same == same) & (a.who == "test")].unique()):
                m[f"{tag}, {n}"] = _ci(raw.people(name, n, same))
        if "always on" in t and len(t["always on"]):
            m["always on"] = _always_on(t["always on"])
        if "sure" in t and len(t["sure"]):
            m["sure"] = _sure(t["sure"])
        if "careless" in t and len(t["careless"]):
            c = t["careless"]
            c = c[c.who == "test"]
            c = c.assign(mirrored=c.mirrored if "mirrored" in c else False)
            p = per_person(c, by=("mirrored", "turned"))
            m["careless"] = [dict(mirrored=bool(k[0]), turned=int(k[1]), **_ci(g.accuracy)) for k, g in p.groupby(["mirrored", "turned"])]

    # the people and what was tested
    a = main["accuracy"]
    a = a[(a.who == "test") & (a.n == 1) & ~a.same]
    design = pickle.loads((out / "raw" / "folds.pkl").read_bytes())["design"]
    s["study"] = dict(test_people=int(a.user.nunique()), test_hands=int(a.hand.nunique()), wear_pairs=len(a), design_people=len(design), folds=int(a.fold.nunique()),
                      chance=float((1 / a.signs).groupby(a.user).mean().mean()), all_five=float((a.signs == 5).mean()))
    wears = pd.read_csv(folder / "wears.csv.gz")
    rec = pd.read_csv(folder / "recordings.csv.gz")
    dead = np.load(folder / "wears.npz")["dead"][:, 0].any(1)
    lost = rec.lost_ms if "lost_ms" in rec else pd.Series(0, rec.index)
    s["data"] = dict(people=int(rec.user.nunique()), recordings=len(rec), hours=float(rec.frames.sum() / 180000), wears=len(wears), with_dead_electrodes=float(dead.mean()),
                     with_gaps=float((lost > 0).mean()), lost_share=float(lost.sum() / rec.frames.sum() / 20))
    minutes = np.abs(wears.start.values[a.test] - wears.start.values[a.teach]) / 60
    s["study"]["minutes_apart"] = dict(median=float(np.median(minutes)), low=float(np.quantile(minutes, 0.05)), high=float(np.quantile(minutes, 0.95)))
    win = pd.read_csv(folder / "windows.csv.gz", usecols=["wear", "kind"])
    s["study"]["sign_windows"] = int((win.kind[win.wear.isin({*a.teach, *a.test})] == "sign").sum())
    s["signs"] = {g: _ci(per_person(a.dropna(subset=[g]), g)[g]) for g in SIGNS}
    c = pd.DataFrame(main["confusion"])
    tables = np.stack(c.table[c.who == "test"].values).sum(0)
    s["confusion"] = (tables / np.maximum(tables.sum(1, keepdims=True), 1e-9)).round(4).tolist()
    s["shortcuts"] = _shortcuts(raw, np.array(s["confusion"]))
    best = raw.people("FlexOnce")
    s["spread"] = dict(lowest=float(best.min()), quarter=float(best.quantile(0.25)), median=float(best.median()), three_quarters=float(best.quantile(0.75)), highest=float(best.max()), over_80=int((best >= 0.8).sum()), below_40=int((best < 0.4).sum()))

    # comparisons on the same people
    others = [m for m in ("signal features", *NETS.values()) if m in raw.tables]
    tests = {m: compare(best, raw.people(m)) for m in others}
    for m, p in zip(others, holm([tests[m]["p"] for m in others])):
        tests[m]["p_holm"] = p
    s["main questions"] = tests
    before = opened_before()
    new, old = best.index[~best.index.isin(list(before))], best.index[best.index.isin(list(before))]
    if len(new):
        s["never opened"] = dict(FlexOnce=_ci(best[new]), others={m: compare(best[new], raw.people(m)[lambda v: v.index.isin(new)]) for m in others})
    if len(old):
        s["exercises opened"] = _ci(best[old])
    official = set(rec.user[rec.held_out_user & (rec.split == "test")])
    if len(official & set(best.index)):
        s["official test people"] = {f"{n}": _ci(raw.people("FlexOnce", n)[lambda v: v.index.isin(official)]) for n in (1, 5)}
    each = pd.DataFrame({f"{m}, {n}": raw.people(m, n) for m in raw.tables for n in (1, 5) if len(raw.people(m, n))})
    each.insert(0, "opened before", each.index.isin(list(before)))
    each.sample(frac=1, random_state=0).reset_index(drop=True).rename_axis("person").round(4).to_csv(out / "people.csv")
    s["steps"] = {m: compare(best, raw.people(m)) for m in RECIPES if m not in ("FlexOnce", "signal features") and m in raw.tables}
    s["networks with our steps"] = {m: compare(raw.people(m), best) for m in (f"{v} + our steps" for v in NETS.values()) if m in raw.tables}
    s["our steps in networks"] = {m: compare(raw.people(f"{m} + our steps"), raw.people(m)) for m in NETS.values() if m in raw.tables and f"{m} + our steps" in raw.tables}
    s["where needed"], s["sides"], s["seeds"] = _where_needed(raw, wears, dead), _sides(raw), _seeds(raw)
    s["turned"], s["fewer electrodes"] = _turned(raw), _fewer_electrodes(raw)
    pairs = _pairs(raw, "FlexOnce").reset_index()
    s["other day"] = other_day(pairs.assign(hours=np.abs(wears.start.values[pairs.test] - wears.start.values[pairs.teach]) / 3600))

    p = per_person(main["worn"], by=("seconds",))
    s["worn"] = {int(k): _ci(g.accuracy) for k, g in p.groupby("seconds")}
    if len(main.get("other wrist", ())):
        w = main["other wrist"]
        s["other wrist"] = {f"{k[0]} session, {k[1]}": _ci(per_person(g).accuracy) for k, g in w.groupby(["session", "n"])}
    if len(main.get("fewer people", ())):
        f = main["fewer people"]
        s["fewer people"] = {int(k): _ci(per_person(g).accuracy) for k, g in f.groupby("people")}
        s["all training people"] = float(f.of.mean())
    s["registration"] = checks.numbers(pickle.loads((out / "raw" / "checks.pkl").read_bytes()))
    s["benchmark"] = _benchmark(raw)
    s["networks"] = dict(trained=len(raw.nets), seconds=float(np.mean([n["seconds"] for n in raw.nets])) if raw.nets else 0.0, weights={name_net(n["plan"]["goal"], n["way"]): n["weights"] for n in raw.nets},
                         fronts={name_net(n["plan"]["goal"], n["way"]): n["plan"]["front"] for n in raw.nets})
    model = np.load(out / "flexonce_model.npz")
    s["model"] = dict(weights=int(model["weights"].size), kilobytes=float(model["weights"].nbytes / 1000), worn_seconds=list(dataset.WORN))
    if (out / "export.json").exists():
        s["export"] = json.loads((out / "export.json").read_text(encoding="utf-8"))
    machine = out / "machine.json"
    s["machine"] = json.loads(machine.read_text(encoding="utf-8")) if machine.exists() else {}
    (out / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    return s
