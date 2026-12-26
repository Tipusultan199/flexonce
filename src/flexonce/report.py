"""Figures and RESULTS.md, written from summary.json so that no number is ever copied by hand."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from .evaluate import GRID
from .signs import SIGNS
from .statistics import ALL_TURNS, NETS, found_at, summarize

INK, MUTED, GRID_LINE, AXIS, PALE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9a9a9a"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def _style() -> None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Segoe UI", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans") if f in installed), "sans-serif")
    strong = "semibold" if font in ("Segoe UI", "Helvetica Neue") else "bold"
    plt.rcParams.update({
        "figure.titleweight": strong, "font.family": font, "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID_LINE, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 10.5, "axes.titleweight": strong, "axes.titlelocation": "left", "axes.titlepad": 8,
        "legend.frameon": False, "legend.fontsize": 9, "savefig.dpi": 200, "axes.unicode_minus": True, "figure.facecolor": "white", "lines.linewidth": 2, "lines.solid_capstyle": "round",
    })


def _figure(width: float, height: float, title: str, subtitle: str, handles: list | None = None):
    """An empty figure with a band on top for the title, the subtitle and, if given, one legend row."""
    band = 0.78 if handles else 0.55  # inches
    whole = height + band
    fig = plt.figure(figsize=(width, whole), layout="constrained")
    fig.get_layout_engine().set(rect=(0.012, 0.02, 0.976, 1 - band / whole - 0.03), w_pad=0.05, h_pad=0.04)
    left = 0.14 / width
    fig.text(left, 1 - 0.12 / whole, title, fontsize=13, fontweight=plt.rcParams["figure.titleweight"], va="top")
    fig.text(left, 1 - 0.38 / whole, subtitle, fontsize=9.5, color=MUTED, va="top")
    if handles:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left, 1 - 0.56 / whole), ncols=len(handles), borderaxespad=0, borderpad=0, handlelength=1.6, columnspacing=1.8)
    return fig


def _key(color: str, label: str, marker: str = "", line: str = "-") -> Line2D:
    return Line2D([], [], color=color, label=label, marker=marker, ls=line, lw=2, ms=8, mec="white", mew=1.5)


def _percent(ax, axis: str = "y") -> None:
    getattr(ax, f"{axis}axis").set_major_formatter(lambda v, _: f"{round(100 * v, 2):g}%")


def _save(fig, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png")
    plt.close(fig)


def fig_main(s: dict, folder: Path) -> None:
    """For every kind of input: compared directly, and with the steps of FlexOnce."""
    rows = [("Signal numbers", "no network", "signal features", "FlexOnce")]
    rows += [({"classes": "Exercise network", "pose": "Pose network", "contrast": "Contrastive network", "match": "Matching network"}[g], {"classes": "knows the training exercises", "pose": "estimates the hand pose", "contrast": "links EMG with hand pose", "match": "links two wears"}[g], NETS[g], NETS[g] + " + our steps") for g in NETS if NETS[g] in s["methods"]]
    keys = [_key(PALE, "compared directly", "o", ""), _key(BLUE, "with the FlexOnce steps", "o", "")]
    fig = _figure(8, 0.62 * len(rows) + 0.7, "A new hand sign from one example of two seconds", f"Right answers among five new signs after the band was taken off and put on again, {s['study']['test_people']} new people", keys)
    ax = fig.add_subplot()
    for i, (name, what, a, b) in enumerate(rows):
        for m, color in ((a, PALE), (b, BLUE)):
            v = s["methods"].get(m, {}).get("other wear, 1")
            if v:
                ax.plot([v["low"], v["high"]], [i, i], color=color, lw=2, alpha=0.55, zorder=2)
                ax.plot(v["mean"], i, "o", ms=11, color=color, mec="white", mew=1.5, zorder=3)
                ax.annotate(f"{100 * v['mean']:.1f}%", (v["mean"], i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9.5, color=INK if color == BLUE else MUTED)
        ax.annotate(name, (0, i), xycoords=("axes fraction", "data"), xytext=(-158, 2), textcoords="offset points", fontsize=10.5, color=INK, va="bottom")
        ax.annotate(what, (0, i), xycoords=("axes fraction", "data"), xytext=(-158, -1), textcoords="offset points", fontsize=8.5, color=MUTED, va="top")
    ax.axvline(s["study"]["chance"], color=MUTED, lw=1.5, ls=(0, (4, 2.7)))
    ax.annotate("guessing", (s["study"]["chance"], len(rows) - 0.55), xytext=(4, 0), textcoords="offset points", fontsize=8.5, color=MUTED)
    ax.set_ylim(len(rows) - 0.45, -0.65)
    shown = [v for _, _, a, b in rows for m in (a, b) if (v := s["methods"].get(m, {}).get("other wear, 1"))]
    ax.set_xlim(np.floor(20 * min(s["study"]["chance"], *(v["low"] for v in shown)) - 0.5) / 20, np.ceil(20 * max(v["high"] for v in shown) + 0.2) / 20)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    _percent(ax, "x")
    _save(fig, folder, "main")


def fig_careless(s: dict, folder: Path) -> None:
    """On the left the band is turned in software, on the right are the real wears that sat differently."""
    lines = [("FlexOnce", BLUE, "FlexOnce finds the position"), ("without turning back", PALE, "without this step"), (NETS["contrast"], ORANGE, "network, trained with small turns")]
    lines += [(m, AQUA, "network, trained with all turns") for m in s["methods"] if m.endswith(ALL_TURNS)]
    lines = [r for r in lines if "careless" in s["methods"].get(r[0], {})]
    real = {k: v for k, v in s.get("where needed", {}).get("position", {}).items() if v["pairs"]}
    fig = _figure(9.6 if real else 8, 3.3, "The band may be put on in any position", "Right answers after one example of every sign, in a later wear. Network: the contrastive one", [_key(c, n) for _, c, n in lines])
    left, *right = fig.subplots(1, 1 + bool(real), sharey=True, squeeze=False, width_ratios=[2.1, 1] if real else [1])[0]
    for m, color, _ in lines:
        c = {v["turned"]: v for v in s["methods"][m]["careless"] if not v["mirrored"]}
        c.setdefault(0, s["methods"][m]["other wear, 1"])
        x = sorted(c)
        left.fill_between([22.5 * k for k in x], [c[k]["low"] for k in x], [c[k]["high"] for k in x], color=color, alpha=0.13, lw=0)
        left.plot([22.5 * k for k in x], [c[k]["mean"] for k in x], color=color, marker="o", ms=6, mec="white", mew=1)
    left.set_xticks(np.arange(-135, 181, 45), [f"{v:g}°" for v in np.arange(-135, 181, 45)])
    left.set(ylim=(0, 1), title="Turned in software (simulated)", xlabel="how far the band is turned around the wrist (180° = upside down)")
    _percent(left)
    for ax in right:
        ax.set_title("Real wears, nothing simulated")
        for k, (m, color, _) in enumerate(lines):
            x = np.arange(len(real)) + min(0.2, 0.5 / max(len(lines) - 1, 1)) * (k - (len(lines) - 1) / 2)
            v = [g["methods"][m] for g in real.values()]
            ax.vlines(x, [q["low"] for q in v], [q["high"] for q in v], color=color, lw=2, alpha=0.55)
            ax.plot(x, [q["mean"] for q in v], "o", color=color, ms=8, mec="white", mew=1.2)
        names = {"the same place": "same\nplace", "half an electrode apart": "half an\nelectrode", "one electrode or more apart": "one or\nmore"}
        ax.set_xticks(range(len(real)), [f"{names[k]}\n({g['pairs']} pairs)" for k, g in real.items()], fontsize=9)
        ax.set(xlim=(-0.5, len(real) - 0.5), xlabel="how far apart the band sat in two wears")
        ax.grid(False, axis="x")
    for ax in (left, *right):
        ax.axhline(s["study"]["chance"], color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1.5)
    left.annotate("guessing", (0, s["study"]["chance"]), xytext=(0, -5), textcoords="offset points", fontsize=8.5, color=MUTED, ha="center", va="top")
    _save(fig, folder, "any_position")


def fig_more(s: dict, folder: Path) -> None:
    main = s["methods"]["FlexOnce"]
    fig = _figure(10, 6.2, "What the accuracy depends on", f"FlexOnce, {s['study']['test_people']} new people; one example unless stated otherwise; bands are 95% intervals over people")
    ax = fig.subplots(2, 3)

    def line(a, x, v, color=BLUE, label=None, place=(6, 0)):
        a.fill_between(x, [q["low"] for q in v], [q["high"] for q in v], color=color, alpha=0.14, lw=0)
        a.plot(x, [q["mean"] for q in v], color=color, marker="o", ms=7, mec="white", mew=1.2)
        if label:
            a.annotate(label, (x[-1], v[-1]["mean"]), xytext=place, textcoords="offset points", fontsize=8.5, color=MUTED, ha="right")

    a = ax[0, 0]
    for tag, color, label, place in (("same wear", AQUA, "same wear", (0, -17)), ("other wear", BLUE, "put on again", (0, -17))):
        n = [k for k in (1, 2, 3, 5) if f"{tag}, {k}" in main]
        line(a, n, [main[f"{tag}, {k}"] for k in n], color, label, place)
    a.set(title="Number of examples", xlabel="examples of 2 seconds", xticks=[1, 2, 3, 5])
    a = ax[0, 1]
    if s.get("fewer people"):
        k = sorted(int(v) for v in s["fewer people"])
        f = {int(q): v for q, v in s["fewer people"].items()}
        whole = round(s["all training people"])
        line(a, [*k, whole], [*[f[q] for q in k], main["other wear, 1"]])
        a.set(xscale="log", xticks=[*k, whole], xticklabels=[*k, whole])
        a.minorticks_off()
    a.set(title="People it learned from", xlabel="training people")
    a = ax[0, 2]
    w = {int(k): v for k, v in s["worn"].items()}
    x = sorted(w)
    line(a, x, [w[k] for k in x])
    a.set(title="Time worn before", xlabel="seconds", xscale="log", xticks=x, xticklabels=x)
    a.minorticks_off()
    a = ax[1, 0]
    c = main["sure"]["curve"]
    a.plot(c["answered"], c["right"], color=BLUE)
    a.set(title="If it may stay silent when unsure", xlabel="share of moments with an answer", xlim=(1.06, 0.1), xticks=[1, 0.8, 0.6, 0.4, 0.2])
    _percent(a, "x")
    for q in ax.flat[:4]:
        q.set_ylim(0.2, 1.0)
        _percent(q)
    a = ax[1, 1]
    if "always on" in main:
        for m, color, label in (("FlexOnce", BLUE, "FlexOnce"), ("signal features", PALE, "signal numbers")):
            for k, dash in (("curve 5", "-"), ("curve 1", (0, (3, 2)))):
                if "always on" in s["methods"].get(m, {}):
                    v = s["methods"][m]["always on"][k]
                    ok = np.array(v["false"]) > 0.3
                    a.plot(np.array(v["false"])[ok], np.array(v["found"])[ok], color=color, ls=dash)
                    if k == ("curve 5" if color == BLUE else "curve 1"):  # above the upper blue line, below the lower gray one
                        i = int(np.argmin(np.abs(np.array(v["false"]) - (40 if color == BLUE else 95))))
                        a.annotate(label, (v["false"][i], v["found"][i]), xytext=(-4, 7) if color == BLUE else (0, -43), textcoords="offset points", fontsize=8.5, color=MUTED, ha="right", va="bottom" if color == BLUE else "top")
        a.set(xscale="log", xlim=(0.5, 100), ylim=(0, 1), xticks=[1, 3, 10, 30, 100], xticklabels=[1, 3, 10, 30, 100])
        a.minorticks_off()
        _percent(a)
    a.set(title="Always listening", xlabel="false activations per hour of daily life")
    a.annotate("lines: 5 examples, dashed: 1", (0, 1), xycoords="axes fraction", xytext=(6, -8), textcoords="offset points", fontsize=8.5, color=MUTED, va="top")
    a = ax[1, 2]
    t = np.array(s["confusion"])
    a.imshow(t, cmap=BLUES, vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            a.text(j, i, f"{100 * t[i, j]:.0f}", ha="center", va="center", fontsize=9, color="white" if t[i, j] > 0.45 else INK)
    a.set(title="Which signs are mixed up (%)", xticks=range(5), xticklabels=SIGNS, yticks=range(5), yticklabels=SIGNS, xlabel="answer")
    a.tick_params(labelsize=8.5)
    a.grid(False)
    a.spines[:].set_visible(False)
    _save(fig, folder, "more")


def _p(v: float) -> str:
    return "< 0.001" if v < 0.001 else f"{v:.3f}"


def _pc(v: dict) -> str:
    return f"{100 * v['mean']:.1f}% ({100 * v['low']:.1f} to {100 * v['high']:.1f})"


def _diff(v: dict) -> str:
    return f"{100 * v['difference']:+.1f} points ({100 * v['low']:+.1f} to {100 * v['high']:+.1f})"


def tables(s: dict) -> str:
    m, main, st, d, r = s["methods"], s["methods"]["FlexOnce"], s["study"], s["data"], s["registration"]
    t = ["# Results", "", "Made by `flexonce report` from the result files; no number here was typed by hand.", ""]
    if not s["complete"]:
        t += ["**The comparison networks are not (all) trained yet. This is an intermediate report.**", ""]
    t += [f"{st['test_people']} test people ({st['test_hands']} wrists, {st['wear_pairs']} ordered pairs of wears), {st['folds']} folds; {st['design_people']} other people were used for all design choices and are not in any number below. "
          f"Data: {d['recordings']:,} recordings, {d['hours']:.0f} hours, {d['wears']:,} wears; {100 * d['with_dead_electrodes']:.0f}% of the wears have electrodes without contact. In {100 * d['with_gaps']:.0f}% of the recordings the band lost short pieces of signal ({100 * d['lost_share']:.2f}% of all time). Guessing gives {100 * st['chance']:.0f}%. Intervals: 95% over people." + (f" The two wears of a pair started {st['minutes_apart']['median']:.0f} minutes apart ({st['minutes_apart']['low']:.0f} to {st['minutes_apart']['high']:.0f} minutes in 90% of the pairs), and {st['sign_windows']:,} windows of the new signs were used." if "minutes_apart" in st else ""), "",
          "## Five new signs, band taken off and put on again", "", "| Method | 1 example | 5 examples | same wear, 1 example |", "|---|---|---|---|"]
    order = ["FlexOnce", "signal features", *NETS.values(), *(f"{v} + our steps" for v in NETS.values())]
    for k in [k for k in order if k in m]:
        t.append(f"| {'**FlexOnce**' if k == 'FlexOnce' else k} | {_pc(m[k]['other wear, 1'])} | {_pc(m[k]['other wear, 5']) if 'other wear, 5' in m[k] else ''} | {_pc(m[k]['same wear, 1']) if 'same wear, 1' in m[k] else ''} |")
    t += ["", "## Main questions: is FlexOnce better than ... ?", "", "One example, other wear, same people. p from random sign flips, corrected for the number of rows (Holm).", "", "| Compared with | Difference | People for whom FlexOnce is better | p |", "|---|---|---|---|"]
    t += [f"| {k} | {_diff(v)} | {v['better']} of {v['people']} | {_p(v['p_holm'])} |" for k, v in s["main questions"].items()]
    q = s.get("never opened")
    if q:
        t += ["", f"Only the {q['FlexOnce']['people']} people whose signals had never been opened before this study: {_pc(q['FlexOnce'])}." + "".join(f" {_diff(v)} against {k}{';' if i < len(q['others']) - 1 else '.'}" for i, (k, v) in enumerate(q["others"].items()))]
    if "exercises opened" in s:
        t += ["", f"The {s['exercises opened']['people']} people whose exercises (not their new signs) were used while the method was designed: {_pc(s['exercises opened'])}."]
    if "official test people" in s:
        t += ["", f"Only the {s['official test people']['1']['people']} official test people of the dataset: {_pc(s['official test people']['1'])} with one example, {_pc(s['official test people']['5'])} with five."]
    t += ["", "## What each step is worth", "", "| FlexOnce ... | Accuracy | FlexOnce is better by |", "|---|---|---|"]
    t += [f"| {k} | {_pc(m[k]['other wear, 1'])} | {_diff(v)} |" for k, v in s["steps"].items()]
    if s["networks with our steps"]:
        t += ["", "## What the same steps do for a network", "", "One example, other wear. *As usual*: random turns of the ring during training, vectors compared directly. *With our steps*: the ring is turned back first, and the last layer goes through steps 3 and 4 of the method.", "",
              "| Network | As usual | With our steps | Our steps add | Then compared with FlexOnce |", "|---|---|---|---|---|"]
        for k, v in s["networks with our steps"].items():
            n = k.removesuffix(" + our steps")
            add = s.get("our steps in networks", {}).get(n)
            t.append(f"| {n} | {_pc(m[n]['other wear, 1']) if n in m else ''} | {_pc(m[k]['other wear, 1'])} | {_diff(add) if add else ''} | {_diff(v)} |")
        if any(len(v) > 1 for v in s.get("seeds", {}).values()):
            t += ["", f"Every network was trained {max(len(v) for v in s['seeds'].values())} times from different random starting points. The averages of these runs differ by at most {100 * max(max(v) - min(v) for v in s['seeds'].values()):.1f} points."]
    turned = {k: {c["turned"]: c["mean"] for c in v["careless"] if not c["mirrored"]} for k, v in m.items() if "careless" in v}
    if turned:
        t += ["", "## Turned all the way round (simulated)", "", "The band of the later wear is turned in software. One example, right answers; both directions are averaged. The networks of the study saw random turns of up to 1.4 electrodes (32°) during training, about as in emg2pose (one electrode).", "",
              "| Method | not turned | 22.5° | 45° | 67.5° | 90° | 135° | 180° | average of all turns |", "|---|---|---|---|---|---|---|---|---|"]
        for k, v in turned.items():
            cells = ["" if not set(q) & set(v) else f"{100 * np.mean([v[a] for a in q if a in v]):.1f}%" for q in ((1, -1), (2, -2), (3, -3), (4, -4), (6, -6), (8,))]
            whole = s.get("turned", {}).get("methods", {}).get(k)
            t.append(f"| {'**FlexOnce**' if k == 'FlexOnce' else k} | {100 * m[k]['other wear, 1']['mean']:.1f}% | {' | '.join(cells)} | {_pc(whole) if whole else ''} |")
        for k, v in s.get("turned", {}).get("FlexOnce_better", {}).items():
            if k.endswith(ALL_TURNS):
                t += ["", f"*{k.removesuffix(ALL_TURNS).capitalize()}, all turns*: the network that was best as usual on the design people, trained again with random turns all the way round, and twice as long. It was added after the results of the study were known. FlexOnce minus this network, over all turns: {_diff(v)}. FlexOnce is better for {v['better']} of {v['people']} people."]
    w = s.get("where needed")
    if w:
        also = [k for k in m if k == NETS["contrast"] or k.endswith(ALL_TURNS)]
        t += ["", "## Real wears that sat differently (nothing simulated)", "", "How far apart the band sat in the two wears is known only from the fingerprints. If they were wrong, turning the ring back would lower the accuracy.", "",
              "| " + " | ".join(["The band sat ...", "Pairs of wears", "People", "FlexOnce", "without turning back", "Turning back adds", *also]) + " |", "|" + "---|" * (6 + len(also))]
        for k, g in w["position"].items():
            if g["pairs"]:
                q = g["methods"]
                t.append("| " + " | ".join([k, str(g["pairs"]), str(g["people"]), _pc(q["FlexOnce"]), _pc(q["without turning back"]), _diff(g["gain"]), *(_pc(q[a]) for a in also)]) + " |")
        t += ["", "Every distance that was found, in electrodes (22.5° each). 8 also stands for a band that was found the wrong way round. These are averages over pairs of wears, not over people. Where the signs are recognized only without this step, the distance was found wrongly.", "",
              "| Distance | Pairs of wears | FlexOnce | without turning back |", "|---|---|---|---|"]
        t += [f"| {v['electrodes']:g} | {v['pairs']} | {100 * v['FlexOnce']:.0f}% | {100 * v['without']:.0f}% |" for v in w["sizes"]]
        t += ["", "| Electrodes | Pairs of wears | People | FlexOnce | without dead-electrode repair | The repair adds |", "|---|---|---|---|---|---|"]
        t += [f"| {k} | {g['pairs']} | {g['people']} | {_pc(g['methods']['FlexOnce'])} | {_pc(g['methods']['without dead-electrode repair'])} | {_diff(g['gain'])} |" for k, g in w["contact"].items() if g["pairs"]]
    if s.get("other day"):
        t += ["", "## Another day", "", f"Only {len(s['other day'])} of the {st['test_people']} people put the band on again on another day, so these are single cases and not a result.", "", "| Time between the wears | Pairs of wears | FlexOnce | The same person within one day |", "|---|---|---|---|"]
        for v in s["other day"]:
            after = f"{v['hours'] / 24:.0f} days" if v["hours"] > 72 else f"{v['hours']:.0f} hours"
            near = "no such pair" if v["same_day"] is None else f"{100 * v['same_day']:.0f}% ({v['same_day_pairs']} pairs)"
            t.append(f"| {after} | {v['pairs']} | {100 * v['accuracy']:.0f}% | {near} |")
    c = s.get("shortcuts")
    if c:
        t += ["", "## Shortcut check", "", "The signs were always shown in the same order, about 20 seconds each, in two recordings. Two things other than the hand could give them away.", ""]
        if c["time"]:
            t += [f"- *The time within a recording.* A recording of free movement, which has no order, was cut into four blocks of 20 seconds, and these were treated like four signs: taught in one wear, searched for in another. Right answers: {_pc(c['time']['1'])} with one example, {_pc(c['time']['5'])} with five. Guessing gives 25% ({c['time']['1']['people']} people, {c['time']['1']['pairs']} ordered pairs of wears). Added after the results of the study were known."]
        t += [f"- *The recording itself.* Then signs from the same recording would be mixed up more often. A sign was taken for a certain other sign of the same recording in {100 * c['same_recording']:.1f}% of the moments, and for a certain sign of the other recording in {100 * c['other_recording']:.1f}%."]
    if s.get("fewer electrodes"):
        t += ["", "## Fewer electrodes", "", "The whole method again with only some of the 16 electrodes, evenly spread around the wrist: position, dead electrodes, what is usual, and the learned comparison. One example, other wear, average over all layouts. Neighbours are compared only up to a distance of three places of the original ring, so 8 electrodes compare with the next one and 4 electrodes with none. Added after the results of the study were known.", "",
              "| Electrodes | Accuracy | Compared with all 16 |", "|---|---|---|", f"| 16 | {_pc(main['other wear, 1'])} | |"]
        t += [f"| {n} | {_pc(v)} | {_diff(v['less'])} |" for n, v in sorted(s["fewer electrodes"].items(), key=lambda q: -int(q[0]))]
    t += ["", "## Self-registration (no hand signs needed for these checks)", "", "| Check | Result |", "|---|---|",
          f"| Band turned in software by a known amount (full circle): found exactly | {100 * r['put_on_exact']:.1f}% of {r['put_on']} |", f"| Band also worn the wrong way round (mirrored in software): found exactly | {100 * r['mirrored_exact']:.1f}% of {r['mirrored']} |",
          f"| Three real wears: turn A to C equals A to B plus B to C, within half an electrode | {100 * r['loops_half']:.1f}% of {r['loops']} (exactly: {100 * r['loops_exact']:.1f}%) |",
          f"| Real wears that sit half an electrode / one or more electrodes off | {100 * r['turned_half']:.0f}% / {100 * r['turned_one']:.0f}% |",
          *(f"| Position after {k} seconds equals the position from the whole wear, within half an electrode | {100 * v:.1f}% |" for k, v in r["seconds"].items() if int(k) in (10, 60)),
          *(f"| Who is wearing it? Right person among {v['among']} ({k} wrists) | {100 * v['right']:.1f}% |" for k, v in r["who"].items())]
    t += ["", "## Other conditions (one example)", "", "| Condition | Accuracy |", "|---|---|"]
    t += [f"| {k.capitalize()} wrists | {_pc(v)} |" for k, v in s.get("sides", {}).items()]
    t += [f"| Band worn for {k} seconds before | {_pc(v)} |" for k, v in s["worn"].items()]
    t += [f"| Taught on one wrist, used on the other ({k.replace(', 1', ', 1 example').replace(', 5', ', 5 examples')}) | {_pc(v)} |" for k, v in s.get("other wrist", {}).items()]
    t += [f"| Comparison learned from {k} people | {_pc(v)} |" for k, v in s.get("fewer people", {}).items()]
    t += [f"| Answers only the surest {100 * float(k):.0f}% of the moments (set on the design people; it answered {100 * v['answered']['mean']:.0f}%) | {_pc(v['right'])} |" for k, v in main["sure"].items() if k not in ("curve", "1")]
    if "always on" in main:
        t += ["", "## Always listening during everyday activities", "", f"{main['always on']['people']} people, {main['always on']['hours']:.0f} hours of coffee making, chess, doorknobs, pointing and gesturing. One taught sign at a time.", "",
              "Share of the signs that is found if the threshold gives exactly 5 false activations per hour (read from the curves of the test people, so this only compares the methods):", "", "| Method | 1 example | 5 examples |", "|---|---|---|"]
        t += [f"| {'**FlexOnce**' if k == 'FlexOnce' else k} | {100 * found_at(m[k]['always on']['curve 1'], 5):.0f}% | {100 * found_at(m[k]['always on']['curve 5'], 5):.0f}% |" for k in order if "always on" in m.get(k, {})]
        t += ["", "<details><summary>With thresholds that were set on the design people, as a product would have to do it</summary>", "", "| Method | Examples | Allowed per hour | Counted per hour | Signs found |", "|---|---|---|---|---|"]
        for k in [k for k in order if "always on" in m.get(k, {})]:
            for key, v in m[k]["always on"].items():
                if " at " in key:
                    n, rate = key.split(" at ")
                    t.append(f"| {k} | {n} | {rate} | {v['false_per_hour']['mean']:.1f} | {_pc(v['found'])} |")
        t += ["", "</details>"]
    if s["benchmark"]:
        t += ["", "## Four unseen recording types (benchmark of Apple's CPEP paper)", "", "The protocol of the paper: windows of 2 seconds without overlap, a linear classifier fitted with 12 official validation people (3 more for its settings) and tested on the 20 official test people, accuracy averaged over the classes. Guessing gives 25%. There is no example from the wearer, so this is not what FlexOnce is made for. The published numbers are copied from the paper; its model was not run here. FlexOnce and the networks with our steps also use unlabeled movement of the same wear, the others do not.", "",
              "| Numbers given to the classifier | Average accuracy over the four classes |", "|---|---|", f"| published: CPEP, linear probe / without fitting | {100 * s['published']['linear probe']:.1f}% / {100 * s['published']['without fitting']:.1f}% |"]
        t += [f"| {k} | {100 * v['accuracy']:.1f}% ({100 * v['low']:.1f} to {100 * v['high']:.1f}) |" for k, v in s["benchmark"].items()]
    q = s["spread"]
    t += ["", "## Differences between people", "", f"Lowest {100 * q['lowest']:.0f}%, middle half {100 * q['quarter']:.0f} to {100 * q['three_quarters']:.0f}%, highest {100 * q['highest']:.0f}%. {q['over_80']} of {st['test_people']} people reach 80%, {q['below_40']} stay below 40%.", "",
          "Accuracy per sign (average over people): " + ", ".join(f"{k} {100 * v['mean']:.0f}%" for k, v in s["signs"].items()) + ".", "", "## The computer", "", "| | |", "|---|---|", *(f"| {k} | {v} |" for k, v in s["machine"].items()),
          f"| Size of the learned comparison | {s['model']['weights']:,} numbers, {s['model']['kilobytes']:.0f} kB |",
          *(f"| One decision with {k}, one CPU core | {v['ms_median']:.2f} ms; largest difference from the study code {v['largest_difference']:.0e} |" for k, v in s.get("export", {}).get("runs", {}).items()), f"| Networks trained for the test | {s['networks']['trained']} |", ""]
    return "\n".join(t)


def report(out: Path, folder: Path) -> dict:
    s = summarize(out, folder)
    _style()
    figures = out / "figures"
    fig_main(s, figures)
    fig_careless(s, figures)
    fig_more(s, figures)
    (out / "RESULTS.md").write_text(tables(s), encoding="utf-8")
    v = s["methods"]["FlexOnce"]["other wear, 1"]
    print(f"  FlexOnce, one example, other wear: {_pc(v)}, {v['people']} people", flush=True)
    for k, q in s["main questions"].items():
        print(f"    better than {k}: {_diff(q)}, p {_p(q['p_holm'])}", flush=True)
    return s


__all__ = ["report", "tables", "GRID"]
