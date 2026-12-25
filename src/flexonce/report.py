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
from .statistics import NETS, summarize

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


def _guess(ax, value: float, text: str = "guessing") -> None:
    ax.axhline(value, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1.5)
    ax.annotate(text, (1, value), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points", fontsize=8.5, color=MUTED, va="center")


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
    lines = [("FlexOnce", BLUE, "FlexOnce: finds its position itself"), ("without turning back", PALE, "same method without this step"), (NETS["contrast"], ORANGE, "contrastive network, trained with random turns")]
    lines = [r for r in lines if "careless" in s["methods"].get(r[0], {})]
    fig = _figure(8, 3.1, "The band may be put on in any position", "Right answers after one example; the band of the later wear is turned further in software (simulated)", [_key(c, t) for _, c, t in lines])
    ax = fig.add_subplot()
    for m, color, _ in lines:
        c = {v["turned"]: v for v in s["methods"][m]["careless"] if not v["mirrored"]}
        c.setdefault(0, s["methods"][m]["other wear, 1"])
        x = sorted(c)
        ax.fill_between([22.5 * k for k in x], [c[k]["low"] for k in x], [c[k]["high"] for k in x], color=color, alpha=0.13, lw=0)
        ax.plot([22.5 * k for k in x], [c[k]["mean"] for k in x], color=color, marker="o", ms=6, mec="white", mew=1)
    _guess(ax, s["study"]["chance"])
    ax.set_xticks(np.arange(-135, 181, 45), [f"{v:g}°" for v in np.arange(-135, 181, 45)])
    ax.set_xlabel("how far the band is turned around the wrist (180° = upside down)")
    ax.set_ylim(0, 1)
    _percent(ax)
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
    a.set(title="How long the band was worn before", xlabel="seconds", xscale="log", xticks=x, xticklabels=x)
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
                        i = int(np.argmin(np.abs(np.array(v["false"]) - 40)))
                        a.annotate(label, (v["false"][i], v["found"][i]), xytext=(-4, 7) if color == BLUE else (4, -7), textcoords="offset points", fontsize=8.5, color=MUTED, ha="right" if color == BLUE else "left", va="bottom" if color == BLUE else "top")
        a.set(xscale="log", xlim=(0.5, 100), ylim=(0, 1), xticks=[1, 3, 10, 30, 100], xticklabels=[1, 3, 10, 30, 100])
        a.minorticks_off()
        _percent(a)
    a.set(title="Always listening (line: 5 examples, dashed: 1)", xlabel="false activations per hour of daily activities")
    a = ax[1, 2]
    t = np.array(s["confusion"])
    a.imshow(t, cmap=BLUES, vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            a.text(j, i, f"{100 * t[i, j]:.0f}", ha="center", va="center", fontsize=9, color="white" if t[i, j] > 0.45 else INK)
    a.set(title="Which signs are mixed up (%)", xticks=range(5), xticklabels=SIGNS, yticks=range(5), yticklabels=SIGNS, xlabel="answer")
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
          f"Data: {d['recordings']:,} recordings, {d['hours']:.0f} hours, {d['wears']:,} wears; {100 * d['with_dead_electrodes']:.0f}% of the wears have electrodes without contact. In {100 * d['with_gaps']:.0f}% of the recordings the band lost short pieces of signal ({100 * d['lost_share']:.2f}% of all time). Guessing gives {100 * st['chance']:.0f}%. Intervals: 95% over people.", "",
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
        t += ["", "## Networks that also use our steps, compared with FlexOnce", "", "| Network | Difference to FlexOnce |", "|---|---|"]
        t += [f"| {k} | {_diff(v)} |" for k, v in s["networks with our steps"].items()]
    t += ["", "## Self-registration (no hand signs needed for these checks)", "", "| Check | Result |", "|---|---|",
          f"| Band turned in software by a known amount (full circle): found exactly | {100 * r['put_on_exact']:.1f}% of {r['put_on']} |", f"| Band also worn the wrong way round (mirrored in software): found exactly | {100 * r['mirrored_exact']:.1f}% of {r['mirrored']} |",
          f"| Three real wears: turn A to C equals A to B plus B to C, within half an electrode | {100 * r['loops_half']:.1f}% of {r['loops']} (exactly: {100 * r['loops_exact']:.1f}%) |",
          f"| Real wears that sit half an electrode / one or more electrodes off | {100 * r['turned_half']:.0f}% / {100 * r['turned_one']:.0f}% |",
          *(f"| Position after {k} seconds equals the position from the whole wear, within half an electrode | {100 * v:.1f}% |" for k, v in r["seconds"].items() if int(k) in (10, 60)),
          *(f"| Who is wearing it? Right person among {v['among']} ({k} wrists) | {100 * v['right']:.1f}% |" for k, v in r["who"].items())]
    t += ["", "## Other conditions (one example)", "", "| Condition | Accuracy |", "|---|---|"]
    t += [f"| Band worn for {k} seconds before | {_pc(v)} |" for k, v in s["worn"].items()]
    t += [f"| Taught on one wrist, used on the other ({k.replace(', 1', ', 1 example').replace(', 5', ', 5 examples')}) | {_pc(v)} |" for k, v in s.get("other wrist", {}).items()]
    t += [f"| Comparison learned from {k} people | {_pc(v)} |" for k, v in s.get("fewer people", {}).items()]
    t += [f"| Answers only the surest {100 * float(k):.0f}% of the moments (set on the design people; it answered {100 * v['answered']['mean']:.0f}%) | {_pc(v['right'])} |" for k, v in main["sure"].items() if k not in ("curve", "1")]
    if "always on" in main:
        t += ["", "## Always listening during everyday activities", "", f"{main['always on']['people']} people, {main['always on']['hours']:.0f} hours of coffee making, chess, doorknobs, pointing and gesturing. One taught sign at a time. Thresholds were set on the design people.", "",
              "| Method | Examples | Allowed per hour | Counted per hour | Signs found |", "|---|---|---|---|---|"]
        for k in [k for k in order if "always on" in m.get(k, {})]:
            for key, v in m[k]["always on"].items():
                if " at " in key:
                    n, rate = key.split(" at ")
                    t.append(f"| {k} | {n} | {rate} | {v['false_per_hour']['mean']:.1f} | {_pc(v['found'])} |")
    if s["benchmark"]:
        t += ["", "## Four unseen recording types (benchmark of Apple's CPEP paper)", "", "A linear classifier fitted with the 15 official validation people, tested on the 20 official test people; no example from the wearer. This is not what FlexOnce is made for. Our numbers also use unlabeled movement of the same wear.", "",
              "| Numbers given to the classifier | Average accuracy over the four classes |", "|---|---|", f"| published: CPEP, linear probe / without fitting | {100 * s['published']['linear probe']:.1f}% / {100 * s['published']['without fitting']:.1f}% |"]
        t += [f"| {k} | {100 * v['accuracy']:.1f}% ({100 * v['low']:.1f} to {100 * v['high']:.1f}) |" for k, v in s["benchmark"].items()]
    q = s["spread"]
    t += ["", "## Differences between people", "", f"Lowest {100 * q['lowest']:.0f}%, middle half {100 * q['quarter']:.0f} to {100 * q['three_quarters']:.0f}%, highest {100 * q['highest']:.0f}%. {q['over_80']} of {st['test_people']} people reach 80%, {q['below_40']} stay below 40%.", "",
          "Accuracy per sign: " + ", ".join(f"{k} {100 * v['mean']:.0f}%" for k, v in s["signs"].items()) + ".", "", "## The computer", "", "| | |", "|---|---|", *(f"| {k} | {v} |" for k, v in s["machine"].items()),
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
