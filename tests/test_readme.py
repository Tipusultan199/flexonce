"""The numbers in README.md are typed by hand, so they are compared with the results they come from."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from flexonce.band import Band
from flexonce.statistics import ALL_TURNS, NETS, found_at

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
pytestmark = pytest.mark.skipif(not (RESULTS / "summary.json").exists(), reason="the results of the main run are not in this copy")
ROWS = {"| FlexOnce |": "FlexOnce", "| Contrastive network,": "contrastive network", "| Exercise network,": "exercise network", "| The same signal numbers,": "signal features", "| Matching network,": "matching network", "| Pose network,": "pose network"}


@pytest.fixture(scope="module")
def s():
    return json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8").replace("*", "")


def _line(text: str, start: str) -> str:
    found = [row for row in text.splitlines() if start in row]
    assert len(found) == 1, (start, len(found))
    return found[0]


def _pc(v: dict) -> str:
    return f"{100 * v['mean']:.1f}% ({100 * v['low']:.1f} to {100 * v['high']:.1f})"


def test_accuracy_table(s, readme):
    for start, name in ROWS.items():
        m = s["methods"][name]
        assert [c.strip() for c in _line(readme, start).split("|")[2:4]] == [_pc(m["other wear, 1"]), _pc(m["other wear, 5"])], name
    order = [s["methods"][n]["other wear, 1"]["mean"] for n in ROWS.values()]
    assert order == sorted(order, reverse=True)
    assert f"Tested on {s['study']['test_people']} people" in readme and f"Guessing gives {100 * s['study']['chance']:.0f}%" in readme


def test_the_five_comparisons(s, readme):
    q = s["main questions"]
    d = [100 * v["difference"] for v in q.values()]
    assert set(q) == set(ROWS.values()) - {"FlexOnce"} and all(v["p_holm"] < 0.001 and v["low"] > 0 for v in q.values())
    assert f"by {min(d):.1f} to {max(d):.1f} points with one example (p < 0.001, corrected for five tests)" in readme


def test_what_the_steps_add_to_a_network(s, readme):
    one = {m: 100 * v["other wear, 1"]["mean"] for m, v in s["methods"].items()}
    gain = [one[f"{n} + our steps"] - one[n] for n in NETS.values()]
    best = max(one[f"{n} + our steps"] for n in NETS.values())
    row = _line(readme, "The same networks gain")
    assert f"gain {min(gain):.1f} to {max(gain):.1f} points" in row and f"then reaches {best:.1f}%" in row and f"only {best - one['FlexOnce']:.1f} points more" in row


def test_the_position(s, readme):
    r, row = s["registration"], _line(readme, "The band learns from ordinary movement how it sits")
    assert f"found {100 * r['put_on_exact']:.1f}% of {r['put_on']:,} simulated turns exactly" in row and f"{100 * r['mirrored_exact']:.1f}% when it was also put on the wrong way round" in row


def test_real_wears(s, readme):
    w, row = s["where needed"], _line(readme, "It also helps in real life.")
    far, sizes = w["position"]["one electrode or more apart"], w["sizes"]
    assert f"In {far['pairs']} pairs of wears, from {far['people']} people," in row
    assert f"from {100 * far['methods']['without turning back']['mean']:.1f}% to {100 * far['methods']['FlexOnce']['mean']:.1f}%" in row and far["gain"]["low"] > 0
    lost = [v for v in sizes if v["electrodes"] > 2]
    assert f"in {sum(v['pairs'] for v in lost)} of all {s['study']['wear_pairs']} pairs" in row and all(v["FlexOnce"] < 0.4 for v in lost)
    assert all(v["FlexOnce"] > 0.6 for v in sizes if v["electrodes"] <= 2)


def test_a_network_that_learns_every_position(s, readme):
    (name,) = [m for m in s["methods"] if m.endswith(ALL_TURNS)]
    row, better = _line(readme, "Could a network simply learn every position?"), s["turned"]["FlexOnce_better"][name]
    everywhere = [round(100 * v["mean"]) for v in s["methods"][name]["careless"]]
    assert len(everywhere) == 15 and set(everywhere) == {63} and "reaches 63% in every position" in row and "stays at 63%" in readme
    assert f"{100 * better['difference']:.1f} points less than FlexOnce" in row and better["low"] > 0
    assert round(100 * s["turned"]["methods"]["FlexOnce"]["mean"]) == 75 and "FlexOnce stays at 75%" in readme


def test_also_worth_knowing(s, readme):
    b, row = s["benchmark"], _line(readme, "Apple's benchmark.")
    assert re.findall(r"[\d.]+%", row) == [f"{100 * v:.1f}%" for v in (s["published"]["linear probe"], b["contrastive network"]["accuracy"], b["contrastive network + our steps"]["accuracy"], b["FlexOnce"]["accuracy"])]
    half, row = s["methods"]["FlexOnce"]["sure"]["0.5"], _line(readme, "Silent when unsure.")
    assert f"in {100 * half['answered']['mean']:.0f}% of the moments and is right in {100 * half['right']['mean']:.1f}% of them" in row
    few, row = s["fewer people"], _line(readme, "Few people are enough.")
    assert f"from 10 people it reaches {100 * few['10']['mean']:.1f}%, from {s['all training people']:.0f} people {100 * s['methods']['FlexOnce']['other wear, 1']['mean']:.1f}%" in row
    assert f"it reaches {100 * s['other wrist']['same session, 1']['mean']:.1f}%" in _line(readme, "The other wrist.")
    half, quarter = (100 * s["fewer electrodes"][n]["mean"] for n in ("8", "4"))
    assert f"it still reaches {half:.1f}%, with 4 it reaches {quarter:.1f}%" in _line(readme, "Half the electrodes.")
    device, row = s["export"]["runs"]["ONNX Runtime"], _line(readme, "Small and fast.")
    assert f"{s['model']['weights']:,} numbers ({s['model']['kilobytes']:.0f} kB)" in row and f"takes {device['ms_median']:.1f} ms" in row


def test_not_solved_yet(s, readme):
    row = _line(readme, "Always listening.")
    at_five = {m: [found_at(s["methods"][m]["always on"][f"curve {n}"], 5) for n in (1, 5)] for m in ROWS.values()}
    one, five = at_five.pop("FlexOnce")
    assert f"finds {100 * one:.0f}% of the signs after one example and {100 * five:.0f}% after five" in row
    assert all(a < one and b < five for a, b in at_five.values())  # "more than each of the five comparisons"
    q = s["spread"]
    assert f"{q['over_80']} of the {s['study']['test_people']} people reach 80%. The lowest is at {100 * q['lowest']:.0f}%" in _line(readme, "Some people.")
    who = s["registration"]["who"]
    row = _line(readme, "Privacy.")
    assert all(f"out of {v['among']}" in row for v in who.values()) and f"in {100 * np.mean([v['right'] for v in who.values()]):.0f}% of cases" in row
    assert 20 < s["study"]["minutes_apart"]["median"] < 40  # "about half an hour"
    soon, late = s["other day"]
    assert f"{100 * soon['accuracy']:.0f}% after {soon['hours']:.0f} hours, {100 * late['accuracy']:.0f}% after {late['hours'] / 24:.0f} days" in _line(readme, "Only two people came back on another day")
    row, time = _line(readme, "confirmed only four of the five signs"), s["shortcuts"]["time"]["1"]
    assert f"In {100 * (1 - s['study']['all_five']):.0f}% of the comparisons" in row
    assert f"gets {100 * time['mean']:.1f}% right, where guessing gives 25%" in row and time["high"] < 0.27


def test_the_moving_picture_and_the_demo_page_are_there():
    for f in ("docs/demo.gif", "docs/demo.html", "docs/results/figures/main.png", "docs/results/figures/any_position.png", "docs/results/flexonce.onnx"):
        assert (ROOT / f).stat().st_size > 50_000, f


def test_the_example_runs(folder, data):
    """The Python example, word for word, with the signals of a made-up person."""
    from flexonce.archive import EMG_UNIT

    code = re.search(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.S).group(1)
    emg = np.memmap(folder / "emg.raw", np.int16, "r").reshape(-1, 16) * EMG_UNIT
    wears = data.wears[data.wears.signs]
    first, second = wears.index[wears.hand == wears.hand.iloc[0]][:2]

    def movement(i: int) -> np.ndarray:
        r = data.recordings[(data.recordings.wear == data.wears.wear[i]) & (data.recordings.group == "practice")]
        return np.concatenate([emg[a * 20 : (a + n) * 20] for a, n in zip(r["at"], r.frames)])

    def sign(i: int, label: int) -> np.ndarray:
        k = data.windows[(data.windows.wear == i) & (data.windows.kind == "sign") & (data.windows.label == label)].iloc[2]
        a = (data.recordings["at"].values[k.rec] + k.start) * 20
        return emg[a : a + 2044]

    from flexonce.signs import SIGNS

    peace, shaka = SIGNS.index("peace"), SIGNS.index("shaka")
    found = dict(ordinary_movement=movement(first), two_seconds=sign(first, peace), two_other_seconds=sign(first, shaka), later_movement=movement(second), two_later_seconds=sign(second, peace))
    exec(code, found)
    assert isinstance(found["band"], Band) and found["answer"].sign in ("peace", "shaka") and -1 <= found["answer"].similarity <= 1
