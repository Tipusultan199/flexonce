"""The questions that were added after the study: does time give the signs away, fewer electrodes, a network that learns every turn."""

import json
import pickle
import shutil
from dataclasses import replace

import numpy as np
import pytest
from conftest import ROOT, call

from flexonce import cli, evaluate, experiment, followup, nets, report, study
from flexonce.signals import LAGS, LEVELS
from flexonce.statistics import ALL_TURNS


def test_layouts_are_spread_evenly_and_use_every_electrode_once():
    for n, layouts in followup.LAYOUTS.items():
        assert all(sum(k) == n for k in layouts) and (np.sum(layouts, 0) == 1).all()
        assert all(set(np.diff(np.flatnonzero(k))) == {16 // n} for k in layouts)


def test_with_all_electrodes_nothing_changes(data):
    """The same numbers as in the study, for every pair of wears in which all electrodes have contact."""
    at, thinned, seen = study.spans(data), followup.Thinned(data, (True,) * 16), 0
    for i, span in at.items():
        if not data.dead[[i, data.wears.reference[i]], 0].any():
            assert np.allclose(thinned[slice(*span)], study.straight(data, i, span, study.Recipe())[0], atol=1e-5)
            seen += 1
    assert seen > 5


def test_removed_electrodes_do_not_leak(data):
    """Everything that needs a removed electrode is replaced by noise. The result must not notice it."""
    rng = np.random.default_rng(0)
    for keep in (followup.LAYOUTS[8][1], followup.LAYOUTS[4][2]):
        gone = ~np.array(keep)
        lost = np.stack([gone | np.roll(gone, k) for k in [0] * LEVELS + list(LAGS)], 1)
        z, prints = np.array(data.z), data.prints.copy()
        z = np.where(np.concatenate([lost, lost], 1), rng.normal(0, 5, z.shape), z).astype(np.float32)
        prints[:, 0] = np.where(np.concatenate([lost[:, :LEVELS]] * 3 + [lost[:, LEVELS:]], 1), rng.normal(0, 5, prints[:, 0].shape), prints[:, 0])
        before, after = followup.Thinned(data, keep), followup.Thinned(replace(data, z=z, prints=prints), keep)
        assert all(np.array_equal(before[slice(*s)], after[slice(*s)]) for s in study.spans(data).values())


def test_the_network_really_sees_every_turn(data, folder, monkeypatch):
    """Every electrode must come to stand at every place of the ring about equally often."""
    for module, name in ((nets, "small_turns"), (experiment, "TURNED"), (experiment, "_data")):
        monkeypatch.setattr(module, name, getattr(module, name))  # put back after the test
    followup._start(str(folder), 1)
    assert experiment.TURNED == (*range(-7, 0), *range(1, 9))
    plan = nets.Plan(goal="contrast", register=False, batch=72, turns=followup.HALF - 1.0)
    batches = nets.Batches(data, nets.Inputs(data, "features", False, "cpu"), np.arange(len(data.wears)), plan, "cpu")
    turned = batches.turn(np.arange(8000), np.random.default_rng(0))
    assert np.allclose(turned.sum(-1), 1, atol=1e-5)
    places = np.bincount(turned[:, 0].argmax(-1).numpy(), minlength=16)
    assert places.min() > 350 and places.max() < 650


def test_the_time_check_would_find_a_trace_of_time(finished, folder, data, tmp_path, monkeypatch):
    """A made-up recording in which the hand changes its shape every six seconds stands in for free movement."""
    out = tmp_path / "study"
    shutil.copytree(finished, out)
    path = out / "raw" / "followup" / "time.pkl"
    path.unlink()
    monkeypatch.setattr(followup, "BLOCK", 200)  # the made-up recordings are short: four blocks of four seconds
    monkeypatch.setattr(followup, "FREE", "FingerWigglingSpreading")
    monkeypatch.setattr(evaluate, "FEWEST_TAUGHT", 3)
    monkeypatch.setattr(study, "_data", None)
    followup.time_alone(data, out, 1)
    rows = pickle.loads(path.read_bytes())
    assert set(rows.n) == {1, 5} and rows.user.nunique() == 6
    found = evaluate.per_person(rows[rows.n == 1]).accuracy.mean()
    assert found > 0.35  # the hand shape changes with time, and guessing gives 0.25
    cli.finish(folder, out, str(tmp_path / "study.zip"))
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["shortcuts"]["time"]["1"]["mean"] == pytest.approx(found) and s["shortcuts"]["time"]["5"]["people"] == 6
    text = (out / "RESULTS.md").read_text(encoding="utf-8")
    assert f"Right answers: {100 * found:.1f}%" in text and report.tables(s) == text


def test_report_shows_the_answers(finished):
    s = json.loads((finished / "summary.json").read_text(encoding="utf-8"))
    (name,) = [m for m in s["methods"] if m.endswith(ALL_TURNS)]
    assert len(s["methods"][name]["careless"]) == 15 and s["methods"][name]["other wear, 1"]["people"] == 6
    assert set(s["turned"]["methods"]) == {"FlexOnce", "without turning back", name} and set(s["turned"]["FlexOnce_better"]) == {"without turning back", name}
    assert s["turned"]["methods"]["FlexOnce"]["mean"] == pytest.approx(np.mean([c["mean"] for c in s["methods"]["FlexOnce"]["careless"] if c["turned"] and not c["mirrored"]]))
    assert name not in s["main questions"] and s["networks"]["trained"] == 8  # the study itself is not touched
    few = s["fewer electrodes"]
    assert set(few) == {"8", "4"} and len(few["8"]["layouts"]) == 2 and len(few["4"]["layouts"]) == 4
    assert few["8"]["mean"] - s["methods"]["FlexOnce"]["other wear, 1"]["mean"] == pytest.approx(few["8"]["less"]["difference"])
    text = (finished / "RESULTS.md").read_text(encoding="utf-8")
    assert report.tables(s) == text  # the same from the file as from memory
    assert "## Turned all the way round (simulated)" in text and "## Fewer electrodes" in text and f"| {name} |" in text
    assert "## Shortcut check" in text and s["shortcuts"]["time"] == {}  # the made-up people have no recording of free movement
    c = np.array(s["confusion"])
    assert s["shortcuts"]["same_recording"] == pytest.approx(np.mean([c[i, j] for i, j in ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (3, 4), (4, 3))]))


def test_half_of_it_is_never_shown(finished, folder, tmp_path):
    out = tmp_path / "half"
    shutil.copytree(finished, out)
    next((out / "raw" / "followup").glob("*-*.pkl")).unlink()
    cli.finish(folder, out, str(tmp_path / "half.zip"))
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["complete"] and not [m for m in s["methods"] if m.endswith(ALL_TURNS)] and s["fewer electrodes"]


def test_it_needs_the_results_of_this_study(finished, folder, tmp_path):
    """Without them, or with those of other settings, it stops and changes nothing."""
    with pytest.raises(SystemExit, match="Run the study first"):
        call(folder, tmp_path / "nothing", "--stages", "followup")
    out = tmp_path / "other"
    out.mkdir()
    other = {**json.loads((finished / "config.json").read_text(encoding="utf-8")), "steps": 1}
    (out / "config.json").write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(SystemExit, match="Run the study first"):
        call(folder, out, "--stages", "followup")
    assert [p.name for p in tmp_path.iterdir()] == ["other"] and [p.name for p in out.iterdir()] == ["config.json"]


def test_settings_of_the_study_are_still_the_ones_that_were_planned():
    """The follow-up trains with other turns, but only in its own processes."""
    assert experiment.TURNED == (-4, -3, -2, -1, 1, 2, 3, 4) and nets.small_turns("cpu").shape == (61, 16, 16)
    assert (ROOT / "configs/main.yaml").read_text(encoding="utf-8").count("turns") == 0
