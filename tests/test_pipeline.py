"""The whole study on made-up people, exactly as it runs on the cluster: every stage, the report, the ZIP, and starting again."""

import json
import pickle
import shutil
import zipfile

import numpy as np
import pytest
from conftest import ROOT, call

from flexonce import cli, study
from flexonce.study import RECIPES, Recipe


def test_report_is_complete(finished):
    s = json.loads((finished / "summary.json").read_text(encoding="utf-8"))
    assert s["complete"] and set(RECIPES) <= set(s["methods"])
    assert {"contrastive network", "matching network", "contrastive network + our steps", "matching network + our steps"} <= set(s["methods"])
    assert s["study"]["test_people"] == 6 and s["study"]["design_people"] == 2
    for name, m in s["methods"].items():
        v = m["other wear, 1"]
        assert 0 <= v["low"] <= v["mean"] <= v["high"] <= 1 and v["people"] == 6, name
    assert s["methods"]["FlexOnce"]["other wear, 1"]["mean"] > s["methods"]["without turning back"]["other wear, 1"]["mean"]
    assert {"contrastive network", "matching network", "signal features"} == set(s["main questions"])
    assert all(q["p_holm"] >= q["p"] for q in s["main questions"].values())
    assert s["registration"]["put_on_exact"] > 0.9 and s["registration"]["mirrored_exact"] > 0.9
    text = (finished / "RESULTS.md").read_text(encoding="utf-8")
    assert "nan" not in text.lower().split() and "not (all) trained yet" not in text
    for f in ("main", "any_position", "more"):
        assert (finished / "figures" / f"{f}.png").stat().st_size > 20_000


def test_a_first_report_comes_before_the_networks(finished, folder, tmp_path):
    out = tmp_path / "early"
    shutil.copytree(finished, out, ignore=shutil.ignore_patterns("nets", "tuning", "figures", "summary.json", "RESULTS.md"))
    cli.finish(folder, out, str(tmp_path / "early.zip"))
    text = (out / "RESULTS.md").read_text(encoding="utf-8")
    assert "not (all) trained yet" in text and "signal features" in text and "contrastive network" not in text
    assert "early/RESULTS.md" in zipfile.ZipFile(tmp_path / "early.zip").namelist()


def test_real_turns_and_dead_electrodes_are_looked_at_apart(finished):
    """In the made-up data the band really sits differently in some wears. There, turning the ring back must help."""
    s = json.loads((finished / "summary.json").read_text(encoding="utf-8"))
    position, contact = s["where needed"]["position"], s["where needed"]["contact"]
    for groups in (position, contact):  # every pair of wears is in exactly one group
        assert sum(g["pairs"] for g in groups.values()) == s["study"]["wear_pairs"]
    assert sum(v["pairs"] for v in s["where needed"]["sizes"]) == s["study"]["wear_pairs"]
    assert 0 < s["study"]["minutes_apart"]["low"] <= s["study"]["minutes_apart"]["median"] and s["study"]["sign_windows"] > 0
    far = position["one electrode or more apart"]
    assert far["pairs"] > 0 and far["gain"]["difference"] > 0.05
    assert far["methods"]["FlexOnce"]["mean"] - far["methods"]["without turning back"]["mean"] == pytest.approx(far["gain"]["difference"])
    if position["the same place"]["pairs"]:
        assert abs(position["the same place"]["gain"]["difference"]) < far["gain"]["difference"]
    text = (finished / "RESULTS.md").read_text(encoding="utf-8")
    assert "one electrode or more apart | " + str(far["pairs"]) in text


def test_zip_holds_no_recordings_and_no_single_windows(finished):
    names = zipfile.ZipFile(finished.parent / "results.zip").namelist()
    assert "smoke/summary.json" in names and "smoke/flexonce_model.npz" in names
    assert not [n for n in names if "/raw/" in n or n.endswith((".pkl", ".raw", ".npy", ".pt"))]


def test_the_excerpt_for_the_demo_page_is_complete(finished):
    """Its usual level must follow from the ordinary movement that comes with it, for the position that was found."""
    from flexonce.study import usual_level
    from flexonce.wear import Wear, straighten

    d = np.load(finished / "demo_clip.npz")
    w = Wear(d["1_dead"], d["1_print"], float(d["1_turn"]), bool(d["1_mirrored"]))
    z = d["ordinary"].astype(np.float32)
    again = np.stack(usual_level(straighten(z, w.matrix()), np.ones(len(z), bool), tuple(d["earlier"])))
    assert np.allclose(again, d["1_usual"], atol=3e-3)
    assert {"0_0_emg", "0_1_emg", "1_0_emg", "1_1_emg"} <= set(d)


def test_each_comparison_was_learned_without_its_test_people(finished, data, folder):
    """Learn again, only from the people who are allowed: the stored comparison must be the same."""
    study._open(str(folder))
    f = pickle.loads((finished / "raw" / "folds.pkl").read_bytes())
    assert not set(sum(f["groups"], [])) & set(f["design"])
    for group, metric in zip(f["groups"], f["metrics"]):
        allowed = [h for h in dict.fromkeys(data.wears.hand) if study.win_user(h) not in {*group, *f["design"]}]
        again = study.total({h: study.learn_hand((h, Recipe(), f["typical"])) for h in allowed}, allowed).solve()
        one = again.weights @ again.weights.T
        assert np.allclose(one, metric.weights @ metric.weights.T, atol=1e-3 * np.abs(one).max())
    t = study.typical(data, f["design"])
    assert np.allclose(t.mean, f["typical"].mean) and np.allclose(t.spread, f["typical"].spread)


def test_starting_again_repeats_nothing(finished, folder, capsys):
    raw = {p: p.stat().st_mtime_ns for p in (finished / "raw").rglob("*") if p.is_file()}
    call(folder, finished, "--stages", "closed", "nets", "followup")
    assert raw == {p: p.stat().st_mtime_ns for p in (finished / "raw").rglob("*") if p.is_file()}
    said = capsys.readouterr().out
    assert "choosing the settings: 0 networks" in said and "final networks: 0 to train" in said and "  0 networks to train" in said


def test_results_of_other_settings_are_kept_and_never_mixed(tmp_path):
    from flexonce.config import Config

    out, cfg = tmp_path / "r", Config()
    cli._settle(out, cfg)
    (out / "something").write_text("old")
    cli._settle(out, cfg)
    assert (out / "something").exists()
    cfg.steps += 1
    cli._settle(out, cfg)
    old = [p for p in tmp_path.iterdir() if ".before-" in p.name]
    assert len(old) == 1 and (old[0] / "something").exists() and not (out / "something").exists()


def test_settings_files():
    from flexonce.config import Config

    for f in (ROOT / "configs").glob("*.yaml"):
        c = Config.load(f)
        assert c.name == f.stem and c.batch % 72 == 0
    assert Config.load(ROOT / "configs/main.yaml").people is None
