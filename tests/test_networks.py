import platform

import numpy as np
import pytest
import torch

from flexonce import nets, signals, study
from flexonce.band import Band
from flexonce.ondevice import SAMPLES, Recognizer
from flexonce.study import OWN, TYPICAL
from flexonce.wear import straighten


def test_the_device_model_gives_the_same_vectors(data, learned):
    """Raw signal in, vector out, in one model file: the same numbers as the study code."""
    t, metric = learned
    i = int(data.wears.index[(data.wears.turn != 0) & data.wears.signs][0])
    w, rows = data.wear(i), np.flatnonzero((data.windows.wear == i) & (data.windows.kind == "sign"))[:6]
    emg = np.memmap(data.folder / "emg.raw", np.int16, "r").reshape(-1, 16)
    at = (data.recordings["at"].values[data.windows.rec[rows]] + data.windows.start[rows].values) * signals.HOP
    x = torch.from_numpy(np.stack([emg[a : a + SAMPLES] for a in at]).astype(np.float32) * 0.25)
    z = straighten(np.asarray(data.z[rows]), w.matrix())
    usual, own = z.mean(0) * 0.5, z.std(0) + 0.1
    y = metric((z - usual) / (OWN * own + TYPICAL * t.spread + 1e-3))
    v = Recognizer(metric.weights)(x, *(torch.from_numpy(a.astype(np.float32)) for a in (w.matrix(), usual, OWN * own + TYPICAL * t.spread + 1e-3)))
    assert np.abs(v.numpy() - y).max() < 2e-3


def test_band_learns_a_sign_from_one_example_and_survives_being_put_on_again(data, learned):
    t, metric = learned
    band = Band(metric, t)
    with pytest.raises(RuntimeError):
        band.recognize(np.zeros((SAMPLES, 16)))
    d = data.recordings
    emg = np.memmap(data.folder / "emg.raw", np.int16, "r").reshape(-1, 16) * 0.25
    user = sorted(set(d.user[(d.split == "test") & d.held_out_user]))[0]
    wears = data.wears[(data.wears.hand == f"{user}_right") & data.wears.signs]

    def of(wear, group):
        return np.concatenate([emg[a * 20 : (a + n) * 20] for a, n in d.loc[(d.wear == wear) & (d.group == group), ["at", "frames"]].values])

    def moments(i, g):
        k = data.windows[(data.windows.wear == i) & (data.windows.label == g) & (data.windows.kind == "sign")]
        return [emg[a * 20 : a * 20 + SAMPLES] for a in d["at"].values[k.rec] + k.start.values]

    first, second = wears.index[:2]
    band.put_on(of(wears.wear[first], "practice"))
    assert band.recognize(moments(first, 0)[0]).sign is None
    for g, name in enumerate(("shaka", "vulcan", "peace", "horns", "ok")):
        band.teach(name, moments(first, g)[1])
    again = np.roll(of(wears.wear[second], "practice")[:20000], 5, 1)[:, ::-1]  # only 20 s, turned by 5 electrodes, the wrong way round
    band.put_on(again)
    assert band.wear.mirrored
    said = [band.recognize(np.roll(m, 5, 1)[:, ::-1]).sign == name for g, name in enumerate(("shaka", "vulcan", "peace", "horns", "ok")) for m in moments(second, g)]
    assert np.mean(said) > 0.7
    band.forget("ok")
    assert "ok" not in band.recognize(moments(first, 0)[0]).all


@pytest.mark.parametrize("goal", nets.GOALS)
def test_networks_see_only_the_training_people_and_known_exercises(data, goal):
    plan = nets.Plan(goal=goal, front="features", width=16, batch=144, steps=3)
    inputs = nets.Inputs(data, "features", True, "cpu")
    design = study.design_people(data.recordings)
    test = study.folds(data.recordings, 2, design)[0]
    train = sorted(set(data.wears.user) - set(design) - set(test))
    b = nets.Batches(data, inputs, np.flatnonzero(data.wears.user.isin(train)), plan, "cpu")
    rng = np.random.default_rng(0)
    for _ in range(5):
        rec, start, group = b.draw(rng)
        assert len(rec) == 144
        assert set(data.recordings.user[rec]) <= set(train)
        assert set(data.recordings.group[rec]) <= {"practice", "free"}
        assert (start + signals.WINDOW <= data.recordings.frames.values[rec]).all()


def test_networks_get_the_same_straight_ring_as_the_closed_form(data):
    i = int(data.wears.index[data.wears.turn != 0][0])
    inputs = nets.Inputs(data, "features", True, "cpu")
    rec = np.flatnonzero(inputs.wear_of == i)[:1]
    x = inputs.ready(inputs.cut(rec, np.array([7])), rec).numpy()[0]
    e = np.memmap(data.folder / "emg.raw", np.int16, "r").reshape(-1, 16)[(data.recordings["at"].values[rec[0]] + 7) * 20 :][:SAMPLES]
    f, w = signals.features(np.asarray(e)), data.wear(i)
    f[..., :6] = (f[..., :6] - w.fingerprint[:, :6]) / inputs.scale[i].item()
    assert np.abs(x - straighten(f, w.matrix())).max() < 2e-3


@pytest.mark.parametrize("front", ["features", "raw"])
def test_a_network_learns_something(data, front):
    torch.manual_seed(0)
    plan = nets.Plan(goal="match", front=front, register=True, width=32, blocks=3, steps=60, batch=144, rate=3e-3)
    net, log = nets.train(data, np.flatnonzero(data.wears.user.isin(["p04", "p05", "p06", "p07"])), plan, "cpu")
    assert np.mean(log[-1:]) < log[0]
    h, z = nets.embed(net, nets.Inputs(data, front, True, "cpu"), np.array([0, 1, 2]), np.array([0, 0, 5]))
    assert h.shape == (3, 64) and z.shape == (3, 128) and np.isfinite(h).all()
    h, z = nets.embed(net, nets.Inputs(data, front, True, "cpu"), np.zeros(0, int), np.zeros(0, int))  # a fold without any sign
    assert h.shape == (0, 64) and z.shape == (0, 128)


def test_the_onnx_file_gives_the_same_vectors(learned, tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from flexonce import export

    export.write_onnx(Recognizer(learned[1].weights).eval(), tmp_path / "m.onnx")
    r = export.compare(export.onnx_runner(tmp_path / "m.onnx"), export.made_up(Band(learned[1], learned[0])), repeat=5)
    assert r["largest_difference"] < 2e-3


def test_the_core_ml_file_gives_the_same_vectors(learned, tmp_path):
    pytest.importorskip("coremltools")
    from flexonce import export

    export.write_coreml(Recognizer(learned[1].weights).eval(), tmp_path / "m.mlpackage")
    if platform.system() == "Darwin":  # only a Mac can run it
        r = export.compare(export.coreml_runner(tmp_path / "m.mlpackage"), export.made_up(Band(learned[1], learned[0])), repeat=5)
        assert r["largest_difference"] < 2e-3
