"""The recognizer as one model file for phones and watches, and one person for the demo page.

``flexonce.onnx``       for every platform; checked with ONNX Runtime on one CPU core
``flexonce.mlpackage``  for Apple devices: ``flexonce coreml`` (needs ``pip install -e ".[apple]"``; checked and timed only on a Mac)
``demo_clip.npz``       two wears of the test person with the median accuracy, for the demo page

Everything personal is an input of the model: how the band sits, what is usual, the taught signs. Nothing has to be trained on the device.
"""

from __future__ import annotations

import json
import pickle
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from . import evaluate, study
from .archive import EMG_UNIT
from .band import Band
from .dataset import Data
from .metric import Metric
from .ondevice import SAMPLES, Recognizer
from .signals import ELECTRODES, HOP, KINDS
from .wear import straighten

NAMES = ("emg", "matrix", "usual", "scale")
SHAPES = ((1, SAMPLES, ELECTRODES), (KINDS, ELECTRODES, ELECTRODES), (ELECTRODES, 2 * KINDS), (ELECTRODES, 2 * KINDS))


def inputs(emg: np.ndarray, wear, level: tuple[np.ndarray, np.ndarray], typical) -> dict[str, np.ndarray]:
    """What the model file needs for one decision."""
    values = (emg[None, :SAMPLES], wear.matrix(), level[0], study.OWN * level[1] + study.TYPICAL * typical.spread + 1e-3)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in zip(NAMES, values)}


def write_onnx(model: Recognizer, path: Path) -> None:
    args = tuple(torch.ones(s) for s in SHAPES)
    names = dict(input_names=list(NAMES), output_names=["vector"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(model, args, str(path), dynamo=False, opset_version=17, **names)
        except Exception:  # newer PyTorch versions drop the first exporter, older ones lack the second
            torch.onnx.export(model, args, str(path), dynamo=True, external_data=False, opset_version=18, **names)


def onnx_runner(path: Path):
    import onnxruntime as ort

    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
    return lambda x: session.run(None, x)[0][0]


def write_coreml(model: Recognizer, path: Path) -> None:
    """32-bit numbers, so it runs on the CPU: in half of all time steps the signal power is larger than any 16-bit number (65,504), and the
    Neural Engine has only those."""
    import coremltools as ct

    traced = torch.jit.trace(model.eval(), tuple(torch.ones(s) for s in SHAPES))
    kinds = [ct.TensorType(name=n, shape=s, dtype=np.float32) for n, s in zip(NAMES, SHAPES)]
    m = ct.convert(traced, inputs=kinds, outputs=[ct.TensorType(name="vector", dtype=np.float32)], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17, compute_precision=ct.precision.FLOAT32)
    m.short_description = "FlexOnce: two seconds of wrist EMG to a vector that does not depend on how the band is worn."
    m.license = "CC BY-NC-SA 4.0 (learned from Meta's emg2pose dataset)"
    m.save(str(path))


def coreml_runner(path: Path):
    import coremltools as ct

    m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)
    return lambda x: m.predict(x)["vector"][0]


def compare(run, examples: list[tuple[dict, np.ndarray]], repeat: int = 100) -> dict:
    """Largest difference from the study code, and the time for one decision."""
    gap = max(float(np.abs(run(x) - v).max()) for x, v in examples)
    took = []
    for i in range(repeat):
        t = time.perf_counter()
        run(examples[i % len(examples)][0])
        took.append((time.perf_counter() - t) * 1000)
    return dict(largest_difference=gap, ms_median=float(np.median(took)), ms_p99=float(np.quantile(took, 0.99)))


def made_up(band: Band, n: int = 5, seed: int = 0) -> list[tuple[dict, np.ndarray]]:
    """Examples without the dataset: noise of different strength on every electrode."""
    rng = np.random.default_rng(seed)

    def signal(samples: int) -> np.ndarray:
        return rng.normal(size=(samples, ELECTRODES)) * np.exp(rng.normal(2.5, 0.5, ELECTRODES))

    band.put_on(signal(20_000))
    band.put_on(signal(20_000))
    out = []
    for _ in range(n):
        x = signal(SAMPLES)
        out.append((inputs(x, band.wear, band._level, band.typical), band.vector(x)))
    return out


# ---------------------------------------------------------------- a part of the study

def median_person(result: dict, data: Data) -> tuple[str, float]:
    """The wrist whose accuracy is closest to the median person's; it must show all five signs."""
    a = result["accuracy"]
    a = a[(a.who == "test") & (a.n == 1) & ~a.same]
    middle = evaluate.per_person(a).accuracy.median()
    hands = a[a.signs == a.signs.max()].groupby("hand").accuracy.mean()
    hand = (hands - middle).abs().sort_values(kind="stable").index[0]
    return hand, float(hands[hand])


def clip(data: Data, out: Path) -> dict:
    """Raw signals and hand poses of two wears with new signs, and everything that was learned without this person."""
    result = pickle.loads((out / "raw" / f"closed_{study.slug('FlexOnce')}.pkl").read_bytes())
    learned = pickle.loads((out / "raw" / "folds.pkl").read_bytes())
    hand, accuracy = median_person(result, data)
    fold = next(f for f, g in enumerate(learned["groups"]) if study.win_user(hand) in g)
    t, at, recipe = learned["typical"], study.spans(data), study.Recipe()
    wears = list(data.wears.index[(data.wears.hand == hand) & data.wears.signs])[:2]
    first = int(data.wears.reference[wears[0]])
    usual = {i: data.windows.usual.values[slice(*at[i])] for i in {first, *wears}}
    earlier = study.usual_level(study.straight(data, first, at[first], recipe)[0], usual[first])
    emg = np.memmap(data.folder / "emg.raw", np.int16, "r").reshape(-1, ELECTRODES)
    pose = np.memmap(data.folder / "pose.raw", np.int16, "r").reshape(-1, 20)
    d = dict(weights=learned["metrics"][fold].weights, typical_mean=t.mean, typical_spread=t.spread, typical_total=t.total, reference_print=data.prints[first, 0], reference_dead=data.dead[first, 0],
             accuracy=accuracy, median=float(evaluate.per_person(result["accuracy"].query("who == 'test' and n == 1 and not same")).accuracy.median()), side=hand.rsplit("_", 1)[1])
    for k, i in enumerate(wears):
        w, z = data.wear(i), np.asarray(data.z[slice(*at[i])])
        level = study.usual_level(straighten(z, w.matrix()), usual[i], None if i == first else earlier)
        as_worn = study.usual_level(straighten(z, type(w)(w.dead, w.fingerprint).matrix()), usual[i])  # if nobody turned the ring back
        rows = data.windows.iloc[slice(*at[i])]
        signs = rows[rows.kind == "sign"]
        d.update({f"{k}_{name}": v for name, v in dict(dead=w.dead, print=w.fingerprint, turn=w.turn, mirrored=w.mirrored, usual=np.stack(level), usual_as_worn=np.stack(as_worn)).items()})
        for j, r in enumerate(sorted(signs.rec.unique())):
            a, n = int(data.recordings["at"][r]), int(data.recordings.frames[r])
            s = signs[signs.rec == r]
            d.update({f"{k}_{j}_emg": np.asarray(emg[a * HOP : (a + n) * HOP]), f"{k}_{j}_pose": np.asarray(pose[a : a + n]), f"{k}_{j}_label": s.label.values, f"{k}_{j}_start": s.start.values})
    second = wears[1]  # its ordinary movement, as worn: so what is usual can be calculated again for every position of the ring
    d.update(ordinary=np.asarray(data.z[slice(*at[second])])[usual[second]].astype(np.float16), earlier=np.stack(earlier))
    np.savez_compressed(out / "demo_clip.npz", **d)
    return d


def run(data: Data, out: Path) -> None:
    """Never stops the study: a problem with a file format is written down and the study goes on."""
    d = clip(data, out)
    band = Band(Metric(d["weights"]), study.Typical(d["typical_mean"], d["typical_spread"], d["typical_total"]))
    wear, level, examples = type(data.wear(0))(d["1_dead"], d["1_print"], float(d["1_turn"]), bool(d["1_mirrored"])), d["1_usual"], []
    band.wear, band._level = wear, level
    for j in range(sum(k.startswith("1_") and k.endswith("_emg") for k in d)):
        for a in d[f"1_{j}_start"][::5]:
            x = d[f"1_{j}_emg"][a * HOP : a * HOP + SAMPLES] * EMG_UNIT
            examples.append((inputs(x, wear, level, band.typical), band.vector(x)))
    model = Recognizer(d["weights"]).eval()

    def plain(x: dict) -> np.ndarray:
        with torch.no_grad():
            return model(*(torch.from_numpy(x[k]) for k in NAMES))[0].numpy()

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    note = {"decisions": len(examples), "computer": platform.processor() or platform.machine(), "runs": {"PyTorch": compare(plain, examples)}, "problems": {}}
    torch.set_num_threads(threads)
    final = Recognizer(np.load(out / "flexonce_model.npz")["weights"]).eval()
    try:
        write_onnx(model, out / "raw" / "check.onnx")
        note["runs"]["ONNX Runtime"] = compare(onnx_runner(out / "raw" / "check.onnx"), examples)
        write_onnx(final, out / "flexonce.onnx")
        note["onnx_kilobytes"] = (out / "flexonce.onnx").stat().st_size / 1000
    except Exception as e:
        note["problems"]["ONNX"] = f"{type(e).__name__}: {e}"
    (out / "export.json").write_text(json.dumps(note, indent=1), encoding="utf-8")
    for k, v in note["runs"].items():
        print(f"  {k}: one decision takes {v['ms_median']:.2f} ms on one CPU core, largest difference from the study code {v['largest_difference']:.1e}", flush=True)
    for k, v in note["problems"].items():
        print(f"  {k} did not work, the study goes on without it: {v.splitlines()[0][:200]}", flush=True)


def coreml(path: Path, where: Path) -> dict:
    """``flexonce coreml``: writes the Core ML model; on a Mac it also checks and times it."""
    band = Band.load(path if path.exists() else None)
    write_coreml(Recognizer(band.metric.weights).eval(), where)
    note = {"file": str(where), "kilobytes": sum(p.stat().st_size for p in where.rglob("*") if p.is_file()) / 1000}
    if platform.system() == "Darwin":
        note |= {"computer": f"{platform.machine()}, macOS {platform.mac_ver()[0]}", **compare(coreml_runner(where), made_up(band))}
    print(json.dumps(note, indent=1))
    return note
