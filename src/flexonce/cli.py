"""Command line: ``flexonce run`` does the whole study; every stage can also be run alone."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from .machine import cpus, memory_gb

STAGES = ("fetch", "build", "closed", "nets", "followup", "report")
DATA_CODE = ("archive", "dataset", "metric", "signals", "signs", "wear")
STUDY_CODE = (*DATA_CODE, "checks", "evaluate", "experiment", "nets", "study")


def code_id(names: tuple[str, ...] = STUDY_CODE) -> str:
    """Short fingerprint of the code that makes the numbers, so that results can be traced to it."""
    h = hashlib.sha256()
    for name in names:
        h.update(name.encode() + (Path(__file__).parent / f"{name}.py").read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:10]


def _stage(name: str) -> None:
    print(f"\n== {name}  ({time.strftime('%H:%M:%S')})", flush=True)


def _mine(cfg) -> dict:
    """The settings and the code that results belong to, as they are written next to them."""
    return json.loads(json.dumps({**cfg.dump(), "code": code_id()}))


def _closed_workers(data) -> int:
    """Starting a process takes seconds, so each one gets at least a dozen wrists."""
    return max(1, min(cpus(), int(memory_gb() // 2), data.wears.hand.nunique() // 12))


def _settle(out: Path, cfg) -> None:
    """Results made with other settings or other code are never mixed: the older folder is renamed, not overwritten."""
    mine, path = _mine(cfg), out / "config.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) == mine:
            return
        old = out.with_name(f"{out.name}.before-{time.strftime('%m%d-%H%M%S')}")
        out.rename(old)
        print(f"  the settings or the code changed: earlier results are now in {old}")
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mine, indent=1), encoding="utf-8")


def _machine(hours: float) -> dict:
    import numpy
    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU run)"
    return {"GPU": gpu, "CPU cores used": cpus(), "Python": platform.python_version(), "PyTorch": torch.__version__, "NumPy": numpy.__version__, "Code fingerprint": code_id(), "Network training": f"{hours:.1f} h"}


def _fetch(a, cfg, folder: Path) -> None:
    from . import archive, prepare

    if (folder / "recordings.csv.gz").exists():
        return
    _stage("1/5 fetching the recordings (this can be stopped and started again)")
    meta = archive.metadata(folder.parent / "emg2pose_metadata.csv")
    d = prepare.fetch_all(prepare.choose(meta, cfg.people), folder, processes=min(cpus(), a.processes), threads=a.threads)
    d.to_csv(folder / "recordings.csv.gz", index=False)


def _build(folder: Path) -> None:
    import pandas as pd

    from . import dataset

    note, mine = folder / "built.json", code_id(DATA_CODE)
    if note.exists() and json.loads(note.read_text())["code"] == mine:
        return
    _stage("2/5 signals, fingerprints and windows")
    dataset.build(folder, pd.read_csv(folder / "recordings.csv.gz"), max(1, min(cpus(), int(memory_gb() // 3))))
    note.write_text(json.dumps(dict(code=mine)))


def _closed(cfg, folder: Path, out: Path) -> None:
    from . import checks, dataset, export, study

    data = dataset.load(folder)
    workers = _closed_workers(data)
    design = study.design_people(data.recordings)
    if not (out / "raw" / "checks.pkl").exists():
        _stage("3/5 self-registration checks")
        (out / "raw").mkdir(exist_ok=True)
        study.save(out / "raw" / "checks.pkl", checks.run(data, sorted(set(data.wears.user) - set(design)), workers))
    _stage("3/5 the closed-form method, step by step")
    study.run_closed(data, cfg, out, workers)
    if not (out / "export.json").exists():
        _stage("3/5 the model file for devices")
        export.run(data, out)


def _nets(a, cfg, folder: Path, out: Path) -> None:
    import torch

    from . import dataset, experiment

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    workers = a.workers or _net_workers(device)
    clock, t0 = out / "seconds.json", time.time()
    before = json.loads(clock.read_text()) if clock.exists() else 0.0

    def tick() -> None:  # after every network, so that the total is right even if the run is stopped and started again
        clock.write_text(json.dumps(before + time.time() - t0))
        (out / "machine.json").write_text(json.dumps(_machine((before + time.time() - t0) / 3600), indent=1), encoding="utf-8")

    _stage(f"4/5 networks for comparison ({workers} at a time on {device})")
    experiment.run_all(dataset.load(folder), cfg, out, device, workers, max(1, cpus() // workers), tick)


def _followup(a, cfg, folder: Path, out: Path) -> None:
    """Three questions that were added after the study. They need its results and never change them."""
    import torch

    from . import dataset, followup

    there = out / "config.json"
    if not there.exists() or json.loads(there.read_text(encoding="utf-8")) != _mine(cfg):
        raise SystemExit(f"{out} has no results of the study with these settings and this code. Run the study first.")
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    workers, data = a.workers or _net_workers(device), dataset.load(folder)
    _stage("4/5 afterwards: does time alone give the signs away?")
    followup.time_alone(data, out, _closed_workers(data))
    _stage("4/5 afterwards: fewer electrodes")
    followup.fewer_electrodes(data, cfg, out, _closed_workers(data))
    _stage("4/5 afterwards: a network that learns every turn of the band")
    followup.all_turns(data, cfg, out, device, workers, max(1, cpus() // workers))


def _net_workers(device: str) -> int:
    """Several training processes share one GPU; each also needs about three CPU cores to read its signals."""
    import torch

    if device == "cpu" or not torch.cuda.is_available():
        return max(1, cpus() // 8)
    free = torch.cuda.mem_get_info()[0] / 1e9
    return int(max(1, min(3, round(cpus() / 2.7), free // 8)))


def run(a) -> None:
    from .config import Config

    cfg = Config.load(a.config)
    folder, out, todo = Path(a.data or f"data/{cfg.name}"), Path(a.out or f"results/{cfg.name}"), a.stages or STAGES
    if "fetch" in todo:
        _fetch(a, cfg, folder)
    if "build" in todo:
        _build(folder)
    if {"closed", "nets"} & set(todo):
        _settle(out, cfg)
    if "closed" in todo:
        _closed(cfg, folder, out)
        if "report" in todo and "nets" in todo and not (out / "summary.json").exists():
            finish(folder, out, a.zip)  # a first look while the networks are still training
    if "nets" in todo:
        _nets(a, cfg, folder, out)
    if "followup" in todo:
        _followup(a, cfg, folder, out)
    if "report" in todo:
        finish(folder, out, a.zip)


def finish(folder: Path, out: Path, name: str | None = None) -> None:
    from .report import report

    _stage("5/5 statistics, figures and tables")
    report(out, folder)
    pack(out, name)


def pack(out: Path, name: str | None = None) -> Path:
    """One ZIP to take home: tables, figures, the model, the logs, and one excerpt for the demo page. No other recordings, no results of single windows."""
    where = Path(name or f"results_{out.name}.zip")
    files = {f"{out.name}/{p.relative_to(out).as_posix()}": p for p in sorted(out.rglob("*")) if p.is_file() and "raw" not in p.relative_to(out).parts}
    files |= {f"{out.name}/logs/{p.name}": p for p in sorted(Path("logs").glob(f"{out.name}-*.out"))}
    with zipfile.ZipFile(where, "w", zipfile.ZIP_DEFLATED) as z:
        for place, p in files.items():
            z.write(p, place)
    print(f"  {where.resolve()} ({where.stat().st_size / 1e6:.1f} MB, {len(files)} files)", flush=True)
    return where


def _gpu_in_session() -> bool:
    try:
        return "GPU" in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return False


def check(a) -> None:
    """Is everything ready? One line per item; nothing is downloaded or changed (except reading 1 MB to test the connection)."""
    import torch

    from . import archive

    ok = True

    def line(good: bool | None, text: str) -> None:
        nonlocal ok
        ok &= good is not False
        print(f"  {'ok ' if good else 'NO ' if good is False else '-- '} {text}", flush=True)

    line(sys.version_info >= (3, 10), f"Python {platform.python_version()}")
    if torch.cuda.is_available():
        free, whole = (v / 1e9 for v in torch.cuda.mem_get_info())
        x = torch.randn(512, 512, device="cuda")
        line(bool(torch.isfinite(x @ x).all()), f"GPU {torch.cuda.get_device_name(0)}, {free:.0f} of {whole:.0f} GB free, PyTorch {torch.__version__}")
    elif _gpu_in_session():
        line(False, f"PyTorch {torch.__version__} cannot use this machine's GPU. Install another build, for example:  TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash hpc/setup_env.sh")
    else:
        line(None, "no GPU: the closed-form method runs anyway, but the comparison networks would take days")
    try:
        t0 = time.time()
        n = len(archive.fetch(archive.URL, 10**9, 8 * 10**6, tries=2))
        line(True, f"the dataset server answers, {n / 1e6 / (time.time() - t0):.0f} MB/s with one connection (the study uses up to 32)")
    except OSError as e:
        line(False, f"the dataset server does not answer from here: {e}")
    free, need = shutil.disk_usage(".").free / 1e9, 60
    there = sum(p.stat().st_blocks * 512 for p in Path("data").rglob("*.raw")) / 1e9 if Path("data").exists() and hasattr(Path(".").stat(), "st_blocks") else 0
    line(free > need - there, f"free disk space {free:.0f} GB (about {max(need - there, 1):.0f} more needed)")
    line(True, f"{cpus()} CPU cores and {memory_gb():.0f} GB memory for this session, {_net_workers('cuda')} networks at a time")
    print("ready" if ok else "not ready yet")
    raise SystemExit(0 if ok else 1)


def main() -> None:
    p = argparse.ArgumentParser(prog="flexonce", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("run", help="the whole study, or some of its stages; finished work is never repeated")
    c.add_argument("-c", "--config", default="configs/main.yaml")
    c.add_argument("--data", help="folder of the stored recordings (default data/<name>)")
    c.add_argument("--out", help="results folder (default results/<name>)")
    c.add_argument("--stages", nargs="+", choices=STAGES)
    c.add_argument("--workers", type=int, help="networks that are trained at the same time")
    c.add_argument("--processes", type=int, default=8, help="download processes")
    c.add_argument("--threads", type=int, default=4, help="connections per download process")
    c.add_argument("--device", help="cuda or cpu")
    c.add_argument("--zip", help="name of the results ZIP")
    c = sub.add_parser("report", help="statistics, figures, tables and ZIP again")
    c.add_argument("--data", default="data/main")
    c.add_argument("--out", default="results/main")
    sub.add_parser("check", help="is this computer ready for the study?")
    c = sub.add_parser("coreml", help="write the Core ML model for Apple devices (checked and timed on a Mac)")
    c.add_argument("--model", default="src/flexonce/data/model.npz")
    c.add_argument("--where", default="flexonce.mlpackage")
    c = sub.add_parser("demo", help="build the demo page (one HTML file) from the excerpt that the study wrote")
    c.add_argument("--clip", default="results/main/demo_clip.npz")
    c.add_argument("--where", default="docs/demo.html")
    c.add_argument("--note", default="", help="a remark at the top of the page")
    c = sub.add_parser("try", help="the whole idea on made-up people, in about a minute, without the dataset")
    c.add_argument("--where", default="data/try")
    a = p.parse_args()
    if a.command == "run":
        run(a)
    elif a.command == "check":
        check(a)
    elif a.command == "report":
        finish(Path(a.data), Path(a.out))
    elif a.command == "coreml":
        from .export import coreml

        coreml(Path(a.model), Path(a.where))
    elif a.command == "demo":
        from .demo import build

        print(json.dumps(build(Path(a.clip), Path(a.where), a.note), indent=1))
    else:
        from .tour import tour

        tour(Path(a.where))


if __name__ == "__main__":
    main()
