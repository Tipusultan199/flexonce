"""One small made-up dataset for all tests: eight people, ten wrists, three wears each."""

import os
import subprocess
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import pytest
import torch

from flexonce import cli, dataset, study, synthetic
from flexonce.config import Config
from flexonce.machine import cpus

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="session")
def folder(tmp_path_factory):
    f = tmp_path_factory.mktemp("made_up")
    d = synthetic.make(f)
    dataset.build(f, d, workers=2)
    return f


@pytest.fixture(scope="session")
def data(folder):
    return dataset.load(folder)


@pytest.fixture(scope="session")
def learned(data, folder):
    """(typical values, comparison learned from the training people only)"""
    study._open(str(folder))
    t = study.typical(data, study.design_people(data.recordings))
    train = sorted(set(data.recordings.user[data.recordings.split == "train"]))
    hands = [h for h in dict.fromkeys(data.wears.hand) if study.win_user(h) in train]
    return t, study.total({h: study.learn_hand((h, study.Recipe(), t)) for h in hands}, hands).solve()


def command(folder, out, *more) -> list[str]:
    """``flexonce run`` with the small settings. The networks use the graphics card if there is one, so the setup on a cluster tests it."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and cpus() >= 8:  # small networks: several at a time with few threads each are faster than one with many
        more = ("--workers", str(min(8, cpus() // 2)), *more)
    return ["run", "-c", str(ROOT / "configs/smoke.yaml"), "--data", str(folder), "--out", str(out), "--device", device, "--zip", str(out.parent / "results.zip"), *more]


def call(folder, out, *more):
    before = sys.argv
    sys.argv = ["flexonce", *command(folder, out, *more)]
    try:
        cli.main()
    finally:
        sys.argv = before


@pytest.fixture(scope="session")
def finished(folder, tmp_path_factory):
    """The whole study on the made-up people. The closed-form part and the networks do not need each other: they run at the same time."""
    out = tmp_path_factory.mktemp("study") / "smoke"
    call(folder, out, "--stages", "build")
    cli._settle(out, Config.load(ROOT / "configs/smoke.yaml"))
    nets = subprocess.Popen([sys.executable, "-m", "flexonce", *command(folder, out, "--stages", "nets")], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    try:
        with warnings.catch_warnings():  # "who is wearing it?" has nobody to compare the only left wrist with
            warnings.filterwarnings("ignore", "Mean of empty slice|invalid value encountered", RuntimeWarning)
            call(folder, out, "--stages", "closed")
        assert nets.wait(timeout=1200) == 0
    finally:
        nets.kill()
    call(folder, out)  # as on the cluster when it is started again: everything is there, and the report follows
    return out
