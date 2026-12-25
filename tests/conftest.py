"""One small made-up dataset for all tests: eight people, ten wrists, three wears each."""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import pytest
import torch

from flexonce import cli, dataset, study, synthetic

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


def call(folder, out, *more):
    """``flexonce run`` with the small settings. The networks use the graphics card if there is one, so the setup on a cluster tests it."""
    before, device = sys.argv, "cuda" if torch.cuda.is_available() else "cpu"
    sys.argv = ["flexonce", "run", "-c", str(ROOT / "configs/smoke.yaml"), "--data", str(folder), "--out", str(out), "--device", device, "--zip", str(out.parent / "results.zip"), *more]
    try:
        cli.main()
    finally:
        sys.argv = before


@pytest.fixture(scope="session")
def finished(folder, tmp_path_factory):
    """The whole study on the made-up people."""
    out = tmp_path_factory.mktemp("study") / "smoke"
    call(folder, out)
    return out
