"""One small made-up dataset for all tests: eight people, ten wrists, three wears each."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import pytest

from flexonce import dataset, study, synthetic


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
