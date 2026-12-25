"""The most important tests: nothing about a test person or a new sign may reach the learning."""

import numpy as np
import pytest

from flexonce import dataset, evaluate, study
from flexonce.signs import SIGNS


@pytest.fixture()
def poisoned(data, folder):
    """The same data, but every number that learning must not see is destroyed. Afterwards the clean data is opened again."""
    z = np.array(data.z)
    z[(~data.windows.group.isin(["practice", "free"])).values] = np.nan
    study._data = dataset.Data(data.folder, data.recordings, data.wears, data.windows, z, data.q, data.prints, data.dead)
    yield study._data
    study._open(str(folder))


def test_learning_never_uses_new_signs_or_daily_life(data, learned, poisoned):
    t, _ = learned
    train = sorted(set(data.recordings.user[data.recordings.split == "train"]))[0]
    study._data = data
    for recipe in (study.RECIPES["FlexOnce"], study.RECIPES["learned within one wear"], study.RECIPES["learned from exercise names"]):
        study._data = data
        a = study.learn_hand((f"{train}_right", recipe, t))
        study._data = poisoned
        b = study.learn_hand((f"{train}_right", recipe, t))
        assert a.n_same > 0 and np.isfinite(b.same).all()
        assert np.array_equal(a.same, b.same) and np.array_equal(a.all, b.all)


def test_several_processes_give_the_same_result(data, learned, folder):
    jobs = [(h, study.Recipe(), learned[0]) for h in list(dict.fromkeys(data.wears.hand))[:3]]
    one, several = (study.parallel(study.learn_hand, jobs, folder, n) for n in (1, 2))
    assert len(one) == len(several) == 3 and all(s.n_same > 0 for s in one)
    for a, b in zip(one, several):
        assert np.allclose(a.same, b.same, rtol=1e-5) and np.allclose(a.all, b.all, rtol=1e-5)


def test_learning_uses_only_sessions_with_exercises_that_are_not_tested(data):
    signs = {data.recordings.stage[i] for i in data.recordings.index[data.recordings.group == "signs"]}
    practice = set(data.recordings.stage[data.recordings.group == "practice"])
    assert not signs & practice and not set(dataset.BENCHMARK) & practice


def test_every_person_is_tested_once_and_design_people_never(data):
    design = study.design_people(data.recordings)
    groups = study.folds(data.recordings, 2, design)
    tested = [u for g in groups for u in g]
    assert len(tested) == len(set(tested)) and not set(tested) & set(design)
    assert set(tested) | set(design) == set(data.recordings.user)
    official = set(data.recordings.user[data.recordings.held_out_user & (data.recordings.split == "test")])
    assert official and official <= set(groups[0])


def test_what_is_usual_is_known_before_the_first_new_sign():
    import pandas as pd

    g = pd.DataFrame([dict(group="practice", start=0, end=100, frames=5000), dict(group="practice", start=100, end=200, frames=5000), dict(group="signs", start=200, end=260, frames=3000), dict(group="practice", start=300, end=400, frames=5000)])
    assert list(dataset.usual(g)) == [True, True, False, False]
    g.loc[:1, "frames"] = 1000  # too little before the signs: then all ordinary movement of the wear is used, never the signs
    assert list(dataset.usual(g)) == [True, True, False, True]


def test_real_turns_are_found(data):
    w = data.wears.merge(data.recordings.groupby("wear").truth.first(), left_on="wear", right_index=True)
    later = w[w.reference != w.index]
    assert ((later.turn - later.truth + 8) % 16 - 8).abs().max() <= 0.5 and not later.mirrored.any()


def test_the_position_does_not_matter(data, learned):
    """Turned further by any number of electrodes, or worn the wrong way round: after self-registration the vectors are the same."""
    t, metric = learned
    hand = data.wears.hand[data.wears.user == study.folds(data.recordings, 2, study.design_people(data.recordings))[0][0]].iloc[0]
    win, z = study.view(data, hand, study.Recipe(), t)
    y, k = metric(z), (win.wear != win.wear.min()).values
    for put_on in ((3, False), (8, False), (-5, True)):
        again = metric(study.view(data, hand, study.Recipe(), t, put_on=put_on)[1])
        assert (y[k] * again[k]).sum(1).min() > 0.97
        without = study.Recipe(register=False)
        other = metric(study.view(data, hand, without, t, put_on=put_on)[1])
        assert (y[k] * other[k]).sum(1).mean() < 0.7


def test_made_up_signs_are_recognized(data, learned):
    t, metric = learned
    right = []
    for u in study.folds(data.recordings, 1, study.design_people(data.recordings))[0]:
        if u in set(data.recordings.user[data.recordings.split == "train"]):
            continue
        win, z = study.view(data, f"{u}_right", study.Recipe(), t)
        right += [r["accuracy"] for r in evaluate.accuracy(win, metric(z), examples=(1,)) if not r["same"]]
    assert np.mean(right) > 0.7  # guessing: 0.2
    assert set(SIGNS) == {"shaka", "vulcan", "peace", "horns", "ok"}
