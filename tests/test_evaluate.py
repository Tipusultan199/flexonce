import numpy as np
import pandas as pd

from flexonce import benchmark, evaluate, statistics
from flexonce.signals import WINDOW

rng = np.random.default_rng(0)


def hand(windows=12, wears=2):
    """The table of one hand: five signs in every wear, usual movement, and everyday activities in the last wear."""
    rows = []
    for w in range(wears):
        for g in range(5):
            rows += [dict(rec=100 * w + g, kind="sign", label=g, start=50 * i, seen=1.0, wear=w, usual=False, group="signs") for i in range(windows)]
        rows += [dict(rec=100 * w + 50, kind="window", label=-1, start=50 * i, seen=1.0, wear=w, usual=True, group="practice") for i in range(100)]
    rows += [dict(rec=999, kind="window", label=-1, start=20 * i, seen=1.0, wear=wears - 1, usual=False, group="daily") for i in range(400)]
    return pd.DataFrame(rows)


def one_hot(win, noise=0.0):
    y = rng.normal(0, 1, (len(win), 30))
    sign = (win.kind == "sign").values
    y[sign] = np.eye(30)[win.label[sign]] * 10 + noise * y[sign]
    return evaluate.unit(y)


def test_perfect_and_useless_vectors():
    win = hand(windows=18)
    a = pd.DataFrame(evaluate.accuracy(win, one_hot(win)))
    assert (a.accuracy == 1).all() and len(a) == 4 * 4 and (a.signs == 5).all()
    win = hand(windows=8)  # five examples cover all windows of the same wear: then there is nothing to test, and no made-up number
    a = pd.DataFrame(evaluate.accuracy(win, one_hot(win)))
    assert a.accuracy.notna().all() and not ((a.n == 5) & a.same).any() and ((a.n == 5) & ~a.same).sum() == 2
    a = pd.DataFrame(evaluate.accuracy(win, evaluate.unit(rng.normal(size=(len(win), 30))), draws=100))
    assert abs(a[~a.same].accuracy.mean() - 0.2) < 0.03


def test_in_the_same_wear_nothing_near_an_example_is_tested():
    """Vectors that only know the moment (not the sign) must not look good: neighbours overlap with the example."""
    win = hand()
    when = evaluate.moments(win)
    chosen = evaluate.pick(np.flatnonzero((win.wear == 0) & (win.label == 1)), when, 3, np.random.default_rng(1))
    assert len(chosen) == 3 and np.diff(np.sort(when[chosen])).min() >= WINDOW
    y = np.zeros((len(win), 2000))
    for i, r in enumerate(win.itertuples()):  # similar only to windows of the same recording that overlap
        y[i, (r.rec * 37 + r.start // 50) % 1990 : (r.rec * 37 + r.start // 50) % 1990 + 2] = 1
    a = pd.DataFrame(evaluate.accuracy(win, evaluate.unit(y + 1e-3 * rng.normal(size=y.shape)), examples=(1,), draws=50))
    assert a[a.same].accuracy.mean() < 0.35


def test_every_method_gets_the_same_examples():
    win, seen = hand(), []
    original = evaluate.pick
    try:
        for k in range(2):
            got = []
            evaluate.pick = lambda *a, got=got: got.append(original(*a)) or got[-1]
            evaluate.accuracy(win, one_hot(win, noise=k), examples=(1, 3))
            seen.append(np.concatenate(got))
    finally:
        evaluate.pick = original
    assert np.array_equal(*seen)


def test_always_on_counts_blocks_and_uses_the_first_wear_only():
    win = hand()
    y = one_hot(win)
    r = evaluate.always_on(win, y)
    assert {(v["teach"], v["test"]) for v in r} == {(0, 1), (1, 0)}
    assert np.isclose(r[0]["hours"], 80 * 2 / 3600)  # 400 windows every 0.4 s = 160 s = 80 blocks of 2 s
    k = np.searchsorted(evaluate.GRID, 0.3)
    assert r[0]["found"][k] == 1 and r[0]["false"][k] < 100
    assert r[0]["false"][0] == 80 / r[0]["hours"]
    assert (np.diff(r[0]["false"]) <= 0).all() and (np.diff(r[0]["found"]) <= 0).all()


def test_staying_silent_when_unsure():
    win = hand()
    r = evaluate.when_sure(win, one_hot(win, noise=4))
    assert all(np.isclose(v["answered"][0], 1) for v in r)
    right = np.mean([v["right"] / np.maximum(v["answered"], 1e-9) for v in r], 0)
    assert right[20] > right[0]


def test_statistics():
    a = pd.Series(rng.normal(0.70, 0.1, 60))
    r = evaluate.compare(a, a - 0.05 + rng.normal(0, 0.02, 60))
    assert 0.04 < r["low"] < r["difference"] < r["high"] < 0.06 and r["p"] < 0.001 and r["better"] > 50
    p = [evaluate.compare(pd.Series(rng.normal(size=30)), pd.Series(rng.normal(size=30)), times=1000)["p"] for _ in range(200)]
    assert 0.01 < np.mean(np.array(p) < 0.05) < 0.10  # without a difference, 5 % are "significant"
    assert np.allclose(evaluate.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    d = pd.DataFrame([dict(user="a", hand="a_l", accuracy=1.0), dict(user="a", hand="a_l", accuracy=0.5), dict(user="a", hand="a_r", accuracy=0.25), dict(user="b", hand="b_l", accuracy=0.8)])
    assert np.allclose(evaluate.per_person(d).accuracy, [0.5, 0.8])
    curves = pd.DataFrame(dict(false=[np.linspace(100, 0, len(evaluate.GRID))]))
    assert np.isclose(evaluate.threshold(curves, 10), evaluate.GRID[np.ceil(0.9 * (len(evaluate.GRID) - 1)).astype(int)])
    falling = dict(false=[20.0, 10.0, 0.0], found=[0.9, 0.5, 0.1])
    assert np.isclose(statistics.found_at(falling, 5), 0.3)


def test_people_who_came_back_on_another_day_are_listed_one_by_one():
    def pair(user, hours, accuracy, side="left"):
        return dict(user=user, hand=f"{user}_{side}", hours=hours, accuracy=accuracy)

    d = pd.DataFrame([pair("a", 0.5, 0.9), pair("b", 0.5, 0.8), pair("b", 820, 0.5), pair("b", 830, 0.7), pair("b", 825, 0.2, "right"), pair("c", 23, 0.6)])
    c, b = statistics.other_day(d)
    assert c == dict(hours=23.0, pairs=1, accuracy=0.6, same_day_pairs=0, same_day=None)
    assert b["pairs"] == 3 and np.isclose(b["accuracy"], (0.6 + 0.2) / 2) and b["same_day"] == 0.8 and b["hours"] == 825


def test_the_linear_classifier_of_the_benchmark():
    def people(names, shift):
        label = np.tile(np.arange(4), 40 * len(names))
        return (np.eye(4)[label] * shift + rng.normal(size=(len(label), 4))).astype(np.float32), label, np.repeat(names, 160)

    design, test = people(list("abcdefgh"), 5), people(list("uvwxyz"), 5)
    r = benchmark.probe(design, test, times=50)
    assert r["accuracy"] > 0.95 and r["low"] <= r["accuracy"] <= r["high"] and r["people"] == 6 and r["windows"] == 960
    assert abs(benchmark.probe(people(list("abcdefgh"), 0), test, times=50)["accuracy"] - 0.25) < 0.1


def test_the_renamed_setting_of_scikit_learn(monkeypatch):
    class Old:
        def __init__(self, C=1.0):
            pass

    class New:
        def __init__(self, C="deprecated", alpha=1.0):
            pass

    for kind, expected in ((Old, {"C": 0.25}), (New, {"alpha": 4.0})):
        monkeypatch.setattr(benchmark, "LogisticRegression", kind)
        assert benchmark.strength(0.25) == expected
