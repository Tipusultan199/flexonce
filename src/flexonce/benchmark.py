"""The gesture benchmark of Apple's CPEP paper (Cui et al., arXiv 2509.04699): four recording types that no model was trained on.

Protocol of the paper: vectors of windows of 2 seconds without overlap; a linear classifier on top is fitted with the official validation
people (12 of 15, three are kept for its settings) and tested on the 20 official test people; average accuracy over the four classes.
Published values: 0.536 with this linear probe, 0.481 without any fitting; guessing gives 0.25. Our vectors also use unlabeled ordinary
movement of the same wear, which the published numbers do not, so this is a comparison of whole recipes, not of networks.
"""

from __future__ import annotations

from inspect import signature

import numpy as np
from sklearn.linear_model import LogisticRegression

PUBLISHED = {"linear probe": 0.536, "without fitting": 0.481}
STRENGTHS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)


def class_average(label: np.ndarray, said: np.ndarray) -> float:
    return float(np.mean([(said[label == c] == c).mean() for c in np.unique(label)]))


def strength(c: float) -> dict[str, float]:
    """The same setting under its new and its old name: scikit-learn 1.10 calls 1 / C alpha."""
    return {"alpha": 1 / c} if "alpha" in signature(LogisticRegression).parameters else {"C": c}


def fit(x: np.ndarray, label: np.ndarray, people: np.ndarray, tune: list[str]) -> tuple:
    """A linear classifier; its only setting is chosen with the people in ``tune``."""
    t = np.isin(people, tune)
    mean, spread = x[~t].mean(0), x[~t].std(0) + 1e-6
    z = (x - mean) / spread

    def model(c: float, rows: np.ndarray) -> LogisticRegression:
        return LogisticRegression(**strength(c), max_iter=2000, class_weight="balanced").fit(z[rows], label[rows])

    best = max(STRENGTHS, key=lambda c: class_average(label[t], model(c / len(x) * 1000, ~t).predict(z[t])))
    return model(best / len(x) * 1000, ~t), mean, spread


def probe(design: tuple[np.ndarray, np.ndarray, np.ndarray], test: tuple[np.ndarray, np.ndarray, np.ndarray], seed: int = 0, times: int = 1000) -> dict:
    """(vectors, labels, people) of both groups -> accuracy on the test people with an interval over people."""
    x, label, people = design
    tune = sorted(set(people))[-3:]
    model, mean, spread = fit(x, label, people, tune)
    said = model.predict((test[0] - mean) / spread)
    rng, who = np.random.default_rng(seed), sorted(set(test[2]))
    rows = {p: np.flatnonzero(test[2] == p) for p in who}
    again = []
    for _ in range(times):
        k = np.concatenate([rows[p] for p in rng.choice(who, len(who))])
        again.append(class_average(test[1][k], said[k]))
    each = [float((said[test[1] == c] == c).mean()) for c in range(4)]
    return dict(accuracy=class_average(test[1], said), low=float(np.percentile(again, 2.5)), high=float(np.percentile(again, 97.5)), classes=each, windows=len(said), people=len(who))
