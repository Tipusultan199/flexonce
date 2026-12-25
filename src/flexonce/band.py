"""The whole idea as one small object, the way an app would use it.

    band = Band.load()                      # the comparison that was learned from other people
    band.put_on(emg)                        # some ordinary movement: finds dead electrodes, the position, and what is usual
    band.teach("peace", emg_of_two_seconds) # one example, no training
    band.put_on(emg_later)                  # taken off and put on again, turned or even the wrong way round
    band.recognize(two_seconds)             # Answer(sign="peace", similarity=0.71, lead=0.35)

All signals: samples x 16 electrodes, 1000 samples per second, microvolts.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np

from .metric import Metric
from .signals import N_FFT, WINDOW, features, summary
from .study import Recipe, Typical, remove_usual, usual_level
from .wear import Wear, fingerprint, register, straighten


@dataclass
class Answer:
    sign: str | None  # None: no sign was taught yet
    similarity: float  # to the taught example, 1 = the same
    lead: float  # over the second best sign; small = unsure
    all: dict[str, float]


class Band:
    def __init__(self, metric: Metric, typical: Typical):
        self.metric, self.typical = metric, typical
        self.first: Wear | None = None  # the reference position of this wrist
        self.wear: Wear | None = None
        self.likeness = 1.0  # of the wrist fingerprints of this wear and the first one
        self.taught: dict[str, list[np.ndarray]] = {}
        self._level = self._first_level = None

    @staticmethod
    def load(path: str | Path | None = None) -> Band:
        """The model that comes with the package, or one from ``results/<name>/flexonce_model.npz``."""
        m = np.load(path or str(files("flexonce").joinpath("data/model.npz")))
        return Band(Metric(m["weights"].astype(np.float32)), Typical(m["typical_mean"], m["typical_spread"], m["typical_total"]))

    def put_on(self, emg: np.ndarray) -> Wear:
        """Learns from ordinary movement how the band sits now. Twenty seconds are enough, five minutes are better. No labels."""
        x = features(emg, unit=1.0)
        if len(x) < 3 * WINDOW:
            raise ValueError("at least six seconds of ordinary movement are needed")
        prints, dead = fingerprint(x)
        self.wear = Wear(dead, prints)
        if self.first is None:
            self.first = self.wear
        else:
            self.wear, self.likeness = register(self.wear, self.first)
        z = straighten(summary(x, np.arange(0, len(x) - WINDOW + 1, WINDOW // 2)), self.wear.matrix())
        self._level = usual_level(z, np.ones(len(z), bool), self._first_level)
        self._first_level = self._first_level or self._level
        return self.wear

    def vector(self, emg: np.ndarray) -> np.ndarray:
        """Two seconds of signal as 120 numbers that do not depend on how the band sits."""
        if self.wear is None:
            raise RuntimeError("put the band on first")
        x = features(emg, unit=1.0)
        if len(x) < WINDOW:
            raise ValueError(f"at least {(WINDOW - 1) * 20 + N_FFT} samples are needed")
        z = straighten(summary(x, np.array([0])), self.wear.matrix())
        return self.metric(remove_usual(z, self._level, self.typical, Recipe()))[0]

    def teach(self, sign: str, emg: np.ndarray) -> None:
        """One example is enough; more examples of the same sign are averaged."""
        self.taught.setdefault(sign, []).append(self.vector(emg))

    def forget(self, sign: str) -> None:
        self.taught.pop(sign, None)

    def recognize(self, emg: np.ndarray) -> Answer:
        v = self.vector(emg)
        found = {}
        for sign, examples in self.taught.items():
            m = np.mean(examples, 0)
            found[sign] = float(v @ m / np.linalg.norm(m))
        if not found:
            return Answer(None, 0.0, 0.0, {})
        order = sorted(found, key=lambda k: -found[k])
        return Answer(order[0], found[order[0]], found[order[0]] - (found[order[1]] if len(order) > 1 else 0.0), found)
