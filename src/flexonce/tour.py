"""``flexonce try``: the whole idea on made-up people, without the dataset. It shows that the code works, nothing more."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import dataset, study, synthetic
from .archive import EMG_UNIT
from .band import Band
from .signs import EMOJI, SIGNS

SECOND = 1000  # samples


def tour(folder: Path) -> float:
    t0 = time.time()
    print("Making eight made-up people. Each puts the band on three times, a little differently every time.")
    d = synthetic.make(folder)
    dataset.build(folder, d, workers=1)
    data = dataset.load(folder)
    design = study.design_people(data.recordings)
    t = study.typical(data, design)
    user = sorted(set(data.wears.user[data.wears.signs]) - set(design))[0]
    study._open(str(folder))
    learners = [h for h, u in zip(data.wears.hand, data.wears.user) if u not in design and u != user]
    scatters = {h: study.learn_hand((h, study.Recipe(), t)) for h in dict.fromkeys(learners)}
    print(f"Learned the comparison from {len(scatters)} other wrists in closed form ({time.time() - t0:.0f} s so far).\n")

    band = Band(study.total(scatters, list(scatters)).solve(), t)
    emg = np.memmap(folder / "emg.raw", np.int16, "r").reshape(-1, 16) * EMG_UNIT
    w = data.wears[(data.wears.user == user) & data.wears.signs]
    hand = w.hand.iloc[0]
    w = w[w.hand == hand]

    def movement(i: int) -> np.ndarray:
        r = data.recordings[(data.recordings.wear == w.wear[i]) & (data.recordings.group == "practice")]
        return np.concatenate([emg[a * 20 : (a + n) * 20] for a, n in zip(r["at"], r.frames)])

    def moments(i: int, sign: int) -> list[np.ndarray]:
        k = data.windows[(data.windows.wear == i) & (data.windows.kind == "sign") & (data.windows.label == sign)]
        at = data.recordings["at"].values[k.rec] + k.start.values
        return [emg[a * 20 : a * 20 + 2 * SECOND + 64] for a in at]

    first, second = w.index[:2]
    band.put_on(movement(first))
    print("The band is on. One example of 2 seconds for each sign:")
    for g, sign in enumerate(SIGNS):
        band.teach(sign, moments(first, g)[2])
        print(f"  {EMOJI[sign]}  {sign}")
    now = band.put_on(movement(second))
    print(f"\nTaken off and put on again. The band finds out by itself that it is turned by {now.turn:g} electrodes (true: {data.recordings.truth[data.recordings.wear == w.wear[second]].iloc[0]}).")
    right = many = 0
    for g, sign in enumerate(SIGNS):
        said = [band.recognize(m).sign for m in moments(second, g)]
        right, many = right + said.count(sign), many + len(said)
        print(f"  {EMOJI[sign]}  recognized in {said.count(sign)} of {len(said)} moments")
    print(f"\n{right} of {many} right. Real people are much harder: see the results in the README. ({time.time() - t0:.0f} s)")
    return right / many
