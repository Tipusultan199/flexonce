import numpy as np
import torch

from flexonce import signals
from flexonce.ondevice import SignalNumbers

rng = np.random.default_rng(0)


def test_a_tone_shows_up_in_its_own_band():
    t = np.arange(4000) / 1000
    for low, high in zip(signals.BANDS[:-1], signals.BANDS[1:]):
        x = np.zeros((4000, 16))
        x[:, 5] = 50 * np.sin(2 * np.pi * (low + high) / 2 * t)
        f = signals.features(x, unit=1.0).mean(0)
        assert f[5, :6].argmax() == list(signals.BANDS).index(low)
        assert f[5, :6].max() > f[9, :6].max() + 2  # a hundred times more power than a silent electrode


def test_neighbours_that_see_the_same_signal_are_similar_and_a_delay_shows_who_is_ahead():
    s = np.convolve(rng.normal(size=5000), np.ones(8) / 8, "same") * 40
    x = rng.normal(size=(4000, 16)) * 0.5
    x[:, 3], x[:, 4] = s[10:4010], s[10:4010]
    f = signals.features(x, unit=1.0).mean(0)
    assert f[4, 6] > 1.8 and abs(f[4, 7]) < 0.1  # the first range, next electrode: in step
    assert abs(f[10, 6]) < 0.3
    x[:, 4] = s[7:4007]  # electrode 4 gets everything 3 ms later than electrode 3
    late = signals.features(x, unit=1.0).mean(0)[4, 7]
    x[:, 4] = s[13:4013]  # now 3 ms earlier
    early = signals.features(x, unit=1.0).mean(0)[4, 7]
    assert early > 0.5 > -0.5 > late


def test_electrodes_without_contact_are_found_and_filled():
    x = rng.normal(size=(6000, 16)) * 30
    x[:, [0, 1, 12]] *= 0.02
    f = signals.features(x, unit=1.0)
    bad = signals.dead_electrodes(f)
    assert list(np.flatnonzero(bad)) == [0, 1, 12]
    g = signals.fill(f, bad)
    working = np.setdiff1d(np.arange(16), [0, 1, 12])
    assert np.allclose(g[:, working, :6], f[:, working, :6])
    assert np.allclose(g[:, 0, 0], f[:, 15, 0] * 2 / 3 + f[:, 2, 0] / 3, atol=1e-5)  # electrode 0 lies between 15 and 2


def test_the_layer_for_devices_gives_the_same_numbers():
    x = rng.normal(size=(3, 2044, 16)) * 40
    a = np.stack([signals.features(v, unit=1.0) for v in x])
    b = SignalNumbers()(torch.from_numpy(x.astype(np.float32))).numpy()
    assert a.shape == b.shape == (3, 100, 16, signals.KINDS)
    assert np.abs(a - b).max() < 1e-4


def test_summary_is_average_and_spread():
    f = rng.normal(size=(300, 16, signals.KINDS)).astype(np.float32)
    s = signals.summary(f, np.array([0, 150]))
    assert np.allclose(s[1, :, : signals.KINDS], f[150:250].mean(0), atol=1e-4)
    assert np.allclose(s[1, :, signals.KINDS :], f[150:250].std(0), atol=1e-4)
