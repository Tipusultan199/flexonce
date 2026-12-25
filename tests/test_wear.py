import numpy as np

from flexonce import signals, wear
from flexonce.wear import Wear


def ring(seed=0):
    """A made-up wrist: muscles at their own places switch on and off, and reach the electrodes on their right a little later."""
    r = np.random.default_rng(seed)
    place, x = r.uniform(0, 16, 8), r.normal(size=(12000, 16))
    for p in place:
        active = np.repeat(r.uniform(0.02, 1, 41) ** r.uniform(0.3, 3), 300)[:12100]
        s = np.convolve(r.normal(size=12100), np.ones(3) / 3, "same") * r.uniform(20, 120) * active
        for e in range(16):
            away = (e - p + 8) % 16 - 8
            x[:, e] += np.roll(s, int(np.round(away)))[50:12050] * np.exp(-((away / 1.8) ** 2))
    return x


def test_every_position_is_found_also_the_wrong_way_round():
    x = ring()
    first = Wear(*wear.fingerprint(signals.features(x[:6000], unit=1.0))[::-1])
    for mirrored in (False, True):
        for k in range(16):
            y = x[6000:][:, ::-1] if mirrored else x[6000:]
            y = np.roll(y, k, 1)  # what the electrodes of a turned band would measure
            f = signals.features(y, unit=1.0)
            found, fit = wear.register(Wear(*wear.fingerprint(f)[::-1]), first)
            assert found.mirrored == mirrored and fit > 0.8
            back = wear.straighten(f, found.matrix()).mean(0)
            assert np.abs(back - signals.features(x[6000:], unit=1.0).mean(0)).max() < 1e-3


def test_mirroring_signals_or_numbers_is_the_same():
    x = ring(1)[:3000]
    f, g = signals.features(x, unit=1.0), signals.features(x[:, ::-1], unit=1.0)
    assert np.allclose(g, wear.mirror(f), atol=1e-5)
    at = np.array([0, 40])
    assert np.allclose(signals.summary(g, at), wear.mirror(signals.summary(f, at)), atol=1e-5)
    assert np.allclose(wear.fingerprint(g)[0], wear.mirror(wear.fingerprint(f)[0]), atol=1e-5)
    assert np.allclose(wear.mirror(wear.mirror(f)), f)


def test_half_an_electrode_mixes_two_neighbours():
    v = np.arange(16, dtype=np.float32)
    assert np.allclose(wear.turn_ring(v, 0.5)[5], (v[5] + v[4]) / 2)
    assert np.allclose(wear.turn_ring(v, -2), np.roll(v, -2))
    assert np.allclose(wear.turn_ring(v, 16), v)


def test_dead_electrodes_do_not_disturb_the_search():
    x = ring(2)
    first = Wear(*wear.fingerprint(signals.features(x[:6000], unit=1.0))[::-1])
    y = np.roll(x[6000:], 3, 1)
    y[:, [0, 1]] *= 0.01
    found, _ = wear.register(Wear(*wear.fingerprint(signals.features(y, unit=1.0))[::-1]), first)
    assert found.dead.sum() == 2 and found.turn == -3 and not found.mirrored
