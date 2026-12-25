import numpy as np

from flexonce.archive import POSE_UNIT
from flexonce.metric import Scatter, describe_pose

rng = np.random.default_rng(0)


def test_pose_description_ignores_moments_without_tracking():
    pose = np.round(np.full((100, 20), 0.5) / POSE_UNIT).astype(np.int16)
    q, seen = describe_pose(pose, np.array([0]))
    assert np.allclose(q[0, :20], 0.5, atol=1e-3) and np.allclose(q[0, 20:], 0, atol=1e-3) and seen[0] == 1
    pose[30:60] = 0  # the cameras lost the hand
    q, seen = describe_pose(pose, np.array([0]))
    assert np.allclose(q[0, :20], 0.5, atol=1e-3) and np.allclose(q[0, 20:], 0, atol=1e-3) and np.isclose(seen[0], 0.7)


def made_up_hand(wears=(0, 0, 1, 1)):
    """Ten numbers per window: the first three follow the movement, the last three change whenever the band is put on again."""
    n = 60
    pose = np.concatenate([rng.normal(0, 0.6, (n, 3))] * len(wears))
    pose = pose @ np.eye(3, 60) * 3
    wear = np.repeat(np.arange(len(wears)), n)
    z = rng.normal(0, 0.3, (len(pose), 10))
    z[:, :3] += pose[:, :3]
    z[:, 7:] += rng.normal(0, 3, (len(wears), 3))[wear] + rng.normal(0, 1, (len(pose), 3))
    return z.astype(np.float32), pose.astype(np.float32), wear


def test_learns_to_ignore_what_changes_between_wears():
    s = Scatter(10)
    for _ in range(12):
        z, pose, wear = made_up_hand()
        s.add_hand(z, pose, np.ones(len(z)), wear, np.zeros(len(z), int), np.arange(len(z)) * 1000)
    weights = s.solve(dims=3).weights
    size = np.linalg.norm(weights, axis=1)
    assert size[:3].min() > 5 * size[7:].max()
    z, pose, wear = made_up_hand()
    y = s.solve(dims=3)(z)
    assert np.allclose(np.linalg.norm(y, axis=1), 1)
    first, second = y[wear == 0], y[wear == 1]  # the same 60 movements in two wears
    assert np.mean(np.argmax(first @ second.T, 1) == np.arange(60)) > 0.5
    plain = z / np.linalg.norm(z, axis=1, keepdims=True)
    assert np.mean(np.argmax(plain[wear == 0] @ plain[wear == 1].T, 1) == np.arange(60)) < 0.3


def test_moments_without_tracking_are_not_matched():
    z, pose, wear = made_up_hand()
    seen = np.full(len(z), 0.2)
    s = Scatter(10).add_hand(z, pose, seen, wear, np.zeros(len(z), int), np.arange(len(z)) * 1000)
    assert s.n_same == 0 and s.n_all == len(z)
    assert Scatter(10).add_hand(z[:0], pose[:0], seen[:0], wear[:0], wear[:0], wear[:0]).n_all == 0
