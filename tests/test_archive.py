import numpy as np
import pandas as pd
import pytest

from flexonce import archive, prepare, synthetic


def recording(seconds, seed=0):
    r = np.random.default_rng(seed)
    n = int(seconds * 2000)
    t = np.arange(n) / 2000
    emg = (np.sin(2 * np.pi * 90 * t)[:, None] * np.arange(1, 17) * 5 + r.normal(size=(n, 16))).astype(np.float32)
    return emg, np.cumsum(r.normal(0, 0.001, (n, 20)), 0).astype(np.float32)


@pytest.mark.parametrize("extra", [False, True])
def test_reads_both_layouts_of_the_archive(extra):
    emg, pose = recording(3)
    raw = synthetic.recording_file(emg, pose, extra)
    r = archive.table(raw)
    assert np.array_equal(r["emg"], emg) and np.array_equal(r["pose"], pose)
    part = archive.table(raw[: 2048 + 156 * 4000], whole=False)
    assert 3900 < len(part) <= 4110 and np.array_equal(part["emg"], emg[: len(part)])
    with pytest.raises(ValueError):
        archive.table(raw[: len(raw) // 2])
    with pytest.raises(ValueError):
        archive.table(b"not a recording" * 100)


def test_short_gaps_of_the_wireless_band_are_joined_and_counted():
    emg, pose = recording(3)
    whole = archive.table(synthetic.recording_file(emg, pose))
    r = archive.table(synthetic.recording_file(emg, pose, lost=((1000, 0.012), (4000, 0.068))))
    assert np.array_equal(r["emg"], whole["emg"]) and np.array_equal(r["pose"], whole["pose"])
    assert archive.lost_ms(whole) == 0 and archive.lost_ms(r) == 80
    with pytest.raises(ValueError):  # another sampling rate
        archive.table(synthetic.recording_file(emg, pose, lost=tuple((k, 0.0005) for k in range(1, len(emg)))))


def test_compact_keeps_strength_and_time():
    emg, pose = recording(4)
    e, p = archive.compact(archive.table(synthetic.recording_file(emg, pose)))
    assert e.shape == (4000, 16) and p.shape == (200, 20)
    assert np.allclose(e.std(0) * archive.EMG_UNIT, emg.std(0), rtol=0.03)
    assert np.abs(p * archive.POSE_UNIT - pose[::40]).max() < 1e-4
    assert np.abs(e[500:1500, 15] * archive.EMG_UNIT - emg[1000:3000:2, 15]).mean() < 1.5  # no shift in time


def test_index_covers_the_whole_archive():
    i = archive.index()
    assert len(i) == 25253 and i.filename.is_unique
    assert (i.offset.sort_values().diff().dropna() > 0).all() and i["size"].sum() < 463e9


def test_download_can_be_interrupted_and_continued(tmp_path, monkeypatch, capsys):
    parts, rows, at = [], [], 0
    for k in range(5):
        raw = synthetic.recording_file(*recording(2 + k, k), extra_field=k % 2 == 1)
        rows.append(dict(filename=f"r{k}", offset=at, size=len(raw)))
        parts.append(raw)
        at += len(raw)
    store = tmp_path / "archive.tar"
    store.write_bytes(b"".join(parts))
    monkeypatch.setattr(archive, "index", lambda: pd.DataFrame(rows))
    stages = ["ShakaVulcanPeace", "GraspPunchCloseFar", "CoffeePanicPete", "OneHandedFreeStyle", "FingerFreeform"]
    meta = pd.DataFrame([dict(filename=f"r{k}", user=f"u{k % 2}", session=f"s{k}", side="left", stage=s, start=k, end=k + 1, split="train", held_out_user=False) for k, s in enumerate(stages)])
    d = prepare.choose(meta)
    assert len(d) == 4 and "r4" not in set(d.filename)  # an exercise that the study does not use
    out = tmp_path / "data"
    first = prepare.fetch_all(d, out, str(store), processes=1, threads=2)
    assert list(first.lost_ms) == [0] * 4
    log = (out / "done.txt").read_text().splitlines()
    (out / "done.txt").write_text("\n".join(log[:2]) + "\n" + log[2][:3])  # stopped in the middle of a line
    capsys.readouterr()
    again = prepare.fetch_all(d, out, str(store), processes=1, threads=2)
    assert "2 recordings to fetch" in capsys.readouterr().out
    assert first.frames.tolist() == again.frames.tolist()
    emg = np.fromfile(out / "emg.raw", np.int16).reshape(-1, 16)
    for r in again.itertuples():
        k = int(r.filename[1:])
        e, _ = archive.compact(archive.table(parts[k]))
        assert np.array_equal(emg[r.at * 20 : (r.at + r.frames) * 20], e[: r.frames * 20])
