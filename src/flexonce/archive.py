"""Reads single recordings out of the public emg2pose archive without downloading the 463 GB file.

The archive is one uncompressed TAR on a web server that answers range requests, and every recording in it is an HDF5 file
with one uncompressed table. So a recording can be fetched with one request when its position is known (``data/index.csv.gz``,
made once by reading only the 25,254 TAR headers), and the table can be read without an HDF5 library.
"""

from __future__ import annotations

import io
import struct
import time
import urllib.request
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import firwin, resample_poly

URL = "https://fb-ctrl-oss.s3.amazonaws.com/emg2pose/emg2pose_dataset.tar"
METADATA_URL = "https://fb-ctrl-oss.s3.amazonaws.com/emg2pose/emg2pose_metadata.csv"
METADATA_BYTES = 5_674_462  # checked after the download
RATE_IN, RATE, POSE_RATE = 2000, 1000, 50  # Hz: archive, stored EMG, stored pose
EMG_UNIT, POSE_UNIT = 0.25, 1e-4  # stored whole numbers -> microvolts, radians
LOWPASS = firwin(61, 0.92, window=("kaiser", 5.0))  # passes up to 460 Hz before every second sample is dropped


def index() -> pd.DataFrame:
    """filename, offset and size (bytes) of every recording in the archive."""
    return pd.read_csv(io.BytesIO(files("flexonce").joinpath("data/index.csv.gz").read_bytes()), compression="gzip")


def fetch(url: str, offset: int = 0, size: int | None = None, tries: int = 6) -> bytes:
    """Bytes from the web (or from a local file, for tests)."""
    if "://" not in url:
        with open(url, "rb") as f:
            f.seek(offset)
            return f.read(size if size is not None else -1)
    for attempt in range(tries):
        try:
            headers = {} if size is None else {"Range": f"bytes={offset}-{offset + size - 1}"}
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as r:
                raw = r.read()
            if size is not None and len(raw) != size:
                raise OSError(f"got {len(raw)} of {size} bytes")
            return raw
        except OSError:  # includes urllib errors and time-outs
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError


def _field(raw: bytes, name: bytes, size: int) -> int:
    """Position of an array field inside a table row: name (padded to 8 bytes), position, then the type (class 10 = array)."""
    padded = name + b"\0" * (8 - len(name) % 8)
    i = raw.index(padded) + len(padded)
    if raw[i + 4] & 0x0F != 10 or struct.unpack_from("<I", raw, i + 8)[0] != size:
        raise ValueError(f"unexpected type of {name.decode()}")
    return struct.unpack_from("<I", raw, i)[0]


def table(raw: bytes, whole: bool = True) -> np.ndarray:
    """The rows of one recording: time (s), pose (20 joint angles, radians) and emg (16 electrodes, microvolts) at 2 kHz.

    Some recordings have one more field (no_ik_failure), therefore the positions are taken from the file header.
    With ``whole=False`` the bytes may stop early (only the first part of a long recording was fetched).
    The wireless band sometimes lost a few milliseconds. Then rows are missing, and the pieces before and after are simply joined: the
    muscle signals and the hand pose stay together, because they are in the same row.
    """
    if raw[:8] != b"\x89HDF\r\n\x1a\n":
        raise ValueError("not an HDF5 file")
    pose, emg = _field(raw, b"joint_angles", 80), _field(raw, b"emg", 64)
    row = emg + 64
    # the layout message (type 8, version 3, class 1: contiguous) holds the address and the size of the table
    j = raw.index(b"\x08\x00\x18\x00\x00\x00\x00\x00\x03\x01", raw.index(b"joint_angles\0")) + 10
    at, size = struct.unpack_from("<QQ", raw, j)
    if size % row or (whole and at + size > len(raw)):
        raise ValueError(f"unexpected table: {size} bytes at {at}, rows of {row} bytes")
    size = min(size, len(raw) - at)
    kind = np.dtype({"names": ["time", "pose", "emg"], "formats": ["<f8", ("<f4", 20), ("<f4", 16)], "offsets": [0, pose, emg], "itemsize": row})
    r = np.frombuffer(raw, kind, size // row, at)
    if len(r) < RATE_IN or abs(np.median(np.diff(r["time"])) * RATE_IN - 1) > 0.05:
        raise ValueError(f"{len(r)} rows, or not {RATE_IN} rows per second")
    return r


def lost_ms(r: np.ndarray) -> int:
    """How much time is missing between the rows of a recording."""
    step = np.diff(r["time"]) - 1 / RATE_IN
    return int(round(1000 * step[step > 0.5 / RATE_IN].sum()))


def compact(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """EMG at 1 kHz and pose at 50 Hz as 16-bit whole numbers: a ninth of the original size, 99.3 % of the signal power."""
    emg = resample_poly(np.nan_to_num(r["emg"].astype(np.float32)), 1, 2, axis=0, window=LOWPASS / LOWPASS.sum())
    pose = np.nan_to_num(r["pose"][:: RATE_IN // POSE_RATE].astype(np.float32))
    top = np.iinfo(np.int16).max
    return np.clip(np.round(emg / EMG_UNIT), -top, top).astype(np.int16), np.clip(np.round(pose / POSE_UNIT), -top, top).astype(np.int16)


def metadata(path: str | Path, url: str = METADATA_URL) -> pd.DataFrame:
    """The official table of all recordings (person, session, stage, hand, split), downloaded once."""
    path = Path(path)
    if not path.exists():
        raw = fetch(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return pd.read_csv(path)
