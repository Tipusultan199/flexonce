"""Deep networks as comparison: the usual ways to learn from muscle signals, trained on the same people and judged by the same protocol.

``classes``   recognizes which of the known exercises is done (the classic way)
``pose``      estimates the hand pose from the muscle signals (Meta's emg2pose idea)
``contrast``  brings a muscle window and the hand pose of the same moment together (the idea of Apple's CPEP, without their transformers)
``match``     brings two muscle windows from different wears together when the hand did the same (the idea of FlexOnce, as a network)

All of them share one small convolutional body (0.2 to 0.8 million weights). They are not re-implementations of the published systems.
"""

from __future__ import annotations

import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .archive import EMG_UNIT, POSE_UNIT
from .dataset import Data
from .ondevice import SAMPLES, SignalNumbers
from .signals import BANDS, ELECTRODES, HOP, KINDS, WINDOW
from .wear import straightener, turn_ring

B = len(BANDS) - 1
GOALS = ("classes", "pose", "contrast", "match")
OUT = 128  # numbers in the learned vector
POSE = 60  # average, spread and speed of the 20 joint angles
CELLS = 10  # steps per electrode in the table of small turns


@dataclass(frozen=True)
class Plan:
    """One network and how it is trained."""

    goal: str = "match"
    front: str = "features"  # the network sees the "features" of signals.py or the "raw" samples
    register: bool = True  # the ring is turned back before the network sees it; otherwise random turns during training
    width: int = 192
    blocks: int = 5
    drop: float = 0.1
    steps: int = 4000
    batch: int = 512
    rate: float = 2e-3
    turns: float = 0.4  # largest random turn during training, in electrodes (whole wears are turned)
    noise: float = 0.15
    temperature: float = 0.1
    seed: int = 0


class Encoder(nn.Module):
    """Two seconds of 16 electrodes -> averages and spreads of the last layer (2 x width numbers) -> learned vector."""

    def __init__(self, plan: Plan, classes: int):
        super().__init__()
        w, self.goal = plan.width, plan.goal
        if plan.front == "features":
            self.front = nn.Conv1d(ELECTRODES * KINDS, w, 4, 2, 1)
        else:
            self.front = nn.Sequential(nn.Conv1d(ELECTRODES, 96, 25, 5, 12), nn.GroupNorm(8, 96), nn.GELU(), nn.Conv1d(96, w, 9, 4, 4), nn.GroupNorm(8, w), nn.GELU(), nn.Conv1d(w, w, 4, 2, 1))
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.GroupNorm(8, w), nn.GELU(), nn.Conv1d(w, w, 3, padding=2**k, dilation=2**k), nn.GroupNorm(8, w), nn.GELU(), nn.Dropout1d(plan.drop), nn.Conv1d(w, w, 1))
            for k in range(plan.blocks)
        )
        self.norm = nn.LayerNorm(2 * w)
        self.out = nn.Linear(2 * w, {"classes": classes, "pose": POSE}.get(plan.goal, OUT))
        self.of_pose = nn.Sequential(nn.Linear(POSE, 256), nn.GELU(), nn.LayerNorm(256), nn.Linear(256, OUT)) if plan.goal == "contrast" else None
        self.scale = nn.Parameter(torch.tensor(math.log(1 / plan.temperature)))

    def pooled(self, x: torch.Tensor) -> torch.Tensor:
        """x: windows x time x 16 (x 24)"""
        h = self.front(x.flatten(2).transpose(1, 2))
        for b in self.blocks:
            h = h + b(h)
        return torch.cat([h.mean(-1), (h.var(-1) + 1e-4).sqrt()], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.norm(self.pooled(x)))

    def own_vector(self, h: torch.Tensor) -> torch.Tensor:
        """What the network itself offers for a comparison: for the classic way the last layer, otherwise its output."""
        return self.norm(h) if self.goal == "classes" else self.out(self.norm(h))


@lru_cache(maxsize=None)
def _matrix(dead: tuple[bool, ...], turn: float, mirrored: bool) -> np.ndarray:
    """``Wear.matrix``, but every combination is calculated only once (many wears share theirs)."""
    return straightener(np.array(dead), turn, mirrored)


class Inputs:
    """Windows of the stored signals. They stay on disk (and in its cache, shared by all runs); only batches go to the graphics card."""

    def __init__(self, data: Data, front: str, register: bool, device: str):
        rec = data.recordings
        self.wear_of = rec.wear.map(dict(zip(data.wears.wear, data.wears.index))).values.astype(np.int64)
        self.at, self.front, self.register, self.device = rec["at"].values, front, register, device
        self.samples = SAMPLES if front == "features" else WINDOW * HOP
        self.store = np.memmap(data.folder / "emg.raw", np.int16, "r").reshape(-1, ELECTRODES)
        self.pose = np.memmap(data.folder / "pose.raw", np.int16, "r").reshape(-1, 20)
        self.numbers = SignalNumbers().to(device)
        m, level, scale = [], [], []
        for i in range(len(data.wears)):
            w = data.wear(i)
            m.append(_matrix(tuple(w.dead), w.turn if register else 0.0, register and w.mirrored))
            level.append(w.fingerprint[:, :B])  # usual level (dead electrodes are already repaired in it)
            scale.append(np.sqrt((w.fingerprint[:, 2 * B : 3 * B] ** 2).mean()) + 0.1)
        m, level = np.stack(m), np.stack(level)
        if front == "raw":  # usual amplitude of every electrode, from its usual power in the bands
            amplitude = np.sqrt((10.0**level * np.diff(BANDS)).sum(-1))
            level = 1 / (0.5 * amplitude + 0.5 * amplitude.mean(1, keepdims=True) + 1e-3)
            m = m[:, 0]
        self.matrix, self.level, self.scale = (torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).to(device) for v in (m, level, np.array(scale)))

    def cut(self, rec: np.ndarray, start: np.ndarray) -> torch.Tensor:
        out = np.empty((len(rec), self.samples, ELECTRODES), np.int16)
        for i, a in enumerate((self.at[rec] + start) * HOP):
            out[i] = self.store[a : a + self.samples]
        return self._pin(torch.from_numpy(out))

    def cut_pose(self, rec: np.ndarray, start: np.ndarray) -> torch.Tensor:
        return self._pin(torch.from_numpy(np.stack([self.pose[a : a + WINDOW] for a in self.at[rec] + start])))

    def _pin(self, x: torch.Tensor) -> torch.Tensor:
        return x.pin_memory() if self.device.startswith("cuda") else x

    def ready(self, x: torch.Tensor, rec: np.ndarray, extra: torch.Tensor | None = None, turned: int = 0) -> torch.Tensor:
        """Scale by the usual level of the wear, repair dead electrodes, turn the ring back (if this is switched on).

        ``extra``: windows x 16 x 16, a small additional turn (training). ``turned``: the band sits this many electrodes further, and
        nobody corrects it (simulated).
        """
        assert not (turned and self.register), "a turned band must be registered again"
        x = x.to(self.device, non_blocking=True).float()
        w = torch.from_numpy(self.wear_of[rec]).to(self.device)
        m, level = self.matrix[w], self.level[w]
        if self.front == "raw":
            m = m if extra is None else extra @ m
            x = torch.einsum("bte,boe->bto", x * (EMG_UNIT * 8) * level[:, None], m)
        else:
            m = m if extra is None else extra[:, None] @ m
            x = self.numbers(x * EMG_UNIT)
            x = torch.cat([(x[..., :B] - level[:, None]) / self.scale[w][:, None, None, None], x[..., B:]], -1)
            x = torch.einsum("btek,bkoe->btok", x, m)
        return torch.roll(x, turned, 2) if turned else x


def small_turns(device: str, reach: float = 3.0) -> torch.Tensor:
    """Turning matrices for -reach ... reach in steps of a tenth of an electrode."""
    eye = np.eye(ELECTRODES, dtype=np.float32)
    n = int(reach * CELLS)
    return torch.from_numpy(np.stack([turn_ring(eye, k / CELLS) for k in range(-n, n + 1)])).to(device)


class Batches:
    """Draws training windows: which recording, which moment, and what the hand did."""

    def __init__(self, data: Data, inputs: Inputs, wears: np.ndarray, plan: Plan, device: str):
        self.plan, self.inputs, self.device = plan, inputs, device
        rec = data.recordings
        self.stage = rec.stage.astype("category").cat.codes.values.astype(np.int64)
        self.classes = int(self.stage.max() + 1) * 3
        self.length = rec.frames.values
        self.frames = np.maximum(self.length - WINDOW - 4, 1)
        mine = np.isin(inputs.wear_of, wears) & (self.length > WINDOW + 10)
        self.pool = np.flatnonzero(mine & rec.group.isin(["practice"] if plan.goal == "classes" else ["practice", "free"]).values)
        self.share = self.frames[self.pool] / self.frames[self.pool].sum()
        self.turns = small_turns(device)
        by: dict = {}  # pairs of wears of one wrist with the same exercises
        for k in np.flatnonzero(mine & (rec.group == "practice").values):
            by.setdefault(inputs.wear_of[k], {}).setdefault(self.stage[k], []).append(k)
        hand, ws, self.pairs = data.wears.hand.values, sorted(by), []
        for i, a in enumerate(ws):
            for b in ws[:i]:
                both = sorted(set(by[a]) & set(by[b])) if hand[a] == hand[b] else []
                if len(both) >= 3:
                    self.pairs.append(([by[a][s] for s in both], [by[b][s] for s in both]))

    def stream(self, rng: np.random.Generator, ahead: int = 4, threads: int = 2):
        """Batches without end; the next ones are read in the background."""
        def load(rec, start, group):
            return rec, start, group, self.inputs.cut(rec, start), self.inputs.cut_pose(rec, start)

        with ThreadPoolExecutor(threads) as pool:
            waiting = deque(pool.submit(load, *self.draw(rng)) for _ in range(ahead))
            while True:
                waiting.append(pool.submit(load, *self.draw(rng)))
                yield waiting.popleft().result()

    def draw(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Recording, start, and number of the wear within the batch (windows of one wear are turned together)."""
        n = self.plan.batch
        if self.plan.goal != "match":
            rec = rng.choice(self.pool, n, p=self.share)
            group = np.arange(n)
        else:  # some pairs of wears, 6 exercises each, 6 moments of each exercise in both wears
            rec, group = [], []
            for g, k in enumerate(rng.choice(len(self.pairs), n // 72, replace=len(self.pairs) < n // 72)):
                chosen = rng.choice(len(self.pairs[k][0]), 6, replace=len(self.pairs[k][0]) < 6)
                for side in (0, 1):
                    rec += [rng.choice(self.pairs[k][side][s]) for s in chosen for _ in range(6)]
                    group += [2 * g + side] * 36
            rec, group = np.array(rec), np.array(group)
        return rec, (rng.random(len(rec)) * self.frames[rec]).astype(np.int64), group

    def movement(self, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Average, spread and speed of the joint angles in these windows, and the share of frames in which the hand was tracked."""
        p = p.to(self.device, non_blocking=True)
        seen = (p != 0).any(-1, keepdim=True).float()
        p = p.float() * POSE_UNIT
        n = seen.sum(1).clamp(min=1)
        mean = (p * seen).sum(1) / n
        spread = (((p - mean[:, None]) ** 2 * seen).sum(1) / n).sqrt()
        speed = ((p[:, 1:] - p[:, :-1]).abs() * seen[:, 1:] * seen[:, :-1]).sum(1) / n * 5
        return torch.cat([mean, 1.5 * spread, 1.5 * speed], 1), seen.mean((1, 2))

    def disturb(self, x: torch.Tensor) -> torch.Tensor:
        """Small random changes, so that a network does not rely on single numbers."""
        n, a, d = len(x), self.plan.noise, x.device
        if x.dim() == 4:
            x = x.clone()
            x[..., :B] += a * (torch.randn(n, 1, ELECTRODES, 1, device=d) + torch.randn(n, 1, 1, B, device=d))
            x += 0.1 * torch.randn_like(x)
            return x * (torch.rand(n, 1, ELECTRODES, 1, device=d) > 0.05)
        x = x * torch.exp(1.5 * a * torch.randn(n, 1, ELECTRODES, device=d) + a * torch.randn(n, 1, 1, device=d))
        return (x + 0.08 * torch.randn_like(x)) * (torch.rand(n, 1, ELECTRODES, device=d) > 0.05)

    def turn(self, group: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
        reach = self.plan.turns if self.plan.register else 1.0 + self.plan.turns
        k = np.round(rng.uniform(-reach, reach, group.max() + 1) * CELLS).astype(np.int64) + len(self.turns) // 2
        return self.turns[torch.from_numpy(k[group]).to(self.device)]


def matching_loss(z: torch.Tensor, q: torch.Tensor, seen: torch.Tensor, stage: torch.Tensor, scale: torch.Tensor, near: float = 0.02) -> torch.Tensor:
    """Every moment must find the moments with the same hand movement in the other wear, among 36 moments of six exercises."""
    z, q, seen, stage = (v.reshape(-1, 2, 36, *v.shape[1:]) for v in (F.normalize(z, dim=1), q, seen, stage))
    s = z[:, 0] @ z[:, 1].transpose(1, 2) * scale.exp().clamp(max=60)
    d = torch.cdist(q[:, 0], q[:, 1]) ** 2 / 20
    same = stage[:, 0, :, None] == stage[:, 1, None, :]
    ok = (seen[:, 0, :, None] > 0.6) & (seen[:, 1, None, :] > 0.6)
    loss, low = 0.0, torch.finfo(torch.float32).min / 4
    for a, b, c, e in ((s, d, ok, same), tuple(v.transpose(1, 2) for v in (s, d, ok, same))):
        usable = c & (e | (b > 0.05))  # similar movements of other exercises are neither right nor wrong
        right = torch.where(usable & e, -b / (2 * near), low).softmax(-1)
        has = torch.where(usable & e, b, 9.0).amin(-1) < 2.5 * near
        each = -(right * torch.where(usable, a, low).log_softmax(-1)).sum(-1)
        loss = loss + 0.5 * (each * has).sum() / has.sum().clamp(min=1)
    return loss


def train(data: Data, wears: np.ndarray, plan: Plan, device: str, say=None) -> tuple[Encoder, list[float]]:
    """Trains one network on the exercises (and free movement) of these wears."""
    torch.manual_seed(plan.seed)
    rng = np.random.default_rng(plan.seed)
    inputs = Inputs(data, plan.front, plan.register, device)
    batches = Batches(data, inputs, wears, plan, device)
    net = Encoder(plan, batches.classes).to(device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=plan.rate, weight_decay=0.05)
    rates = torch.optim.lr_scheduler.OneCycleLR(opt, plan.rate, total_steps=plan.steps, pct_start=min(0.5, max(0.1, 3 / plan.steps)))
    fast = torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda"))
    stage = torch.from_numpy(batches.stage).to(device)
    log, t0, source = [], time.time(), batches.stream(rng)
    for step in range(plan.steps):
        rec, start, group, x, p = next(source)
        x = batches.disturb(inputs.ready(x, rec, batches.turn(group, rng)))
        with fast:
            z = net(x)
        z = z.float()
        q, seen = batches.movement(p)
        good, s = seen > 0.6, stage[torch.from_numpy(rec).to(device)]
        if plan.goal == "classes":
            third = torch.from_numpy(((start + 50) * 3 // np.maximum(batches.length[rec], 1)).clip(0, 2)).to(device)
            loss = F.cross_entropy(z, s * 3 + third, label_smoothing=0.1)
        elif plan.goal == "pose":
            loss = F.smooth_l1_loss(z[good], q[good] * 3)
        elif plan.goal == "contrast":
            a, b = F.normalize(z[good], dim=1), F.normalize(net.of_pose(q[good]), dim=1)
            table = a @ b.T * net.scale.exp().clamp(max=60)
            aim = torch.arange(len(a), device=device)
            loss = (F.cross_entropy(table, aim) + F.cross_entropy(table.T, aim)) / 2
        else:
            loss = matching_loss(z, q, seen, s, net.scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        rates.step()
        if step % 50 == 0 or step == plan.steps - 1:
            log.append(float(loss.detach()))
            if say and (step % 1000 == 0 or step == plan.steps - 1):
                say(f"step {step}: loss {np.mean(log[-10:]):.3f}, {time.time() - t0:.0f} s")
    source.close()
    return net.eval(), log


@torch.no_grad()
def embed(net: Encoder, inputs: Inputs, rec: np.ndarray, start: np.ndarray, turned: int = 0, size: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Vectors of windows: the averages and spreads of the last layer, and what the network itself offers for a comparison."""
    wide = net.norm.normalized_shape[0]
    a, b = [torch.zeros(0, wide)], [torch.zeros(0, wide if net.goal == "classes" else net.out.out_features)]
    with ThreadPoolExecutor(2) as pool:
        parts = [slice(i, i + size) for i in range(0, len(rec), size)]
        waiting = deque(pool.submit(inputs.cut, rec[p], start[p]) for p in parts[:3])
        for k, p in enumerate(parts):
            if k + 3 < len(parts):
                waiting.append(pool.submit(inputs.cut, rec[parts[k + 3]], start[parts[k + 3]]))
            h = net.pooled(inputs.ready(waiting.popleft().result(), rec[p], turned=turned))
            a.append(h.float().cpu())
            b.append(net.own_vector(h).float().cpu())
    return torch.cat(a).numpy(), torch.cat(b).numpy()


def describe(plan: Plan) -> dict:
    return asdict(plan)
