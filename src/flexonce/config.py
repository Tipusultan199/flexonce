"""The settings of a study, read from a small YAML file."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

from .nets import GOALS, Plan
from .study import RECIPES


@dataclass
class Config:
    name: str = "main"
    people: int | None = None  # None: everybody
    folds: int = 5
    seeds: int = 2  # networks per fold
    recipes: list[str] = field(default_factory=lambda: list(RECIPES))
    fewer_people: list[int] = field(default_factory=lambda: [10, 20, 40, 80])  # how many training people are enough?
    draws_of_people: int = 3
    goals: list[str] = field(default_factory=lambda: list(GOALS))
    steps: int = 4000  # of every network
    batch: int = 512
    tuning: list[dict] = field(default_factory=lambda: [dict(front=f, rate=r, width=w) for f in ("features", "raw") for r, w in ((1e-3, 128), (2e-3, 192), (3e-3, 256))])

    @staticmethod
    def load(path: str | Path) -> Config:
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        unknown = set(d) - {f.name for f in fields(Config)}
        if unknown:
            raise SystemExit(f"{path}: unknown settings {sorted(unknown)}")
        c = Config(**d)
        for given, known in ((c.recipes, RECIPES), (c.goals, GOALS)):
            if set(given) - set(known):
                raise SystemExit(f"{path}: unknown names {sorted(set(given) - set(known))}")
        return c

    def plans(self, goal: str) -> list[Plan]:
        return [Plan(goal=goal, steps=self.steps, batch=self.batch, **{k: float(v) if k == "rate" else v for k, v in t.items()}) for t in self.tuning]

    def dump(self) -> dict:
        return asdict(self)
