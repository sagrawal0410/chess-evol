"""Mixed starting positions, each reached by replaying a legal game."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ..seeding import derive_rng


class Curriculum:
    def __init__(self, cfg, num_iterations: int):
        self.cfg, self.num_iterations = cfg, num_iterations
        self.positions: dict[str, list[dict]] = defaultdict(list)
        if cfg.enabled:
            with Path(cfg.path).open() as f:
                for row in map(json.loads, f):
                    self.positions[row["kind"]].append(row)
            for kind, share in cfg.weights().items():
                if share and kind != "standard" and not self.positions[kind]:
                    raise ValueError(f"no {kind} positions in {cfg.path}")

    def pick(self, seed: int, game_id: str, iteration: int) -> dict | None:
        """The start of a game: None is the ordinary start. Depends only on its arguments."""
        if not self.cfg.enabled:
            return None
        rng = derive_rng(seed, "curriculum", game_id)
        weights = self.cfg.weights(iteration / max(1, self.num_iterations - 1))
        kind = list(weights)[int(rng.choice(len(weights), p=list(weights.values())))]
        if kind == "standard":
            return None
        pool = self.positions[kind]
        return pool[int(rng.integers(len(pool)))]
