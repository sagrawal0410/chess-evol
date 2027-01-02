"""Training loop, atomic checkpoints, resume, snapshots and metrics."""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import torch

from ..agents.adapter_bank import opponent_prefix
from ..agents.backends import make_actor
from ..config import Config, config_from_dict
from ..critic.stockfish import make_critic
from ..env.piece_registry import SLOTS
from .collector import Collector
from .live import LiveFeed
from .opponents import OpponentPool, TeamOpponent
from .ppo import phase_statistics, ppo_update
from .records import step_to_dict

PACKAGES = ("torch", "transformers", "peft", "tokenizers", "chess", "numpy")


def git_commit() -> str | None:
    root = Path(__file__).resolve().parents[2]
    try:
        run = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        )
        return run.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def provenance(config: Config, model_info: dict, critic) -> dict:
    return {
        "config": config.to_dict(),
        "model": model_info,
        "critic": critic.describe() if critic else None,
        "packages": {p: importlib.metadata.version(p) for p in PACKAGES},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": git_commit(),
        "roster": list(SLOTS),
    }


def write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def resolve_checkpoint(path) -> Path:
    """Accepts a checkpoint directory or a run directory (uses its LATEST)."""
    path = Path(path)
    if (path / "state.json").exists():
        return path
    latest = path / "LATEST"
    if latest.exists():
        return path / "checkpoints" / latest.read_text().strip()
    raise FileNotFoundError(f"no checkpoint in {path}")


def read_checkpoint(path) -> tuple[dict, dict]:
    path = resolve_checkpoint(path)
    tensors = torch.load(path / "tensors.pt", map_location="cpu", weights_only=True)
    return json.loads((path / "state.json").read_text()), tensors


class Trainer:
    def __init__(self, config: Config, resume: str | None = None):
        if config.model.backend == "random":
            raise ValueError("the random policy has nothing to train")
        self.config = config
        self.run_dir = Path(config.output_dir) / config.name
        if resume is None and (self.run_dir / "LATEST").exists():
            raise FileExistsError(
                f"{self.run_dir} already holds checkpoints; use --resume or another name"
            )
        sp = config.self_play
        self.actor, self.bank, self.model_info = make_actor(
            config, opponent_banks=sp.pool_size if sp.enabled else 0
        )
        self.bank.create_optimizers(config.ppo.lr, config.ppo.weight_decay)
        self.critic = make_critic(config.critic)
        self.pool = OpponentPool(config.rollout.opponent, config.critic.path, sp)
        self.snapshot_banks: dict[str, int] = {}  # snapshot version -> adapter bank
        self.collector = Collector(config, self.actor, self.critic, self.pool)
        self.iteration = 0
        if resume is not None:
            self._restore(resume)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.live = LiveFeed(self.run_dir, kind="training", iterations=config.num_iterations)
        self.collector.on_step = self._on_decision
        self.live.status("starting", iteration=self.iteration)
        info = provenance(config, self.model_info, self.critic)
        write_text_atomic(self.run_dir / "run.json", json.dumps(info, indent=2))

    # ---- snapshots -------------------------------------------------------------

    def _install_snapshot(self, version: str, state, bank: int) -> None:
        self.bank.load(state, opponent_prefix(bank))
        self.snapshot_banks[version] = bank
        self.pool.snapshots.append(
            TeamOpponent(self.actor.for_bank(opponent_prefix(bank)), version)
        )

    def add_snapshot(self) -> str | None:
        """Freeze the current learner as an opponent. Never replaces a snapshot that
        an unfinished game is still playing against; returns None if none is free."""
        size = self.config.self_play.pool_size
        free = [k for k in range(size) if k not in self.snapshot_banks.values()]
        if free:
            bank = free[0]
        else:
            busy = {id(s.opponent) for s in self.collector.active}
            idle = [o for o in self.pool.snapshots if id(o) not in busy]
            if not idle:
                return None
            self.pool.snapshots.remove(idle[0])
            bank = self.snapshot_banks.pop(idle[0].version)
        version = f"snapshot_v{self.actor.policy_version}"
        self._install_snapshot(version, self.bank.snapshot(), bank)
        return version

    # ---- checkpoints -----------------------------------------------------------

    def save(self) -> Path:
        """All files land in a temporary directory that is then renamed into place."""
        root = self.run_dir / "checkpoints"
        root.mkdir(parents=True, exist_ok=True)
        name = f"iter_{self.iteration:05d}"
        tmp = root / f".tmp_{name}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        torch.save(
            {
                "adapters": self.bank.snapshot(),
                "optimizers": self.bank.optimizer_state(),
                "snapshots": [
                    {
                        "version": o.version,
                        "bank": self.snapshot_banks[o.version],
                        "state": self.bank.snapshot(opponent_prefix(self.snapshot_banks[o.version])),
                    }
                    for o in self.pool.snapshots
                ],
            },
            tmp / "tensors.pt",
        )
        state = {
            **provenance(self.config, self.model_info, self.critic),
            "iteration": self.iteration,
            "policy_version": self.actor.policy_version,
            # RNG streams are pure functions of (seed, counters), so these suffice.
            "rng": {"seed": self.config.seed, "games_started": self.collector.games_started},
            "discarded_on_resume": [s.game_id for s in self.collector.active],
        }
        (tmp / "state.json").write_text(json.dumps(state, indent=2))
        final = root / name
        if final.exists():  # only after resuming from an earlier iteration
            shutil.rmtree(final)
        os.replace(tmp, final)
        write_text_atomic(self.run_dir / "LATEST", name)
        return final

    def _restore(self, path) -> None:
        state, tensors = read_checkpoint(path)
        ours, theirs = self.config.to_dict(), config_from_dict(state["config"]).to_dict()
        for key in ("model", "environment", "communication", "critic", "seed"):
            if ours[key] != theirs[key]:
                raise ValueError(f"cannot resume: config section {key!r} differs from checkpoint")
        if state["critic"] != self.critic.describe():
            raise ValueError(f"cannot resume: critic was {state['critic']}")
        self.bank.load(tensors["adapters"])
        self.bank.load_optimizer_state(tensors["optimizers"])
        for snap in tensors["snapshots"]:
            self._install_snapshot(snap["version"], snap["state"], snap["bank"])
        self.iteration = state["iteration"]
        self.actor.policy_version = state["policy_version"]
        # Unfinished games are dropped: data after a resume is freshly on-policy.
        self.collector.games_started = state["rng"]["games_started"]

    # ---- live feed -------------------------------------------------------------

    def _on_decision(self, step, count: int) -> None:
        self.live.append("decisions.jsonl", {"iteration": self.iteration + 1, **step_to_dict(step)})
        budget = self.config.rollout.learner_decisions_per_update
        self.live.status("playing games", iteration=self.iteration + 1, done=count, of=budget)

    def _on_ppo(self, slot: str, rows: int, info: dict) -> None:
        if "rows_done" in info:
            epochs = self.config.ppo.epochs
            done = (SLOTS.index(slot) + (info["epoch"] + info["rows_done"] / rows) / epochs) * 100
            self.live.status(
                "updating adapters", throttle=1.0, iteration=self.iteration + 1,
                adapter=slot, epoch=info["epoch"] + 1, done=round(done), of=100 * len(SLOTS),
            )  # fmt: skip
        else:
            self.live.append("ppo.jsonl", {"iteration": self.iteration + 1, "adapter": slot, **info})

    def _on_eval(self, session, decision, fen, count, games_done, games) -> None:
        self.live.status(
            "evaluating", iteration=self.iteration, done=games_done, of=games, decisions=count
        )

    # ---- loop ------------------------------------------------------------------

    def _write_replay(self, rollout) -> None:
        folder = self.run_dir / "replays"
        folder.mkdir(exist_ok=True)
        path = folder / f"iter_{self.iteration:05d}.jsonl"
        tokens = self.config.save_token_records
        with path.open("w") as f:
            for g in rollout.finished_games:
                f.write(json.dumps({"type": "game", **g}) + "\n")
            for s in rollout.steps:
                f.write(json.dumps({"type": "step", **step_to_dict(s, tokens)}) + "\n")

    def train_iteration(self) -> dict:
        cfg = self.config
        self.live.status("playing games", iteration=self.iteration + 1, done=0,
                         of=cfg.rollout.learner_decisions_per_update)  # fmt: skip
        rollout = self.collector.collect()
        start = time.perf_counter()
        ppo = ppo_update(self.actor, self.bank, rollout.steps, cfg.ppo, cfg.seed, self._on_ppo)
        update_seconds = time.perf_counter() - start
        self.iteration += 1
        self._write_replay(rollout)
        games = rollout.finished_games
        complete = [g for g in games if not g["truncated"]]
        metrics = {
            "iteration": self.iteration,
            "policy_version_collected": rollout.policy_version,
            "rollout": rollout.stats,
            "phases": phase_statistics(rollout.steps),
            "games": {
                "finished": len(games),
                "capped": len(games) - len(complete),
                "wins": sum(g["result"] == 1 for g in complete),
                "draws": sum(g["result"] == 0 for g in complete),
                "losses": sum(g["result"] == -1 for g in complete),
            },
            "by_start": {
                kind: {
                    "games": len(g),
                    "wins": sum(x["result"] == 1 for x in g),
                    "draws": sum(x["result"] == 0 for x in g),
                    "losses": sum(x["result"] == -1 for x in g),
                    "capped": sum(x["truncated"] for x in g),
                }
                for kind in sorted({x["start_kind"] for x in games})
                for g in [[x for x in games if x["start_kind"] == kind]]
            },
            "ppo": ppo,
            "ppo_seconds": update_seconds,
            "actor_totals": self.actor.stats.to_dict(),
            "prompts": {
                "longest": self.actor.prompts.longest,
                "memory_truncations": self.actor.prompts.truncations,
            },
        }
        from ..evaluation.metrics import decision_metrics

        behaviour = decision_metrics([s.decision for s in rollout.steps])
        metrics["behaviour"] = {
            k: behaviour[k]
            for k in ("self_vote_when_possible", "vote_top_share", "tie_fraction", "first_option")
        }
        sp = cfg.self_play
        if sp.enabled and self.iteration % sp.snapshot_interval == 0:
            metrics["snapshot_added"] = self.add_snapshot()
        ev = cfg.evaluation
        if ev.interval and self.iteration % ev.interval == 0:
            from ..evaluation.arena import run_arena

            metrics["evaluation"] = run_arena(
                cfg, self.actor, critic=self.critic, on_decision=self._on_eval
            ).summary
        with (self.run_dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps({"time": time.time(), **metrics}) + "\n")
        if self.iteration % cfg.checkpoint_interval == 0 or self.iteration == cfg.num_iterations:
            self.save()
        return metrics

    def train(self, on_iteration=None) -> list[dict]:
        history = []
        while self.iteration < self.config.num_iterations:
            history.append(self.train_iteration())
            if on_iteration:
                on_iteration(history[-1])
        self.live.status("finished", iteration=self.iteration)
        return history

    def close(self) -> None:
        self.critic.close()
        self.pool.close()
