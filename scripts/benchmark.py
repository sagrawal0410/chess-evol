"""Measure throughput, memory and log-prob agreement on this machine.

python -m scripts.benchmark --config configs/qwen_local.yaml --decisions 2 --ppo-rows 2

Plays a few real learner decisions, then runs one timed forward/backward per
requested agent step. The optimizer step size is zero, so weights never change.
"""
import argparse
import json
import platform
import threading
import time
from pathlib import Path

import torch

from chess_consciousness.agents.backends import make_actor
from chess_consciousness.config import load_config
from chess_consciousness.critic.stockfish import make_critic
from chess_consciousness.marl.collector import Collector
from chess_consciousness.marl.opponents import OpponentPool
from chess_consciousness.marl.ppo import update_adapter
from chess_consciousness.marl.trainer import provenance, write_text_atomic
from chess_consciousness.seeding import derive_rng


class PeakMemory:
    """CUDA keeps a true peak; MPS has none, so sample its driver allocation."""

    def __init__(self, device: torch.device):
        self.kind, self.peak, self._stop = device.type, 0, threading.Event()

    def __enter__(self):
        if self.kind == "cuda":
            torch.cuda.reset_peak_memory_stats()
        elif self.kind == "mps":
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def _poll(self):
        while not self._stop.wait(0.05):
            self.peak = max(self.peak, torch.mps.driver_allocated_memory())

    def __exit__(self, *exc):
        if self.kind == "cuda":
            self.peak = torch.cuda.max_memory_allocated()
        elif self.kind == "mps":
            self._stop.set()
            self._thread.join()

    @property
    def gb(self):
        return round(self.peak / 1e9, 2) if self.peak else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="section.key=value")
    ap.add_argument("--decisions", type=int, default=2)
    ap.add_argument("--ppo-rows", type=int, default=2, help="agent steps to backpropagate")
    ap.add_argument("--extrapolate", default="configs/global.yaml", help="config to size for")
    ap.add_argument("--out", help="write the JSON report to this file")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    cfg.rollout.learner_decisions_per_update = args.decisions
    cfg.rollout.parallel_games = min(cfg.rollout.parallel_games, args.decisions)
    cfg.rollout.segment_mode = "resume"
    if cfg.ppo.gae_lambda == 1.0:
        cfg.ppo.gae_lambda = 0.95
    start = time.perf_counter()
    actor, bank, info = make_actor(cfg)
    if bank is None:
        raise SystemExit("benchmark needs a model backend")
    load_seconds = time.perf_counter() - start
    critic = make_critic(cfg.critic)
    pool = OpponentPool(cfg.rollout.opponent, cfg.critic.path, cfg.self_play)
    try:
        with PeakMemory(actor.device) as rollout_memory:
            rollout = Collector(cfg, actor, critic, pool).collect()
        st = actor.stats.to_dict()
        prompt, sampled = sum(st["prompt_tokens"].values()), sum(st["sampled_tokens"].values())
        rows = {}
        for step in rollout.steps:
            for a in step.decision.agent_steps:
                if a.has_gradient:
                    rows.setdefault(a.adapter_id, []).append((a, 1.0))
        cfg.ppo.epochs, cfg.ppo.logratio_tolerance = 1, float("inf")
        bank.create_optimizers(lr=0.0)
        # Two adapters when possible, to exercise switching.
        picks = [(name, r[:1]) for name, r in list(rows.items())[: args.ppo_rows]]
        ppo_tokens = sum(
            len(s.prompt_input_ids) + len(s.output_ids)
            for _, r in picks
            for a, _ in r
            for s in a.samples
        )
        ppo_info = {}
        start = time.perf_counter()
        with PeakMemory(actor.device) as ppo_memory:
            for name, r in picks:
                ppo_info[name] = update_adapter(actor, bank, name, r, cfg.ppo, derive_rng(0, name))
        ppo_seconds = time.perf_counter() - start
        steps = rollout.stats["agent_steps"]
        n = rollout.stats["learner_decisions"]
        per_decision = rollout.stats["seconds"] / n
        per_row = ppo_seconds / max(1, len(picks))
        full = load_config(args.extrapolate)
        budget = full.rollout.learner_decisions_per_update
        critic_calls = max(1, critic.misses)
        report = {
            "machine": {"platform": platform.platform(), "device": str(actor.device)},
            "load_seconds": load_seconds,
            "rollout": {
                "learner_decisions": n,
                "agent_steps": steps,
                "seconds_per_decision": per_decision,
                "decisions_per_second": 1 / per_decision,
                "prompt_tokens": prompt,
                "sampled_tokens": sampled,
                "longest_prompt": actor.prompts.longest,
                "memory_truncations": actor.prompts.truncations,
                "peak_memory_gb": rollout_memory.gb,
                **st,
            },
            "critic": {
                "evaluations": critic.misses,
                "ms_per_evaluation": 1000 * critic.seconds / critic_calls,
                "cache_hit_rate": critic.hit_rate,
            },
            "ppo": {
                "agent_steps": len(picks),
                "tokens": ppo_tokens,
                "seconds_per_agent_step": per_row,
                "tokens_per_second": ppo_tokens / ppo_seconds,
                "peak_memory_gb": ppo_memory.gb,
                "initial_max_abs_log_ratio": max(
                    (x["initial_max_abs_log_ratio"] for x in ppo_info.values()), default=None
                ),
            },
            # Early-game prompts and piece counts; an extrapolation, not a measurement.
            "extrapolated_hours_per_update": {
                "config": full.name,
                "decisions": budget,
                "rollout": budget * per_decision / 3600,
                "ppo": budget * (steps / n) * full.ppo.epochs * per_row / 3600,
            },
            "provenance": provenance(cfg, info, critic),
        }
    finally:
        critic.close()
        pool.close()
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(Path(args.out), text)
    print(json.dumps({k: v for k, v in report.items() if k != "provenance"}, indent=2))


if __name__ == "__main__":
    main()
