"""Real-checkpoint integration. Opt in with RUN_QWEN=1 (downloads ~8 GB once).

One team decision per observation mode on a reduced roster, then a real
backward/optimizer step for two adapters.
"""
import os

import chess
import pytest
import torch

pytestmark = [
    pytest.mark.qwen,
    pytest.mark.skipif(os.environ.get("RUN_QWEN") != "1", reason="set RUN_QWEN=1"),
]

from chess_consciousness.agents.backends import make_actor
from chess_consciousness.agents.base import COMM, PROPOSAL, VOTE
from chess_consciousness.config import load_config
from chess_consciousness.env.chess_env import ChessEnv
from chess_consciousness.env.observations import Observer
from chess_consciousness.marl.ppo import update_adapter
from chess_consciousness.marl.team import TeamRuntime, decide
from chess_consciousness.seeding import derive_rng

SLOTS_USED = ("N_g", "K_e")


@pytest.fixture(scope="module")
def qwen():
    cfg = load_config("configs/qwen_local.yaml")
    actor, bank, _ = make_actor(cfg)
    return cfg, actor, bank


def small_team_env():
    """Legal game state is standard; only the voters are reduced, to keep this quick."""
    env = ChessEnv("q", opening=("e2e4", "e7e5"))
    living = env.registry.living
    env.registry.living = lambda c: [p for p in living(c) if p.id.slot in SLOTS_USED]
    legal = env.legal_by_slot
    env.legal_by_slot = lambda: {s: m for s, m in legal().items() if s in SLOTS_USED}
    return env


def test_labels_and_mask(qwen):
    _, actor, _ = qwen
    assert len(set(actor.codec.token_ids)) == 64
    assert actor.tokenizer.eos_token == "<|im_end|>" and actor.comm_mask[actor.eos_id]
    assert not actor.comm_mask[actor.tokenizer.convert_tokens_to_ids("<|im_start|>")]


@pytest.mark.parametrize("mode", ["global", "heterogeneous"])
def test_three_phases_and_isolated_update(qwen, mode):
    cfg, actor, bank = qwen
    team = TeamRuntime(Observer(mode), chess.WHITE, "q", 0, "learner")
    d = decide(actor, [(small_team_env(), team)])[0]
    assert {a.agent_id for a in d.agent_steps} == set(SLOTS_USED)
    bank.create_optimizers(1e-4)
    probe = next(iter(bank.base_params.values()))
    base_before = probe.detach().float().sum().item()
    for step in d.agent_steps:
        assert {s.phase for s in step.samples} == {COMM, PROPOSAL, VOTE}
        others = {s: [p.clone() for p in bank.parameters(s)] for s in (*SLOTS_USED, "P_a")}
        m = update_adapter(actor, bank, step.adapter_id, [(step, 1.0)], cfg.ppo, derive_rng(0))
        # Same unpadded kernel path in sampling and training: agreement despite bf16.
        assert m["initial_max_abs_log_ratio"] <= cfg.ppo.logratio_tolerance
        assert m["grad_norm"] > 0 and m["optimizer_steps"] == 1
        for s, old in others.items():
            same = all(torch.equal(a, b) for a, b in zip(old, bank.parameters(s)))
            assert same == (s != step.adapter_id)
    assert not any(p.requires_grad or p.grad is not None for p in bank.base_params.values())
    assert probe.detach().float().sum().item() == base_before
