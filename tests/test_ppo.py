"""Shared advantages, gradient direction, and strict adapter isolation."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from chess_consciousness.critic.stockfish import MaterialCritic
from chess_consciousness.env.piece_registry import SLOTS
from chess_consciousness.marl.collector import Collector
from chess_consciousness.marl.opponents import OpponentPool
from chess_consciousness.marl.ppo import (
    PPOError, clipped_objective, group_by_adapter, ppo_update, update_adapter,
)  # fmt: skip
from chess_consciousness.seeding import derive_rng


def collect(cfg, actor):
    return Collector(cfg, actor, MaterialCritic(), OpponentPool("random_legal")).collect()


def flat(bank, name):
    return torch.cat([p.detach().flatten().clone() for p in bank.parameters(name)])


def test_clipped_objective_values():
    lr = torch.log(torch.tensor([1.5, 0.5, 1.5, 0.5]))
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0])
    out = clipped_objective(lr, adv, 0.2)
    torch.testing.assert_close(out, torch.tensor([1.2, 0.5, -1.5, -0.8]))


def test_every_living_agent_gets_the_same_normalized_advantage(cfg, tiny):
    actor, _ = tiny
    steps = collect(cfg, actor).steps
    raw = np.array([s.advantage_raw for s in steps])
    norm = np.array([s.advantage_normalized for s in steps])
    assert len(steps) == 4
    if raw.std() > 1e-6:  # statistics over team decisions, not over agent copies
        np.testing.assert_allclose(norm, (raw - raw.mean()) / (raw.std() + 1e-8), rtol=1e-6)
    groups = group_by_adapter(steps, actor.policy_version)
    for slot in SLOTS:
        want = [
            s.advantage_normalized
            for s in steps
            if slot in {a.agent_id for a in s.decision.agent_steps}
        ]
        assert [adv for _, adv in groups[slot]] == want


@pytest.mark.parametrize("checkpointing", [False, True])
def test_ratio_is_one_before_update_and_base_is_frozen(cfg, tiny, checkpointing):
    actor, bank = tiny
    inner = bank.model.base_model.model
    if checkpointing:
        inner.activation_checkpointing_enable({"use_reentrant": False})
    base = {k: p.detach().clone() for k, p in bank.base_params.items()}
    opponent = flat(bank, "opp0__N_g")
    steps = collect(cfg, actor).steps
    bank.create_optimizers(cfg.ppo.lr)
    try:
        metrics = ppo_update(actor, bank, steps, cfg.ppo, 0)
    finally:
        inner.activation_checkpointing_disable()
    assert set(metrics) == set(SLOTS)
    for m in metrics.values():
        assert m["initial_max_abs_log_ratio"] < 1e-4 and m["initial_clip_fraction"] == 0.0
        assert m["optimizer_steps"] >= 1 and m["grad_norm"] > 0
    assert all(torch.equal(base[k], p) and p.grad is None for k, p in bank.base_params.items())
    assert torch.equal(opponent, flat(bank, "opp0__N_g"))
    assert actor.policy_version == 1


def test_update_touches_only_its_own_adapter(cfg, tiny):
    actor, bank = tiny
    steps = collect(cfg, actor).steps
    bank.create_optimizers(1e-2, weight_decay=0.1)  # decay would expose stray steps
    rows = group_by_adapter(steps, 0)
    # Build momentum in another optimizer first.
    update_adapter(actor, bank, "P_a", [(a, 1.0) for a, _ in rows["P_a"]], cfg.ppo, derive_rng(0))
    before = {s: flat(bank, s) for s in SLOTS}
    update_adapter(actor, bank, "N_g", [(a, 1.0) for a, _ in rows["N_g"]], cfg.ppo, derive_rng(0))
    changed = [s for s in SLOTS if not torch.equal(before[s], flat(bank, s))]
    assert changed == ["N_g"]
    assert bank.optimizers["P_b"].state_dict()["state"] == {}


def test_requires_grad_isolation(tiny):
    _, bank = tiny
    bank.activate("B_c", training=True)
    owned = {id(p) for p in bank.parameters("B_c")}
    trainable = {id(p) for p in bank.model.parameters() if p.requires_grad}
    assert trainable == owned
    bank.activate("B_c")
    assert not any(p.requires_grad for p in bank.model.parameters())
    with pytest.raises(ValueError):
        bank.activate("opp0__B_c", training=True)


@pytest.mark.parametrize("mode", ["joint", "phasewise"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_advantage_sign_moves_probability(cfg, tiny, sign, mode):
    actor, bank = tiny
    step = collect(cfg, actor).steps[0].decision.agent_steps[0]
    cfg.ppo.epochs, cfg.ppo.ratio_mode = 1, mode
    bank.create_optimizers(1e-3)

    def logp():
        bank.activate(step.adapter_id)
        with torch.no_grad():
            return float(actor.recompute_logp(step.samples, adapter_id=step.adapter_id).sum())

    before = logp()
    update_adapter(actor, bank, step.adapter_id, [(step, sign)], cfg.ppo, derive_rng(0))
    assert (logp() - before) * sign > 0


def test_stale_or_mismatched_data_is_refused(cfg, tiny):
    actor, bank = tiny
    steps = collect(cfg, actor).steps
    bank.create_optimizers(1e-3)
    actor.policy_version = 1
    with pytest.raises(PPOError, match="stale"):
        ppo_update(actor, bank, steps, cfg.ppo, 0)
    actor.policy_version = 0
    a = steps[0].decision.agent_steps[0]
    bad = replace(a, vote_sample=replace(a.vote_sample, old_logp=a.vote_sample.old_logp - 0.5))
    before = flat(bank, a.adapter_id)
    with pytest.raises(PPOError, match="mismatch"):
        update_adapter(actor, bank, a.adapter_id, [(bad, 1.0)], cfg.ppo, derive_rng(0))
    assert torch.equal(before, flat(bank, a.adapter_id))


def test_kl_guard_stops_early(cfg, tiny):
    actor, bank = tiny
    rows = group_by_adapter(collect(cfg, actor).steps, 0)["P_a"]
    cfg.ppo.epochs, cfg.ppo.target_kl = 10, 1e-6
    bank.create_optimizers(1e-2)
    m = update_adapter(actor, bank, "P_a", [(a, 1.0) for a, _ in rows], cfg.ppo, derive_rng(0))
    assert m["stopped_early"] and m["optimizer_steps"] == 1


def test_adapters_without_samples_never_step(cfg, tiny):
    actor, bank = tiny
    steps = collect(cfg, actor).steps
    steps = [
        replace(
            s,
            decision=replace(
                s.decision,
                agent_steps=tuple(a for a in s.decision.agent_steps if a.agent_id != "Q_d"),
            ),
        )
        for s in steps
    ]
    bank.create_optimizers(1e-2, weight_decay=0.5)
    before = flat(bank, "Q_d")
    assert "Q_d" not in ppo_update(actor, bank, steps, cfg.ppo, 0)
    assert torch.equal(before, flat(bank, "Q_d"))
