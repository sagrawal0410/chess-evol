"""Phase-wise objective, partial training and curriculum starts."""
import json
from collections import Counter
from dataclasses import replace

import chess
import pytest
import torch

from chess_consciousness.agents.base import DISCUSS, EVALUATE, RandomPolicy
from chess_consciousness.config import CurriculumConfig, config_from_dict
from chess_consciousness.critic.stockfish import MaterialCritic, white_expectancy_from_info
from chess_consciousness.marl.collector import Collector, terminal_weight
from chess_consciousness.marl.curriculum import Curriculum
from chess_consciousness.marl.opponents import OpponentPool
from chess_consciousness.marl.ppo import PPOError, clipped_objective, group_by_adapter, update_adapter
from chess_consciousness.seeding import derive_rng


def collect(cfg, actor):
    return Collector(cfg, actor, MaterialCritic(), OpponentPool("random_legal")).collect()


@pytest.fixture
def full(cfg, tiny):
    """Every phase switched on, ranked ballots included."""
    actor, bank = tiny
    cfg.deliberation.public_tokens = cfg.deliberation.private_tokens = 4
    cfg.consensus.rule = "ranked_borda"
    cfg.ppo.ratio_mode, cfg.ppo.language_objective = "phasewise", "token"
    cfg.validate()
    old = dict(actor.phase_tokens), actor.prompts.max_tokens
    actor.phase_tokens, actor.prompts.max_tokens = {DISCUSS: 4, EVALUATE: 4}, 8000
    yield cfg, actor, bank
    actor.phase_tokens, actor.prompts.max_tokens = old


def test_every_phase_is_trained_and_reported(full):
    cfg, actor, bank = full
    rows = group_by_adapter(collect(cfg, actor).steps, 0)["P_a"]
    bank.create_optimizers(1e-3)
    m = update_adapter(actor, bank, "P_a", rows, cfg.ppo, derive_rng(0))
    assert m["initial_max_abs_log_ratio"] < 1e-3 and m["optimizer_steps"] == 2
    for p in ("communication", "proposal", "deliberation", "evaluation", "vote"):
        for k in ("kl", "clip", "grad_norm", "samples", "tokens"):
            assert m[f"{k}_{p}"] >= 0
        assert m[f"grad_norm_{p}"] > 0


def test_sequence_phasewise_gradient_matches_direct_autograd(full):
    cfg, actor, bank = full
    cfg.ppo.language_objective, cfg.ppo.epochs, cfg.ppo.max_grad_norm = "sequence", 1, 1e9
    step = collect(cfg, actor).steps[0].decision.agent_steps[0]
    bank.create_optimizers(0.0)
    captured = {}
    clip = torch.nn.utils.clip_grad_norm_

    def spy(params, limit):
        captured["got"] = torch.cat([p.grad.flatten().clone() for p in params])
        return clip(params, limit)

    torch.nn.utils.clip_grad_norm_ = spy
    try:
        update_adapter(actor, bank, step.adapter_id, [(step, 0.7)], cfg.ppo, derive_rng(0))
    finally:
        torch.nn.utils.clip_grad_norm_ = clip
    with bank.training(step.adapter_id):
        live = [s for s in step.samples if not s.forced]
        new = actor.recompute_logp(live, adapter_id=step.adapter_id)
        old = torch.tensor([s.old_logp for s in live])
        loss = -clipped_objective(new - old, 0.7, cfg.ppo.clip_eps).sum()
        grads = torch.autograd.grad(loss, bank.parameters(step.adapter_id))
    want = torch.cat([g.flatten() for g in grads])
    assert torch.allclose(captured["got"], want, atol=1e-4 * float(want.abs().max()) + 1e-7)


def test_strategic_only_training_ignores_language(full):
    cfg, actor, bank = full
    cfg.ppo.train_phases = ["proposal", "vote"]
    cfg.validate()
    rows = group_by_adapter(collect(cfg, actor).steps, 0, cfg.ppo.train_phases)["P_a"]
    bank.create_optimizers(1e-3)
    m = update_adapter(actor, bank, "P_a", rows, cfg.ppo, derive_rng(0))
    assert "kl_vote" in m and "kl_communication" not in m and "kl_evaluation" not in m


def test_one_phase_over_its_limit_does_not_stop_the_others(full):
    cfg, actor, bank = full
    cfg.ppo.epochs, cfg.ppo.target_kl = 4, 2e-4
    rows = group_by_adapter(collect(cfg, actor).steps, 0)["P_a"]
    bank.create_optimizers(3e-3)
    m = update_adapter(actor, bank, "P_a", [(a, 1.0) for a, _ in rows], cfg.ppo, derive_rng(0))
    assert m["stopped_phases"]


def test_token_mismatch_is_refused(full):
    cfg, actor, bank = full
    a = collect(cfg, actor).steps[0].decision.agent_steps[0]
    c = a.comm_sample
    bad = replace(a, comm_sample=replace(c, token_logps=tuple(x - 0.5 for x in c.token_logps)))
    bank.create_optimizers(1e-3)
    with pytest.raises(PPOError, match="mismatch"):
        update_adapter(actor, bank, a.adapter_id, [(bad, 1.0)], cfg.ppo, derive_rng(0))


def test_joint_mode_rejects_partial_training(cfg):
    data = cfg.to_dict()
    data["ppo"]["train_phases"] = ["vote"]
    with pytest.raises(ValueError, match="phasewise"):
        config_from_dict(data)


def test_curriculum_starts_are_replayed_and_labelled(cfg, tmp_path):
    line = ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6"]  # White mates on f7
    rows = [{"kind": k, "learner_white": True, "history": line, "fen": ""}
            for k in ("middlegame", "winning_endgame", "defensive_endgame", "near_checkmate")]  # fmt: skip
    path = tmp_path / "c.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    cfg.curriculum = CurriculumConfig(enabled=True, path=str(path))
    cfg.environment.max_game_plies, cfg.rollout.learner_decisions_per_update = 4, 40
    r = collect(cfg, RandomPolicy())
    kinds = Counter(s.start_kind for s in r.steps)
    assert len(kinds) >= 3
    first = [s for s in r.steps if s.decision_index == 0 and s.start_kind != "standard"]
    assert first and all(chess.Board(s.fen_before).fullmove_number == 4 for s in first)
    for g in r.finished_games:
        started = 6 if g["start_kind"] != "standard" else 0
        assert g["plies"] - started <= 5  # a Black learner may overshoot by one ply
    assert 0 <= r.stats["terminal_reach"] <= 1


def test_curriculum_shares_follow_the_schedule():
    cfg = CurriculumConfig(enabled=False, path="x", final_standard=0.6)
    assert cfg.weights(0)["standard"] == pytest.approx(0.2)
    assert cfg.weights(1)["standard"] == pytest.approx(0.6)
    for p in (0, 0.5, 1):
        assert sum(cfg.weights(p).values()) == pytest.approx(1)
    assert Curriculum(cfg, 10).pick(0, "g1", 0) is None


def test_terminal_weight_counts_only_true_endings():
    from types import SimpleNamespace as N

    done, cut = N(terminated=True), N(terminated=False)
    assert terminal_weight({"a": [cut, done]}, 0.5) == pytest.approx(0.75)
    assert terminal_weight({"a": [cut, cut], "b": [cut, done]}, 0.5) == pytest.approx(0.375)


def test_gentler_value_orders_winning_positions():
    E = chess.engine
    info = lambda s: {"score": E.PovScore(s, chess.WHITE)}  # noqa: E731
    v = [white_expectancy_from_info(info(s)) for s in
         (E.Mate(-1), E.Cp(-300), E.Cp(0), E.Cp(300), E.Cp(900), E.Mate(9), E.Mate(1))]  # fmt: skip
    assert v == sorted(v) and v[2] == 0 and v[3] < 0.6 and abs(v[0]) == v[-1] < 1
