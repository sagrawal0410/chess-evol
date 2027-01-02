import numpy as np
import pytest
import torch

from chess_consciousness.agents.base import DISCUSS, EVALUATE, VOTE
from chess_consciousness.bench import score
from chess_consciousness.bench.cases import make_turn, replay_run
from chess_consciousness.env.consensus import Candidate, resolve_ranked
from chess_consciousness.marl.collector import Collector
from chess_consciousness.marl.opponents import OpponentPool
from chess_consciousness.marl.records import decision_to_dict, step_to_dict
from chess_consciousness.marl.team import Protocol, decide
from chess_consciousness.critic.stockfish import MaterialCritic
from chess_consciousness.seeding import derive_rng


def collect(cfg, actor):
    pool = OpponentPool(cfg.rollout.opponent, cfg.critic.path, cfg.self_play)
    return Collector(cfg, actor, MaterialCritic(), pool).collect().steps


def test_replay_restores_the_memories_agents_had(cfg, tiny):
    cfg.rollout.learner_decisions_per_update = 6
    actor, _ = tiny
    prompts, build = {}, actor.prompts.build

    def spy(q):
        if q.phase == VOTE:
            prompts[(q.view.slot, q.view.turn_index, q.view.board_text())] = build(q).text
        return build(q)

    actor.prompts.build = spy
    try:
        rows = [{"iteration": 1, **step_to_dict(s)} for s in collect(cfg, actor)]
    finally:
        del actor.prompts.build
    cases = replay_run(rows, cfg.environment)
    checked = 0
    for c in cases:
        turn = make_turn({**c, "id": c["game"]}, Protocol())
        for slot, view in turn.views.items():
            text = prompts.get((slot, view.turn_index, view.board_text()))
            if text is None:
                continue
            for e in turn.team.memories[slot].entries:
                assert e.render(True) in text
                checked += 1
    assert len(cases) == 6 and checked > 20


@pytest.fixture
def deliberating(tiny):
    actor, bank = tiny
    old = dict(actor.phase_tokens), actor.prompts.style, dict(actor.prompts.budget)
    actor.phase_tokens = {DISCUSS: 5, EVALUATE: 6}
    actor.prompts.style = "grounded"
    actor.prompts.budget |= actor.phase_tokens
    old_max, actor.prompts.max_tokens = actor.prompts.max_tokens, 8000
    yield actor, bank
    actor.phase_tokens, actor.prompts.style, actor.prompts.budget = old
    actor.prompts.max_tokens = old_max


def one_turn(protocol):
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    case = {"id": "x", "history": [], "fen": start, "white": True, "turn": 1, "memory": {}}
    t = make_turn(case, protocol)
    t.team.turn_index = 0
    return t.env, t.team


def test_full_protocol_orders_phases_and_recomputes_exactly(deliberating):
    actor, bank = deliberating
    seen, build = [], actor.prompts.build
    actor.prompts.build = lambda q: (seen.append(q), build(q))[1]
    try:
        d = decide(actor, [one_turn(Protocol(True, True, 3, True))])[0]
    finally:
        del actor.prompts.build
    order = [q.phase for q in seen]
    assert order == sorted(order, key=["communication", "proposal", DISCUSS, EVALUATE, VOTE].index)
    for q in seen:
        if q.phase == DISCUSS:  # nobody hears an assessment before all are written
            assert q.discussion == () and q.notes is None and len(q.table) == len(d.candidates)
        if q.phase == EVALUATE:
            assert len(q.discussion) == 16
        if q.phase == VOTE:
            own = next(a for a in d.agent_steps if a.agent_id == q.view.slot)
            assert q.notes == own.evaluate_sample.text and len(q.discussion) == 16
            assert all(" " not in o for o in q.options)  # anonymous: no proposer shown
    assert len(d.rankings) == 16 and all(len(set(r)) == 3 for _, r in d.rankings)
    for a in d.agent_steps:
        assert len([s for s in a.samples if not s.forced]) >= 4
        bank.activate(a.adapter_id)
        new = actor.recompute_logp(a.samples, adapter_id=a.adapter_id)
        old = torch.tensor([s.old_logp for s in a.samples])
        assert torch.allclose(new, old, atol=1e-3), (new, old)
    row = decision_to_dict(d)
    assert len(row["discussion"]) == 16 and row["agents"][0]["vote"]["ranking"]


def test_default_protocol_has_no_extra_phases(tiny):
    d = decide(tiny[0], [one_turn(Protocol())])[0]
    assert d.discussion == () and d.rankings == ()
    assert all(a.discuss_sample is None and a.evaluate_sample is None for a in d.agent_steps)


def test_ranking_probabilities_sum_to_one(tiny):
    logp = torch.log_softmax(torch.tensor([0.3, -1.0, 2.0, 0.1]), -1)
    total = sum(
        tiny[0]._ranking_logp(logp, (a, b, c)).exp()
        for a in range(4) for b in range(4) for c in range(4) if len({a, b, c}) == 3
    )  # fmt: skip
    assert float(total) == pytest.approx(1, abs=1e-5)


def test_borda_counts_and_rejects_malformed_ballots():
    cands = [Candidate(s, None, u) for s, u in (("P_a", "a2a3"), ("P_b", "b2b3"), ("P_c", "c2c3"))]
    r = resolve_ranked(cands, {"P_a": (0, 1, 2), "P_b": (1, 0, 2), "P_c": (1, 2, 0)}, 3, derive_rng(0))
    assert r.counts == (6, 8, 4) and r.winner.proposer == "P_b"
    for bad in ((0, 0, 1), (0, 1), (0, 1, 5)):
        with pytest.raises(ValueError):
            resolve_ranked(cands, {"P_a": bad}, 3, derive_rng(0))


def test_scoring_matches_hand_counts():
    values = {u: {"v": v, "w": v, "m": None} for u, v in (("a", 1.0), ("b", 0.0), ("c", -1.0))}
    sure = lambda k: [0.0 if j == k else -50.0 for j in range(3)]  # noqa: E731
    row = {"candidates": [["P_a", "a"], ["P_b", "b"], ["P_c", "c"]],
           "voters": {"P_a": sure(0), "P_b": sure(1), "P_c": sure(1)}}  # fmt: skip
    s = score.score_case(row, values, "plurality", 1.0, derive_rng(0))
    assert s["regret"] == 1.0 and s["p_best"] == 0 and s["tie"] == 0
    assert s["self_vote"] == pytest.approx(2 / 3) and s["chance_regret"] == pytest.approx(1.0)
    flat = {**row, "voters": {k: [np.log(1 / 3)] * 3 for k in row["voters"]}}
    for rule in ("plurality", "borda", "pairwise"):
        r = score.sampled_rankings(np.full((3, 3), np.log(1 / 3)), derive_rng(1), 6000)
        pick, _ = score.winners(score.tally(r, rule), derive_rng(2))
        assert np.allclose(np.bincount(pick) / 6000, 1 / 3, atol=0.03), rule
    assert score.score_case(flat, values, "plurality", 4.0, derive_rng(0))["self_vote"] == pytest.approx(1 / 3)


def test_tallies_agree_with_the_live_rule():
    rng = derive_rng(5)
    logp = np.log(rng.dirichlet(np.ones(5), size=7))
    ranks = score.sampled_rankings(logp, rng, 20)
    cands = [Candidate("P_a", None, str(i)) for i in range(5)]
    for r in ranks:
        live = resolve_ranked(cands, {str(v): tuple(r[v][:3]) for v in range(7)}, 3, derive_rng(0))
        assert tuple(score.tally(r[None], "borda")[0]) == live.counts


def test_follow_up_ballots_build_on_the_first_one(tiny):
    from scripts import run_bench as rb

    actor, _ = tiny
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    case = {"id": "x", "history": [], "fen": start, "white": True, "turn": 1, "memory": {},
            "messages": {"P_a": "hi"}, "proposals": {"P_a": "a2a3", "N_g": "g1f3", "P_e": "e2e4", "P_h": "h2h3"}}  # fmt: skip
    c = {**rb.DEFAULTS, "runoff": True, "elicit_ranking": True, "confidence": True}
    row = rb.run_condition(actor, [case], c)[0][0]
    assert len(row["voters"]) == 16 and len(row["candidates"]) == 4
    counts = np.bincount(list(row["first_votes"].values()), minlength=4)
    assert min(counts[k] for k in row["finalists"][0:1]) >= 0 and len(row["finalists"]) == 2
    out = set(range(4)) - set(row["finalists"])
    assert min(counts[k] for k in row["finalists"]) >= max(counts[k] for k in out)
    for s, r in row["elicited"].items():
        assert r[0] == row["first_votes"][s] and len(set(r)) == 3
    assert all(len(v) == 2 for v in row["runoff"].values())
    assert all(len(v) == 5 for v in row["confidence"].values())


def follow_up_row():
    # a is best, b close behind it on votes, c is bad.
    values = {u: {"v": v, "w": v, "m": None} for u, v in (("a", 0.9), ("b", 0.0), ("c", -0.9))}
    row = {
        "candidates": [["P1", "a"], ["P2", "b"], ["P3", "c"]],
        "voters": {s: list(np.log([0.6, 0.3, 0.1])) for s in ("P1", "P2", "P3")},
        "first_votes": {"P1": 0, "P2": 1, "P3": 1},
        "finalists": [0, 1],
        "runoff": {s: [0.0, -50.0] for s in ("P1", "P2", "P3")},
        "elicited": {"P1": [0, 1, 2], "P2": [1, 0, 2], "P3": [1, 0, 2]},
        "confidence": {"P1": [-50.0] * 4 + [0.0], "P2": [0.0] + [-50.0] * 4, "P3": [0.0] + [-50.0] * 4},
    }
    return row, values


def test_follow_up_rules_score_recorded_ballots():
    row, values = follow_up_row()
    run = lambda rule: score.score_case(row, values, rule, 1.0, derive_rng(0, rule))  # noqa: E731
    assert run("first_ballot")["regret"] == pytest.approx(0.9)  # b wins two votes to one
    assert run("runoff")["regret"] == pytest.approx(0.0)  # everyone moves to a
    assert run("runoff")["best_eliminated"] == 0
    assert run("elicited_borda")["regret"] == pytest.approx(0.9)  # b 8 points, a 7
    row["finalists"], row["runoff"] = [1, 2], {s: [0.0, -50.0] for s in row["voters"]}
    lost = run("runoff")
    assert lost["best_eliminated"] == 1 and lost["regret"] == pytest.approx(0.9)


def test_confidence_report_rewards_honest_voters():
    row, values = follow_up_row()
    r = score.confidence_report([{**row, "id": "x"}], {"x": {"values": values}})
    assert r["votes"] == 3 and r["right"] == pytest.approx(1 / 3)
    assert r["auc"]["stated"] == 1.0 and r["brier"] == pytest.approx(0.01)
    assert score.auc(np.array([1.0, 1.0]), np.array([True, False])) == 0.5


def test_adaptive_discussion_only_on_close_votes():
    row, values = follow_up_row()
    sure = {**row, "voters": {s: [0.0, -50.0, -50.0] for s in row["voters"]}}
    wrong = {**row, "voters": {s: [-50.0, -50.0, 0.0] for s in row["voters"]}}
    out = score.adaptive_case(sure, wrong, values, 1.0, derive_rng(0))
    assert out["discussed"] == 0 and out["regret"] == 0
    split = {**row, "voters": {f"P{k + 1}": [0.0 if j == k else -50.0 for j in range(3)] for k in range(3)}}
    out = score.adaptive_case(split, sure, values, 1.0, derive_rng(0))
    assert out["discussed"] == 1 and out["regret"] == 0
