"""Same-team transitions, truncation, segments and fixed opponents."""
from dataclasses import replace

import chess

from chess_consciousness.agents.base import RandomPolicy
from chess_consciousness.critic.stockfish import MaterialCritic
from chess_consciousness.env.chess_env import ChessEnv
from chess_consciousness.env.observations import Observer
from chess_consciousness.marl.collector import Collector
from chess_consciousness.marl.opponents import (
    GreedyMaterial, OpponentPool, RandomLegal, WeakStockfish,
)  # fmt: skip
from chess_consciousness.marl.team import TeamRuntime, decide
from chess_consciousness.seeding import derive_rng


def collector(cfg, spec="random_legal"):
    return Collector(cfg, RandomPolicy(), MaterialCritic(), OpponentPool(spec))


def test_complete_games_have_consistent_transitions(cfg):
    cfg.environment.max_game_plies = 300
    cfg.rollout.segment_mode, cfg.rollout.parallel_games = "complete", 8
    r = collector(cfg).collect()
    games = {}
    for s in r.steps:
        games.setdefault(s.game_id, []).append(s)
    assert {s.side for s in r.steps} == {"white", "black"}
    summaries = {g["game_id"]: g for g in r.finished_games}
    for gid, steps in games.items():
        assert [s.decision_index for s in steps] == list(range(len(steps)))
        for a, b in zip(steps, steps[1:]):
            assert a.fen_after == b.fen_before and a.value_next == b.value_before
            assert a.terminal_reward == 0 and not a.segment_end
            assert a.opponent_move is not None
        last = steps[-1]
        assert last.segment_end and last.terminated != last.truncated
        if last.terminated:
            assert last.value_next == 0.0 and last.terminal_reward == summaries[gid]["result"]
        for s in steps:  # the learner is always to move, from its own perspective
            assert (s.fen_before.split()[1] == "w") == (s.side == "white")


def test_captured_agents_stop_acting(cfg):
    cfg.environment.max_game_plies = 200
    cfg.rollout.segment_mode = "complete"
    for s in collector(cfg).collect().steps:
        board = chess.Board(s.fen_before)
        assert len(s.decision.agent_steps) == board.occupied_co[board.turn].bit_count()


def test_ply_cap_is_truncation_with_bootstrap(cfg):
    cfg.rollout.segment_mode = "complete"
    r = collector(cfg).collect()
    last = [s for s in r.steps if s.segment_end]
    assert last and all(s.truncated and not s.terminated and s.terminal_reward == 0 for s in last)
    assert all(g["result"] is None and g["termination"] == "ply_cap" for g in r.finished_games)


def test_resume_mode_hits_budget_exactly_and_continues_games(cfg):
    cfg.environment.max_game_plies = 100
    cfg.rollout.learner_decisions_per_update = 5
    c = collector(cfg)
    first, second = c.collect(), c.collect()
    assert len(first.steps) == len(second.steps) == 5
    ends = {s.game_id: s for s in first.steps if s.segment_end}
    starts = {}
    for s in second.steps:
        starts.setdefault(s.game_id, s)
    for gid, s in ends.items():
        assert not s.terminated and starts[gid].decision_index == s.decision_index + 1
        assert starts[gid].fen_before == s.fen_after


def test_opponents_are_legal_seeded_and_sensible():
    board = chess.Board("6k1/5ppp/8/8/7n/6P1/5P1P/R5K1 w - - 0 1")
    assert GreedyMaterial().move(board, derive_rng(0)).uci() == "a1a8"  # mate over a knight
    board = chess.Board("6k1/5pp1/8/8/7n/6P1/5P1P/R5K1 w - - 0 1")
    assert GreedyMaterial().move(board, derive_rng(0)).uci() == "g3h4"
    weak = WeakStockfish(nodes=20, epsilon=0.5)
    try:
        for opp in (RandomLegal(), weak):
            moves = [opp.move(board, derive_rng(1, i)) for i in range(6)]
            assert moves == [opp.move(board, derive_rng(1, i)) for i in range(6)]
            assert all(m in board.legal_moves for m in moves)
    finally:
        weak.close()


class PickFirst(RandomPolicy):
    """Always takes the first displayed option, like the untrained model tends to."""

    def sample(self, requests):
        return super().sample([replace(q, greedy=True) for q in requests])


def _decisions(shuffled, games=30, mode="global"):
    pairs = [
        (
            ChessEnv(f"g{i}"),
            TeamRuntime(Observer(mode), chess.WHITE, f"g{i}", 3, "x", shuffle_options=shuffled),
        )
        for i in range(games)
    ]
    return decide(PickFirst(), pairs)


def test_option_order_is_shuffled_per_agent_and_maps_back():
    decisions = _decisions(True)
    seen = set()
    for d in decisions:
        table = [f"{p} {u}" for p, u in d.candidates]
        ballots, orders = dict(d.votes), set()
        for a in d.agent_steps:
            v = a.vote_sample
            assert sorted(v.choice_table) == sorted(table)
            assert table[ballots[a.agent_id]] == v.text == v.choice_table[v.choice_index]
            orders.add(v.choice_table)
            if a.proposal_sample:
                assert (a.agent_id, a.proposal_sample.text) in d.candidates
        assert len(orders) > 1  # voters do not share one order
        seen |= {a.proposal_sample.text for a in d.agent_steps if a.agent_id == "N_g"}
    assert len(seen) == 2  # both opening moves (f3, h3) reach the first place
    # Seeded, and shared by the two matched conditions.
    for other in (_decisions(True), _decisions(True, mode="heterogeneous")):
        assert [d.votes for d in other] == [d.votes for d in decisions]


def test_option_order_can_be_fixed():
    for d in _decisions(False, games=3):
        for a in d.agent_steps:
            assert a.vote_sample.choice_table == tuple(f"{p} {u}" for p, u in d.candidates)
            if a.proposal_sample:
                assert list(a.proposal_sample.choice_table) == sorted(a.proposal_sample.choice_table)


def test_ply_cap_can_count_as_a_draw(cfg):
    """Same games and moves; only the value after the capped move changes, to 0."""
    def collect(as_draw):
        cfg.ppo.cap_as_draw = as_draw
        return collector(cfg).collect().steps

    cfg.rollout.learner_decisions_per_update = 24
    plain, drawn = collect(False), collect(True)
    assert [s.fen_after for s in plain] == [s.fen_after for s in drawn]
    capped = [s for s in drawn if s.truncated]
    assert capped and all(s.value_next == 0.0 and s.terminal_reward == 0 for s in capped)
    for a, b in zip(plain, drawn):
        assert a.truncated or a.value_next == b.value_next


def test_weak_greedy_mixes_greedy_and_random_moves():
    from chess_consciousness.marl.opponents import make_opponent

    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")  # a1a8 is mate
    weak = make_opponent("weak_greedy")
    picks = [weak.move(board, derive_rng(k)).uci() for k in range(600)]
    n = board.legal_moves.count()
    expected = 0.7 + 0.3 / n
    assert abs(picks.count("a1a8") / 600 - expected) < 0.06
    assert picks == [weak.move(board, derive_rng(k)).uci() for k in range(600)]
    assert weak.version == "weak_greedy(eps=0.3)"


def test_opponent_curriculum_changes_only_the_opponent():
    from chess_consciousness.config import load_config

    seen = []
    runs = [load_config(f"configs/{n}.yaml").to_dict() for n in ("v4", "v5_greedy", "v6_stockfish")]
    for c in runs:
        seen.append(c["rollout"].pop("opponent"))
        c.pop("name")
    assert seen == ["random_legal", "weak_greedy", "weak_stockfish"]
    assert runs[0] == runs[1] == runs[2]
