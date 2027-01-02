"""Matched arena, controls, ablations and causal message interventions."""
from chess_consciousness.agents.base import RandomPolicy
from chess_consciousness.critic.stockfish import MaterialCritic
from chess_consciousness.evaluation.arena import run_arena
from chess_consciousness.evaluation.interventions import collect_situations, influence_by_sender
from chess_consciousness.evaluation.metrics import outcome_metrics
from chess_consciousness.marl.opponents import RandomLegal


def test_arena_is_matched_and_reproducible(cfg):
    cfg.environment.max_game_plies = 60
    a = run_arena(cfg, RandomPolicy(), MaterialCritic(), games=6, regret=True)
    b = run_arena(cfg, RandomPolicy(), MaterialCritic(), games=6, regret=True, parallel=1)
    key = lambda r: sorted((g["game_id"], tuple(g["moves"])) for g in r.games)  # noqa: E731
    assert key(a) == key(b)
    openings = {g["game_id"]: g["opening"] for g in a.games}
    assert openings["eval0w"] == openings["eval0b"] != openings["eval1w"]
    out = a.summary["outcomes"]
    assert out["wins"] + out["draws"] + out["losses"] + out["capped"] == 6
    assert a.summary["candidate_regret_mean"] >= 0
    cfg.environment.observation = "heterogeneous"
    c = run_arena(cfg, RandomPolicy(), games=6)
    assert {g["game_id"]: g["opening"] for g in c.games} == openings


def test_capped_games_are_not_draws():
    games = [
        {"result": 1, "truncated": False, "pair": "0", "plies": 9, "termination": "x", "learner": "white"},
        {"result": None, "truncated": True, "pair": "0", "plies": 9, "termination": "ply_cap", "learner": "black"},
    ]  # fmt: skip
    m = outcome_metrics(games)
    assert (m["finished"], m["draws"], m["capped"], m["score_finished_games"]) == (1, 0, 1, 1.0)


def test_no_communication_control(cfg):
    cfg.communication.enabled = False
    r = run_arena(cfg, RandomPolicy(), games=2)
    assert "communication" not in r.summary["decisions"]
    assert all(a.comm_sample is None for _, d in r.decisions for a in d.agent_steps)
    assert all(d.messages == () for _, d in r.decisions)


def test_message_ablation_and_adapter_swap(cfg, tiny):
    actor, _ = tiny
    r = run_arena(cfg, actor, games=2, messages="erase", adapter_map={"N_b": "N_g", "N_g": "N_b"})
    assert all(t == "" for _, d in r.decisions for _, t in d.messages)
    used = {a.agent_id: a.adapter_id for _, d in r.decisions for a in d.agent_steps}
    assert used["N_b"] == "N_g" and used["N_g"] == "N_b" and used["K_e"] == "K_e"


def test_causal_message_effect(cfg, tiny):
    actor, _ = tiny
    opp = RandomLegal()
    situations = collect_situations(cfg, actor, opp, 1, every=2)
    env, team = situations[0]
    fen, turn = env.board.fen(), team.turn_index
    out = influence_by_sender(actor, situations, ["K_e"], "attack f7 now", 2, MaterialCritic())
    row = out["rows"][0]
    assert row["proposal_tv_mean"] > 0 and 0 <= row["vote_tv"] <= 1
    assert (env.board.fen(), team.turn_index) == (fen, turn)
    # Replacing a message by itself must have exactly no effect.
    same = influence_by_sender(actor, situations, ["K_e"], row["original"], 2)["rows"][0]
    assert same["proposal_tv_mean"] == same["vote_tv"] == same["team_move_changed"] == 0
