"""Matched evaluation: shared openings, both colours, fixed opponent, frozen policy."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import chess
import numpy as np

from ..env.communication import TRANSFORMS
from ..marl.collector import game_summary
from ..marl.opponents import Opponent, make_opponent
from ..marl.records import TeamDecision
from ..marl.session import GameSession, make_opening, opponents_reply
from ..marl.team import Protocol, decide
from .metrics import capture_metrics, decision_metrics, outcome_metrics


@dataclass
class ArenaResult:
    summary: dict
    games: list[dict]
    decisions: list[tuple[str, TeamDecision]] = field(repr=False, default_factory=list)


def position_value(critic, board: chess.Board, color: chess.Color) -> float:
    """Diagnostic value where a finished game counts as its outcome."""
    out = board.outcome(claim_draw=True)
    if out is not None:
        return 0.0 if out.winner is None else (1.0 if out.winner == color else -1.0)
    return critic.value(board, color)


def candidate_regret(critic, env, decision: TeamDecision, by_uci: dict) -> float:
    """Engine value lost by the vote relative to the best move the team itself proposed."""
    color = env.side_to_move
    values = {}
    for _, uci in decision.candidates:
        env.board.push(by_uci[uci])
        values[uci] = position_value(critic, env.board, color)
        env.board.pop()
    return max(values.values()) - values[decision.chosen_canonical]


def make_sessions(config, opponent: Opponent, games: int, adapter_map=None) -> list[GameSession]:
    """Game 2k is White and 2k+1 Black from the same opening. IDs, openings and RNG
    streams depend only on the evaluation seed, so every condition is matched."""
    ev = config.evaluation
    return [
        GameSession(
            config.environment,
            config.communication.enabled,
            f"eval{i // 2}{'w' if i % 2 == 0 else 'b'}",
            ev.seed,
            i % 2 == 0,
            opponent,
            make_opening(ev.seed, f"pair{i // 2}", ev.opening_plies),
            adapter_map,
            Protocol.from_config(config),
        )
        for i in range(games)
    ]


def run_arena(
    config,
    actor,
    critic=None,
    games: int | None = None,
    opponent: Opponent | None = None,
    messages: str = "normal",
    adapter_map=None,
    regret: bool = False,
    parallel: int | None = None,
    on_decision=None,
) -> ArenaResult:
    from ..env.observations import canonical_uci

    ev = config.evaluation
    own_opponent = opponent is None
    opponent = opponent or make_opponent(ev.opponent, config.critic.path)
    transform = TRANSFORMS[messages]
    waiting = make_sessions(config, opponent, games or ev.games, adapter_map)
    parallel = parallel or config.rollout.parallel_games
    active: list[GameSession] = []
    records, decisions, regrets, utility = [], [], [], []
    start = time.perf_counter()

    def finish(s: GameSession) -> bool:
        capped = s.env.horizon_reached
        if not (capped or s.env.terminated):
            return False
        records.append({**game_summary(s, capped), "pair": s.game_id[:-1]})
        return True

    try:
        while waiting or active:
            while waiting and len(active) < parallel:
                s = waiting.pop(0)
                opponents_reply([s])
                if not finish(s):
                    active.append(s)
            if not active:
                break
            chosen = decide(
                actor,
                [(s.env, s.learner_team) for s in active],
                greedy=ev.sampling == "greedy",
                message_transform=transform,
            )
            for s, d in zip(active, chosen):
                decisions.append((s.game_id, d))
                if on_decision:
                    total = games or ev.games
                    on_decision(
                        s, d, s.env.board.fen(), len(decisions), len(records), total
                    )
                if critic is not None:
                    utility.append(critic.value(s.env.board, s.learner_color))
                    if regret:
                        color = s.learner_color
                        table = {canonical_uci(m, color): m for m in s.env.board.legal_moves}
                        regrets.append(candidate_regret(critic, s.env, d, table))
                s.push(chess.Move.from_uci(d.chosen_move))
            opponents_reply(active)
            active = [s for s in active if not finish(s)]
    finally:
        if own_opponent:
            opponent.close()
    seconds = time.perf_counter() - start
    summary = {
        "condition": {
            "observation": config.environment.observation,
            "communication": config.communication.enabled,
            "messages": messages,
            "adapter_map": dict(adapter_map or {}),
            "policy_version": actor.policy_version,
            "opponent": opponent.version,
            "sampling": ev.sampling,
            "seed": ev.seed,
            "opening_plies": ev.opening_plies,
        },
        "outcomes": outcome_metrics(records, ev.seed),
        "decisions": decision_metrics([d for _, d in decisions]),
        "pieces": capture_metrics(records),
        "engine_value_mean": float(np.mean(utility)) if utility else None,
        "candidate_regret_mean": float(np.mean(regrets)) if regrets else None,
        "seconds": seconds,
        "decisions_per_second": len(decisions) / seconds,
    }
    return ArenaResult(summary, records, decisions)
