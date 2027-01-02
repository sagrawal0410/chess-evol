"""Causal effect of one sender's message on teammates.

Fix a recorded situation, replace one delivered message, and re-run proposals and
votes with common random numbers. An unchanged message therefore has exactly zero
measured effect, and any difference is caused by the replacement.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import chess
import numpy as np

from ..env.chess_env import ChessEnv
from ..env.communication import deliver
from ..marl.opponents import Opponent
from ..marl.session import opponents_reply
from ..marl.team import TeamRuntime, begin_turn, decide, propose_and_vote, sample_messages
from .arena import make_sessions, position_value


def total_variation(p: dict, q: dict) -> float:
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def message_effect(
    actor,
    env: ChessEnv,
    team: TeamRuntime,
    sender: str,
    replacement: str = "",
    repeats: int = 8,
    critic=None,
) -> dict:
    """`env` and `team` are copied, never modified."""
    turn = begin_turn(env.copy(), team.copy())
    if sender not in turn.views:
        raise ValueError(f"{sender} is not alive")
    if not team.comm_enabled:
        raise ValueError("this team has no communication channel")
    texts = {s: x.text for s, x in sample_messages(actor, [turn])[0].items()}
    inboxes = [deliver(texts), deliver({**texts, sender: replacement})]
    ballots = [Counter(), Counter()]
    changed, values = 0, []
    proposal_tv, by_receiver = [], {}
    for r in range(repeats):
        a, b = propose_and_vote(actor, [turn, turn], inboxes, salt=("intervention", r))
        if r == 0:
            # Proposal tables are identical in both arms, so compare exactly.
            for slot, s in a.proposals.items():
                if slot != sender and not s.forced:
                    p, q = np.exp(s.choice_logps), np.exp(b.proposals[slot].choice_logps)
                    by_receiver[slot] = 0.5 * float(np.abs(p - q).sum())
            proposal_tv = list(by_receiver.values())
        for arm, d in enumerate((a, b)):
            ballots[arm].update(s.text for slot, s in d.votes.items() if slot != sender)
        changed += a.result.winner.move != b.result.winner.move
        if critic is not None:
            pair = []
            for d in (a, b):
                board = env.board.copy()
                board.push(d.result.winner.move)
                pair.append(position_value(critic, board, team.color))
            values.append(pair[0] - pair[1])
    freq = [{k: v / max(1, sum(c.values())) for k, v in c.items()} for c in ballots]
    return {
        "game_id": env.game_id,
        "ply": env.ply,
        "sender": sender,
        "original": texts[sender],
        "replacement": replacement,
        "repeats": repeats,
        "proposal_tv_mean": float(np.mean(proposal_tv)) if proposal_tv else 0.0,
        "proposal_tv_by_receiver": by_receiver,
        "vote_tv": total_variation(*freq),  # empirical, over teammates' ballots
        "team_move_changed": changed / repeats,
        "value_effect": float(np.mean(values)) if values else None,  # original - replaced
    }


def collect_situations(
    config, actor, opponent: Opponent, count: int, every: int = 4
) -> list[tuple[ChessEnv, TeamRuntime]]:
    """Snapshots of live learner decisions, one per evaluation game, at varied depths."""
    out: list = []
    for i, s in enumerate(make_sessions(config, opponent, 2 * count)):
        depth = every * (1 + i % 3)
        opponents_reply([s])
        while not (s.env.terminated or s.env.horizon_reached):
            if s.decision_index == depth - 1:
                out.append((s.env.copy(), s.learner_team.copy()))
                if len(out) == count:
                    return out
                break
            d = decide(actor, [(s.env, s.learner_team)])[0]
            s.push(chess.Move.from_uci(d.chosen_move))
            opponents_reply([s])
            s.decision_index += 1
    return out


def influence_by_sender(
    actor, situations, senders: Sequence[str], replacement="", repeats=8, critic=None
) -> dict:
    rows = [
        message_effect(actor, env, team, s, replacement, repeats, critic)
        for env, team in situations
        for s in senders
        if env.registry.get(team.color, s).alive
    ]
    keys = ("proposal_tv_mean", "vote_tv", "team_move_changed", "value_effect")
    summary = {}
    for s in senders:
        mine = [r for r in rows if r["sender"] == s]
        if mine:
            summary[s] = {"situations": len(mine)} | {
                k: float(np.mean([r[k] for r in mine])) for k in keys if mine[0][k] is not None
            }
    pairs: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        for receiver, tv in r["proposal_tv_by_receiver"].items():
            pairs.setdefault((r["sender"], receiver), []).append(tv)
    by_pair = [[a, b, float(np.mean(v)), len(v)] for (a, b), v in pairs.items()]
    return {"by_sender": summary, "by_pair": by_pair, "rows": rows}
