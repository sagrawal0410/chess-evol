"""Benchmark cases: a recorded decision point, rebuilt exactly as the agents met it."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import chess

from ..agents.memory import AgentMemory, MemoryEntry
from ..env.chess_env import ChessEnv
from ..env.communication import deliver
from ..env.observations import Observer
from ..marl.opponents import Opponent
from ..marl.session import GameSession
from ..marl.team import Protocol, TeamRuntime, begin_turn

NEAR = 0.05  # a proposal this close to the best one counts as near-optimal


class Recorded(Opponent):
    version = "recorded"
    is_team = False

    def choose(self, sessions):
        raise RuntimeError("a recorded opponent's moves come from the log")


def _reach(board: chess.Board, fen: str) -> chess.Move:
    for move in board.legal_moves:
        board.push(move)
        same = board.fen() == fen
        board.pop()
        if same:
            return move
    raise ValueError(f"no single move reaches {fen}")


def replay_run(rows: list[dict], env_cfg, openings: dict | None = None) -> list[dict]:
    """Walk each game of a decisions.jsonl again and capture every decision point with the
    private memories the agents had. Raises if the log and the rebuilt game disagree.
    `openings`: game_id -> moves played before the agents took over."""
    games: dict[str, list[dict]] = {}
    for i, row in enumerate(rows):
        games.setdefault(row["game_id"], []).append({**row, "i": i})
    out = []
    for game_id, steps in games.items():
        color = steps[0]["side"] == "white"
        s = GameSession(
            env_cfg, True, game_id, 0, color, Recorded(), (openings or {}).get(game_id, ())
        )
        if s.opponent_to_move:
            s.push(_reach(s.env.board, steps[0]["trainer_only"]["fen_before"]))
        for n, row in enumerate(steps):
            fen = row["trainer_only"]["fen_before"]
            if s.env.board.fen() != fen:
                raise ValueError(f"{game_id} turn {row['turn_index']}: replay diverged from log")
            team = s.learner_team
            living = [p.id.slot for p in s.env.registry.living(color)]
            out.append(
                {
                    "i": row["i"],
                    "game": game_id,
                    "iteration": row.get("iteration"),
                    "turn": row["turn_index"],
                    "white": color,
                    "history": [m.uci() for m in s.env.board.move_stack],
                    "fen": fen,
                    "messages": dict(row["messages"]),
                    "proposals": {p: u for p, u in row["candidates"]},
                    "chosen": row["chosen"]["canonical"],
                    "memory": {
                        k: [asdict(e) for e in team.memories[k].entries] for k in living
                    },
                    "prompt_tokens": {
                        a["agent_id"]: [
                            (a[p] or {}).get("prompt_tokens") for p in ("proposal", "vote")
                        ]
                        for a in row["agents"]
                    },
                }
            )
            team.turn_index += 1
            chosen = row["chosen"]
            for a in row["agents"]:
                team.memories[a["agent_id"]].add(
                    MemoryEntry(
                        turn_index=team.turn_index,
                        square=a["square"],
                        own_message=a["communication"]["text"],
                        inbox=tuple(tuple(m) for m in row["messages"]),
                        own_proposal=a["proposal"]["text"] if a["proposal"] else None,
                        own_vote=a["vote"]["text"],
                        team_move=f"{chosen['proposer']} {chosen['canonical']}",
                    )
                )
            s.push(chess.Move.from_uci(chosen["uci"]))
            if row.get("opponent_move"):
                s.push(chess.Move.from_uci(row["opponent_move"]))
            elif "opponent_move" not in row and n + 1 < len(steps):  # evaluation logs
                s.push(_reach(s.env.board, steps[n + 1]["trainer_only"]["fen_before"]))
    return out


def make_turn(
    case: dict, protocol: Protocol, seed: int = 0, observation: str = "global",
    draw_notes: bool = False, move_notes: str = "none",
):  # fmt: skip
    """A live decision point. Random streams depend on the case only, so conditions share
    option orders and sampling noise."""
    env = ChessEnv(case["id"], 1024, case["history"])
    if env.board.fen() != case["fen"]:
        raise ValueError(f"{case['id']}: history does not lead to the recorded position")
    team = TeamRuntime(
        Observer(observation), case["white"], case["id"], seed, "learner", protocol=protocol,
        draw_notes=draw_notes, move_notes=move_notes,
    )
    team.turn_index = case["turn"] - 1
    for slot, entries in case["memory"].items():
        memory = AgentMemory(2)
        for e in entries:
            memory.add(MemoryEntry(**{**e, "inbox": tuple(tuple(m) for m in e["inbox"])}))
        team.memories[slot] = memory
    return begin_turn(env, team)


def inbox_of(case: dict):
    return deliver(case["messages"])


def load_cases(path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def write_cases(path, cases: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
