"""Positions with full legal histories, and engine values for every legal move."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

import chess
import chess.engine
import numpy as np

from ..critic.stockfish import open_engine, wdl_to_value, white_expectancy_from_info
from ..env.chess_env import ChessEnv
from ..env.observations import canonical_uci
from ..seeding import derive_rng

CATEGORIES = ("opening", "tactical", "defensive", "endgame", "checkmate")


def evaluate(engine, board: chess.Board, color: chess.Color, nodes: int) -> dict:
    """Value of `board` for `color`: v = WDL value, w = win expectancy, m = mate distance."""
    out = board.outcome(claim_draw=True)
    if out is not None:
        v = 0.0 if out.winner is None else (1.0 if out.winner == color else -1.0)
        return {"v": v, "w": v, "m": 0 if v else None}
    info = engine.analyse(board, chess.engine.Limit(nodes=nodes), game=object())
    mate = info["score"].pov(color).mate()
    w = white_expectancy_from_info(info) * (1 if color else -1)
    if mate is not None:
        return {"v": 1.0 if mate > 0 else -1.0, "w": w, "m": mate}
    return {"v": wdl_to_value(info["wdl"].pov(color)), "w": w, "m": None}


def move_values(engine, board: chess.Board, nodes: int) -> dict[str, dict]:
    color, out = board.turn, {}
    for move in list(board.legal_moves):
        board.push(move)
        out[canonical_uci(move, color)] = evaluate(engine, board, color, nodes)
        board.pop()
    return out


def play_game(engine, seed: int, index: int, max_plies: int = 160) -> list[str]:
    """One varied legal game: each side mixes engine and uniformly random moves."""
    rng = derive_rng(seed, "position_game", index)
    skill = {c: float(rng.choice([0.0, 0.3, 0.6, 0.9])) for c in chess.COLORS}
    env = ChessEnv("positions", max_plies)
    while not (env.terminated or env.horizon_reached):
        moves = sorted(env.board.legal_moves, key=lambda m: m.uci())
        if rng.random() < skill[env.side_to_move]:
            move = engine.play(env.board, chess.engine.Limit(nodes=200), game=object()).move
        else:
            move = moves[int(rng.integers(len(moves)))]
        env.step(move)
    return [m.uci() for m in env.board.move_stack]


def categorize(board: chess.Board, values: dict[str, dict]) -> str | None:
    """At most one label, for positions where the choice of move matters."""
    v = sorted((x["v"] for x in values.values()), reverse=True)
    if len(v) < 3 or board.outcome(claim_draw=True) is not None:
        return None
    ply, pieces = len(board.move_stack), chess.popcount(board.occupied)
    if any(x["m"] == 0 for x in values.values()):
        return "checkmate"
    spread = v[0] - float(np.mean(v))
    if 4 <= ply <= 14 and spread >= 0.05:
        return "opening"
    if spread < 0.2:
        return None
    if pieces <= 12:
        return "endgame"
    # The position is held only by few moves: most replies lose ground quickly.
    if v[0] < 0.25 and float(np.mean([x < v[0] - 0.2 for x in v])) >= 0.6:
        return "defensive"
    if sum(x >= v[0] - 0.1 for x in v) <= 3:
        return "tactical"
    return None


def engine_for(path: str = "stockfish"):
    return open_engine(path, threads=1, hash_mb=16, wdl=True)


@contextmanager
def engine_pool(workers: int):
    """Workers hold an engine whose thread would keep them alive forever, so end them
    explicitly once their results are in."""
    pool = ProcessPoolExecutor(workers)
    try:
        yield pool
    finally:
        for p in list((pool._processes or {}).values()):
            p.terminate()
        pool.shutdown(wait=True, cancel_futures=True)
