"""Add set M to the benchmark: every turn of a finished evaluation with a mate in one.

python -m scripts.add_mate_cases --run runs/eval_v3_untrained
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import chess

from chess_consciousness.bench import positions as P
from chess_consciousness.bench.cases import load_cases, replay_run, write_cases
from chess_consciousness.config import EnvironmentConfig


def has_mate(fen: str) -> bool:
    board = chess.Board(fen)
    for move in list(board.legal_moves):
        board.push(move)
        mate = board.is_checkmate()
        board.pop()
        if mate:
            return True
    return False


def values(job):
    history, nodes = job
    board = chess.Board()
    for u in history:
        board.push_uci(u)
    engine = P.engine_for()
    try:
        return P.move_values(engine, board, nodes)
    finally:
        engine.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--bench", default="runs/benchmark")
    ap.add_argument("--nodes", type=int, default=50_000)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    run, path = Path(args.run), Path(args.bench) / "cases_frozen.jsonl"
    log = [json.loads(x) for x in (run / "decisions.jsonl").open()]
    games = [g for g in map(json.loads, (run / "games.jsonl").open()) if g["type"] == "game"]
    replayed = replay_run(log, EnvironmentConfig(max_game_plies=1024), {g["game_id"]: g["opening"] for g in games})
    new = [
        {**c, "id": f"M-{run.name}-{c['i']}", "game": f"{run.name}/{c['game']}", "sets": ["M"],
         "category": "missed_mate", "split": "held_out"}
        for c in replayed if has_mate(c["fen"])
    ]  # fmt: skip
    with P.engine_pool(args.workers) as pool:
        for c, v in zip(new, pool.map(values, [(c["history"], args.nodes) for c in new])):
            c["values"] = v
            assert any(x["m"] == 0 for x in v.values()), c["id"]
    old = [c for c in load_cases(path) if "M" not in c["sets"]]
    write_cases(path.with_suffix(".tmp"), old + new)
    os.replace(path.with_suffix(".tmp"), path)
    proposed = sum(any(c["values"][u]["m"] == 0 for u in c["proposals"].values()) for c in new)
    print(f"{len(new)} turns with a mate in one from {len({c['game'] for c in new})} games; "
          f"proposed on {proposed}; {len(old)} other positions kept")


if __name__ == "__main__":
    main()
