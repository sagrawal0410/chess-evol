"""Starting positions for curriculum training (CPU only), disjoint from the benchmark.

python -m scripts.build_curriculum --benchmark runs/benchmark/cases.jsonl --out runs/curriculum.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import chess

from chess_consciousness.bench import positions as P
from chess_consciousness.bench.cases import load_cases
from chess_consciousness.seeding import derive_rng

_engine = None


def _find(job):
    global _engine
    _engine = _engine or P.engine_for()
    seed, index = job
    moves = P.play_game(_engine, seed, index)
    rng = derive_rng(seed, "curriculum_pick", index)
    board, out, used = chess.Board(), [], set()
    for ply, u in enumerate(moves):
        pieces = chess.popcount(board.occupied)
        interesting = ply >= 12 and (rng.random() < 0.15 or ply >= len(moves) - 5)
        if interesting and board.outcome(claim_draw=True) is None:
            e = P.evaluate(_engine, board, board.turn, 20_000)
            kinds = []
            if e["m"] is not None and 1 <= e["m"] <= 3:
                kinds.append(("near_checkmate", board.turn))
            elif e["m"] is not None and -3 <= e["m"] <= -1:
                kinds.append(("near_checkmate", board.turn))
            elif pieces <= 12 and abs(e["v"]) >= 0.5:
                kinds.append(("winning_endgame", board.turn if e["v"] > 0 else not board.turn))
                kinds.append(("defensive_endgame", board.turn if e["v"] < 0 else not board.turn))
            elif pieces >= 16 and ply >= 16 and abs(e["v"]) < 0.9:
                kinds.append(("middlegame", board.turn))
            for kind, learner in kinds:
                role = "attack" if (e["v"] > 0) == (learner == board.turn) else "defend"
                if (kind, role) not in used:
                    used.add((kind, role))
                    out.append({"kind": kind, "role": role, "learner_white": learner,
                                "history": moves[:ply], "fen": board.fen(), "value": e["v"],
                                "game": index})  # fmt: skip
        board.push_uci(u)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=900)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--seed", type=int, default=4242)
    args = ap.parse_args()
    cases = load_cases(args.benchmark)
    key = lambda fen: fen.rsplit(" ", 2)[0]  # noqa: E731
    held = {key(c["fen"]) for c in cases}
    found = defaultdict(list)
    with P.engine_pool(args.workers) as pool:
        jobs = [(args.seed, i) for i in range(args.games)]
        for rows in pool.map(_find, jobs, chunksize=4):
            for r in rows:
                if key(r["fen"]) not in held:
                    found[r["kind"]].append(r)
    with Path(args.out).open("w") as f:
        for rows in found.values():
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print({k: dict(Counter(r["role"] for r in v)) for k, v in found.items()})


if __name__ == "__main__":
    main()
