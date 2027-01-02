"""Build the fixed evaluation sets E1-E4 (CPU only).

python -m scripts.build_benchmark --runs runs/pilot_lr2e5_s0 runs/pilot_lr1e4_s0 --out runs/benchmark
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import chess
import numpy as np

from chess_consciousness.bench import positions as P
from chess_consciousness.bench.cases import NEAR, replay_run, write_cases
from chess_consciousness.config import EnvironmentConfig
from chess_consciousness.seeding import derive_rng

# Selection rule on the dashboard's 1,000-node values. It reproduces the subset sizes of
# the original pilot analysis to within one position (512/167/277 against 513/167/278).
STAKES, FOUND, UNIQUE, FAILED = 0.2, 0.01, 0.2, 0.5
_engine = None


def _get():
    global _engine
    _engine = _engine or P.engine_for()
    return _engine


def _score(job):
    history, nodes = job
    board = chess.Board()
    for u in history:
        board.push_uci(u)
    return P.move_values(_get(), board, nodes)


def _candidates(job):
    """A few positions from one generated game, with quick values and a category."""
    seed, index = job
    moves = P.play_game(_get(), seed, index)
    rng = derive_rng(seed, "position_pick", index)
    out, board = [], chess.Board()
    wanted = set(int(x) for x in rng.choice(max(1, len(moves)), size=min(14, len(moves)), replace=False))
    wanted |= {len(moves) - 1}
    for ply, u in enumerate(moves):
        if ply in wanted and ply >= 4:
            kind = P.categorize(board, P.move_values(_get(), board, 2000))
            if kind:
                out.append({"game": f"gen{index}", "history": moves[:ply], "category": kind,
                            "fen": board.fen(), "white": board.turn})  # fmt: skip
        board.push_uci(u)
    return out


def recorded(runs, updates):
    rows, seen, total = [], set(), 0
    for run in map(Path, runs):
        log = [json.loads(x) for x in (run / "decisions.jsonl").open()]
        analysis = {a["i"]: a for a in map(json.loads, (run / "analysis.jsonl").open())}
        for c in replay_run(log, EnvironmentConfig()):
            if c["iteration"] > updates:
                continue
            total += 1
            row = log[c["i"]]
            key = (c["fen"], tuple(map(tuple, row["candidates"])), tuple(row["votes"].items()))
            a = analysis[c["i"]]
            if key in seen:
                continue
            seen.add(key)
            if a["best"] - a["legal_mean"] < STAKES or a["best"] - a["team_best"] > FOUND:
                continue
            if len(a["team"]) < 2:
                continue
            sets = ["E1"]
            if sum(a["best"] - q <= UNIQUE for q in a["team"]) == 1:
                sets.append("E2")
            if a["best"] - a["chosen"] > FAILED:
                sets.append("E3")
            game = f"{run.name}/{c['game']}"
            rows.append({**c, "id": f"{run.name}-{c['i']}", "game": game, "sets": sets,
                         "category": "pilot"})  # fmt: skip
    return rows, total, len(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=7)
    ap.add_argument("--games", type=int, default=1500)
    ap.add_argument("--per-category", type=int, default=60)
    ap.add_argument("--nodes", type=int, default=100_000)
    ap.add_argument("--workers", type=int, default=100)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()
    cases, total, unique = recorded(args.runs, args.updates)
    fens = {c["fen"].rsplit(" ", 2)[0] for c in cases}
    with P.engine_pool(args.workers) as pool:
        pools = {k: [] for k in P.CATEGORIES}
        for found in pool.map(_candidates, [(args.seed, i) for i in range(args.games)], chunksize=4):
            taken = set()
            for c in found:  # at most one position per category and game
                if c["category"] not in taken and c["fen"].rsplit(" ", 2)[0] not in fens:
                    taken.add(c["category"])
                    pools[c["category"]].append(c)
        for kind, items in pools.items():
            pick = derive_rng(args.seed, "E4", kind).permutation(len(items))[: args.per_category]
            for j in sorted(int(x) for x in pick):
                c = items[j]
                cases.append({**c, "id": f"E4-{c['game']}-{len(c['history'])}", "sets": ["E4"],
                              "turn": 1, "memory": {}, "messages": None, "proposals": None})  # fmt: skip
        for c, q in zip(cases, pool.map(_score, [(c["history"], args.nodes) for c in cases])):
            c["values"] = q
    # E1-E3 are split by game: choices are made on `dev` and confirmed on `test` and E4.
    games = sorted({c["game"] for c in cases if "E1" in c["sets"]})
    order = derive_rng(args.seed, "split").permutation(len(games))
    dev = {games[int(j)] for j in order[: len(games) // 2]}
    for c in cases:
        c["split"] = "held_out" if "E4" in c["sets"] else "dev" if c["game"] in dev else "test"
    out = Path(args.out)
    write_cases(out / "cases.jsonl", cases)
    count = Counter(s for c in cases for s in c["sets"])
    count_split = Counter(f"{s}/{c['split']}" for c in cases for s in c["sets"])
    deep = [c for c in cases if c["proposals"]]
    q = [[c["values"][u]["v"] for u in c["proposals"].values()] for c in deep]
    info = {
        "decisions_logged": total, "after_deduplication": unique, "sets": count,
        "by_split": count_split, "E4_pool": {k: len(v) for k, v in pools.items()},
        "E4": Counter(c["category"] for c in cases if "E4" in c["sets"]),
        "rule": {"stakes": STAKES, "found": FOUND, "unique": UNIQUE, "failed": FAILED,
                 "near": NEAR, "selection_nodes": 1000, "scoring_nodes": args.nodes},
        # How far the shallow selection survives a 100x deeper search.
        "deep_check": {
            "E1_still_has_near_best": float(np.mean([
                max(x["v"] for x in c["values"].values()) - max(v) <= NEAR for c, v in zip(deep, q)])),
            "E2_still_unique": float(np.mean([
                sum(max(v) - x <= NEAR for x in v) == 1
                for c, v in zip(deep, q) if "E2" in c["sets"]])),
        },
    }  # fmt: skip
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
