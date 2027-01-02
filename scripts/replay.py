"""Print a recorded game: python -m scripts.replay FILE.jsonl [--game g0] [--agent N_g]"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--game")
    ap.add_argument("--agent", help="also show this agent's own view each turn")
    ap.add_argument("--limit", type=int, default=0, help="decisions to print (0 = all)")
    ap.add_argument("--trainer", action="store_true", help="show trainer-only values")
    args = ap.parse_args()
    with open(args.file) as f:
        rows = [json.loads(line) for line in f]
    steps = [r for r in rows if r["type"] in ("step", "decision")]
    if not steps:
        raise SystemExit("no decisions in this file")
    game = args.game or steps[0]["game_id"]
    for g in rows:
        if g["type"] == "game" and g["game_id"] == game:
            print(
                f"game {game}: learner {g['learner']} vs {g['opponent']}, result {g['result']} "
                f"({g['termination']}), {g['plies']} plies"
            )
    steps = [s for s in steps if s["game_id"] == game]
    if not steps:
        raise SystemExit(f"game {game!r} not in file")
    for s in steps[: args.limit or None]:
        print(f"\n== turn {s['turn_index']} ==")
        if args.agent:
            for a in s["agents"]:
                if a["agent_id"] == args.agent:
                    print(a["board_seen"])
        for sender, text in s["messages"]:
            print(f"  {sender}: {text!r}")
        tally = {}
        for voter, i in s["votes"].items():
            tally.setdefault(i, []).append(voter)
        for i, (proposer, uci) in enumerate(s["candidates"]):
            print(f"  [{len(tally.get(i, []))}] {proposer} {uci}  <- {' '.join(tally.get(i, []))}")
        c = s["chosen"]
        print(f"  played {c['uci']} by {c['proposer']}" + (" (tie-break)" if c["tie_broken"] else ""))
        if s.get("opponent_move"):
            print(f"  opponent replied {s['opponent_move']}")
        if args.trainer and "trainer_only" in s:
            t = s["trainer_only"]
            print(
                f"  V={t['value_before']:+.3f} -> {t['value_next']:+.3f}  r={t['terminal_reward']:+.0f}"
                f"  A={t['advantage_raw']:+.3f}"
            )


if __name__ == "__main__":
    main()
