"""Arena evaluation, message ablations, adapter swaps and causal interventions.

Zero-shot baseline:  python -m scripts.evaluate --config configs/global.yaml
Trained policy:      python -m scripts.evaluate --checkpoint runs/global_s0
"""
import argparse
import json
from pathlib import Path

from chess_consciousness.agents.backends import make_actor
from chess_consciousness.config import Config, config_from_dict, load_config
from chess_consciousness.critic.stockfish import make_critic
from chess_consciousness.env.communication import TRANSFORMS
from chess_consciousness.env.piece_registry import SLOTS
from chess_consciousness.evaluation.arena import run_arena
from chess_consciousness.evaluation.interventions import collect_situations, influence_by_sender
from chess_consciousness.marl.live import LiveFeed
from chess_consciousness.marl.opponents import make_opponent
from chess_consciousness.marl.records import decision_to_dict
from chess_consciousness.marl.trainer import read_checkpoint, write_text_atomic


def parse_swaps(items) -> dict[str, str]:
    """"N_b:N_g" makes each of the two pieces act with the other's adapter."""
    mapping = {}
    for item in items:
        a, sep, b = item.partition(":")
        if not sep or a not in SLOTS or b not in SLOTS or {a, b} & set(mapping):
            raise SystemExit(f"bad --swap {item!r}")
        mapping |= {a: b, b: a}
    return mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", help="run or checkpoint directory")
    ap.add_argument("--config", help="without --checkpoint: evaluate the untrained policy")
    ap.add_argument("--set", action="append", default=[], metavar="section.key=value")
    ap.add_argument("--opponent", help="random | random_legal | greedy_material | weak_greedy | weak_stockfish")
    ap.add_argument("--games", type=int)
    ap.add_argument("--eval-seed", type=int)
    ap.add_argument("--sampling", choices=["sample", "greedy"])
    ap.add_argument("--messages", choices=sorted(TRANSFORMS), default="normal")
    ap.add_argument("--swap", action="append", default=[], metavar="SLOT:SLOT")
    ap.add_argument("--regret", action="store_true", help="engine regret among team candidates")
    ap.add_argument("--influence", type=int, default=0, metavar="N", help="N causal situations")
    ap.add_argument("--influence-senders", default=",".join(SLOTS))
    ap.add_argument("--influence-repeats", type=int, default=8)
    ap.add_argument("--parallel", type=int, help="games played side by side")
    ap.add_argument("--fast", action="store_true",
                    help="batched sampling; recorded log-probs are then approximate")
    ap.add_argument("--out", help="write JSON results and per-decision logs here")
    args = ap.parse_args()
    if bool(args.checkpoint) == bool(args.config):
        ap.error("give exactly one of --checkpoint or --config")

    tensors = state = None
    if args.checkpoint:
        if args.set:
            ap.error("--set would silently change a trained policy's conditions; use --config")
        state, tensors = read_checkpoint(args.checkpoint)
        cfg: Config = config_from_dict(state["config"])
    else:
        cfg = load_config(args.config, args.set)
    ev = cfg.evaluation
    if args.opponent:
        ev.opponent = {"random": "random_legal"}.get(args.opponent, args.opponent)
    if args.games:
        ev.games = args.games
    if args.eval_seed is not None:
        ev.seed = args.eval_seed
    if args.sampling:
        ev.sampling = args.sampling

    if args.fast:  # the policy is the same, only its log-probs are not rescored one by one
        cfg.model.logp_mode, cfg.model.mixed_adapter_inference = "batched", True
        cfg.model.max_batch = max(cfg.model.max_batch, 32)

    actor, bank, model_info = make_actor(cfg)
    if tensors:
        bank.load(tensors["adapters"])
        actor.policy_version = state["policy_version"]
    opponent = make_opponent(ev.opponent, cfg.critic.path)
    live = LiveFeed(args.out, kind="evaluation", trained=bool(tensors)) if args.out else None

    def on_decision(session, decision, fen, count, games_done, games):
        live.append(
            "decisions.jsonl",
            {
                "game_id": session.game_id,
                "side": "white" if session.learner_color else "black",
                **decision_to_dict(decision),
                "trainer_only": {"fen_before": fen},
            },
        )
        live.status("evaluating", done=games_done, of=games, decisions=count)

    if live:
        live.status("evaluating", done=0, of=ev.games)
    with make_critic(cfg.critic) as critic:
        try:
            result = run_arena(
                cfg,
                actor,
                critic,
                opponent=opponent,
                messages=args.messages,
                adapter_map=parse_swaps(args.swap),
                regret=args.regret,
                parallel=args.parallel,
                on_decision=on_decision if live else None,
            )
            report = {"model": model_info, "trained": bool(tensors), **result.summary}
            if args.influence:
                situations = collect_situations(cfg, actor, opponent, args.influence)
                report["influence"] = influence_by_sender(
                    actor,
                    situations,
                    args.influence_senders.split(","),
                    repeats=args.influence_repeats,
                    critic=critic,
                )
        finally:
            opponent.close()
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        write_text_atomic(out / "summary.json", json.dumps(report, indent=2))
        with (out / "games.jsonl").open("w") as f:
            for g in result.games:
                f.write(json.dumps({"type": "game", **g}) + "\n")
            for game_id, d in result.decisions:
                f.write(
                    json.dumps({"type": "decision", "game_id": game_id, **decision_to_dict(d)})
                    + "\n"
                )
        live.status("finished", done=ev.games, of=ev.games)
        print("wrote", out)
    print(json.dumps({k: report[k] for k in ("condition", "outcomes")}, indent=2))


if __name__ == "__main__":
    main()
