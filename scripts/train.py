"""python -m scripts.train --config configs/smoke.yaml [--seed 0] [--resume RUN_DIR]"""
import argparse

from chess_consciousness.config import load_config
from chess_consciousness.marl.trainer import Trainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--iterations", type=int, help="total iterations, counting resumed ones")
    ap.add_argument("--name", help="run directory name (default: config name + seed)")
    ap.add_argument("--resume", help="run or checkpoint directory")
    ap.add_argument("--set", action="append", default=[], metavar="section.key=value")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.iterations is not None:
        cfg.num_iterations = args.iterations
    cfg.name = args.name or f"{cfg.name}_s{cfg.seed}"

    def report(m):
        g, r = m["games"], m["rollout"]
        ppo = m["ppo"].values()
        kl = sum(x["approx_kl"] for x in ppo) / max(1, len(ppo))
        print(
            f"iter {m['iteration']}: {r['learner_decisions']} decisions, "
            f"W/D/L/cap {g['wins']}/{g['draws']}/{g['losses']}/{g['capped']}, "
            f"mean KL {kl:.2e}, rollout {r['seconds']:.1f}s, ppo {m['ppo_seconds']:.1f}s",
            flush=True,
        )
        if "evaluation" in m:
            print("  eval:", m["evaluation"]["outcomes"], flush=True)

    trainer = Trainer(cfg, resume=args.resume)
    try:
        trainer.train(report)
    except BaseException as e:
        trainer.live.status("stopped", error=f"{type(e).__name__}: {e}"[:500])
        raise
    finally:
        trainer.close()
    print("run directory:", trainer.run_dir)


if __name__ == "__main__":
    main()
