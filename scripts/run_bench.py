"""Run frozen-model conditions on the benchmark positions and score them.

python -m scripts.run_bench --plan plans/pilot1.yaml --shard 0/2
Each condition writes runs/experiments/<plan>/<condition>.jsonl; existing ones are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from chess_consciousness.agents.backends import make_actor
from chess_consciousness.agents.base import DISCUSS, EVALUATE, PROPOSAL, VOTE
from chess_consciousness.agents.qwen_actor import LMActor
from chess_consciousness.bench.cases import inbox_of, load_cases, make_turn, write_cases
from chess_consciousness.config import load_config
from chess_consciousness.env.communication import deliver
from chess_consciousness.marl.team import (
    Protocol, candidate_table, candidate_text, sample_language, sample_messages,
    sample_proposals, sample_votes,
)  # fmt: skip

DEFAULTS = {
    "prompt": "original", "public": 0, "private": 0, "anonymous": False,
    "fresh": False,  # also regenerate messages and proposals instead of the frozen ones
    "runoff": False,  # a second vote between the two leading candidates
    "elicit_ranking": False,  # ask separately for a second and third choice
    "confidence": False,  # ask how sure each voter is
    "first_vote_temperature": 2.0,  # draws the ballots these follow-ups build on
    "proposal_temperature": 4.0, "observation": "global", "sets": None,
    "draw_notes": False, "move_notes": "none",  # rule facts shown beside the moves
    "seed": 0,  # another value redraws every text, option order and ballot
}  # fmt: skip


def actor_for(base: LMActor, c: dict) -> LMActor:
    """Same weights, different prompt, budgets and temperatures."""
    return LMActor(
        base.bank,
        base.tokenizer,
        max_context_tokens=base.prompts.max_tokens,
        max_new_tokens=base.max_new_tokens,
        max_batch=base.max_batch,
        exact=False,
        phase_temperature={PROPOSAL: c["proposal_temperature"], VOTE: 1.0},
        phase_tokens={DISCUSS: c["public"], EVALUATE: c["private"]},
        prompt_style=c["prompt"],
    )


def recorded_logps(sample, texts: list[str]) -> list[float]:
    where = {t: k for k, t in enumerate(sample.choice_table)}
    return [round(sample.choice_logps[where[t]], 5) for t in texts]


CONFIDENCE = ("10%", "30%", "50%", "70%", "90%")


def follow_ups(actor, c, turns, inboxes, tables, discussions, notes, votes) -> dict[str, list]:
    """Second ballots. They build on one sampled first ballot per voter."""
    if not (c["runoff"] or c["elicit_ranking"] or c["confidence"]):
        return {}
    names = [[candidate_text(t, k) for k in table] for t, table in zip(turns, tables)]
    first, out = [], {}
    for i, t in enumerate(turns):
        picks = {}
        for slot, v in votes[i].items():
            x = np.array(recorded_logps(v, names[i])) / c["first_vote_temperature"]
            p = np.exp(x - x.max())
            picks[slot] = int(t.team.rng(slot, "first_ballot").choice(len(p), p=p / p.sum()))
        first.append(picks)
    out["first_votes"] = first
    ask = lambda salt, fn: sample_votes(  # noqa: E731
        actor, turns, inboxes, tables, discussions, notes, salt=(salt,), follow_up=fn
    )
    if c["runoff"]:
        finals = []
        for t, table, picks in zip(turns, tables, first):
            counts = np.bincount(list(picks.values()), minlength=len(table)).astype(float)
            counts += t.team.rng("runoff_tie").random(len(table)) * 0.5  # seeded tie-break
            finals.append(sorted(int(k) for k in np.argsort(-counts)[:2]))

        def second(i, slot):
            return {
                "options": tuple(names[i][k] for k in finals[i]),
                "context": "The first vote is over. Only the leading candidates remain.",
            }

        result = ask("runoff", second)
        out["finalists"] = finals
        out["runoff"] = [
            {s: recorded_logps(v, [names[i][k] for k in finals[i]]) for s, v in r.items()}
            for i, r in enumerate(result)
        ]
    if c["elicit_ranking"]:
        ranked = [{s: [k] for s, k in p.items()} for p in first]
        for place in ("second", "third"):
            def nth(i, slot, place=place):
                done = [names[i][k] for k in ranked[i][slot]]
                left = tuple(n for n in names[i] if n not in done)
                return {
                    "options": left or (done[-1],),
                    "context": "You already ranked, best first: " + ", ".join(done) + ".",
                    "ask": ("Phase: vote. Remaining candidate moves:",
                            f"Choose your {place} choice. Reply with one label only."),
                }  # fmt: skip

            result = ask(place, nth)
            for i, r in enumerate(result):
                for slot, v in r.items():
                    k = names[i].index(v.text)
                    if k not in ranked[i][slot]:
                        ranked[i][slot].append(k)
        out["elicited"] = ranked
    if c["confidence"]:
        def sure(i, slot):
            return {
                "options": CONFIDENCE,
                "context": f"You voted for {names[i][first[i][slot]]}.",
                "ask": ("Phase: confidence. How likely is it that no other candidate is clearly "
                        "better than the move you voted for?", "Reply with one label only."),
            }  # fmt: skip

        result = ask("confidence", sure)
        out["confidence"] = [
            {s: recorded_logps(v, list(CONFIDENCE)) for s, v in r.items()} for r in result
        ]
    return out


def run_condition(base, cases, c: dict, live=None) -> tuple[list[dict], dict]:
    actor = actor_for(base, c)
    protocol = Protocol(c["public"] > 0, c["private"] > 0, 1, c["anonymous"])
    seconds, mark = {}, [time.perf_counter()]

    def lap(name):
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        now = time.perf_counter()
        seconds[name], mark[0] = now - mark[0], now
        if live:
            live(name)

    turns = [make_turn(x, protocol, c["seed"], c["observation"], c["draw_notes"], c["move_notes"]) for x in cases]
    lap("setup")
    if c["fresh"]:
        comm = sample_messages(actor, turns)
        inboxes = [deliver({s: x.text for s, x in m.items()}) for m in comm]
        lap("messages")
        proposed = sample_proposals(actor, turns, inboxes)
        texts = [{s: x.text for s, x in p.items()} for p in proposed]
        lap("proposals")
    else:
        inboxes = [inbox_of(x) for x in cases]
        texts = [x["proposals"] for x in cases]
    tables = [candidate_table(t, p) for t, p in zip(turns, texts)]
    talk = sample_language(actor, turns, inboxes, tables, DISCUSS)
    discussions = [deliver({s: x.text for s, x in d.items()}) for d in talk]
    lap("deliberation")
    notes = sample_language(actor, turns, inboxes, tables, EVALUATE, discussions)
    lap("evaluation")
    votes = sample_votes(actor, turns, inboxes, tables, discussions, notes)
    lap("votes")
    follow = follow_ups(actor, c, turns, inboxes, tables, discussions, notes, votes)
    lap("follow_ups")
    rows = []
    for i, x in enumerate(cases):
        names = [candidate_text(turns[i], k) for k in tables[i]]
        row = {
            "id": x["id"],
            "candidates": [[k.proposer, k.uci] for k in tables[i]],
            "voters": {s: recorded_logps(v, names) for s, v in votes[i].items()},
            "tokens": {
                "public": sum(len(s.output_ids) for s in talk[i].values()),
                "private": sum(len(s.output_ids) for s in notes[i].values()),
            },
        }
        row |= {k: v[i] for k, v in follow.items()}
        if talk[i]:
            row["discussion"] = {s: v.text for s, v in talk[i].items()}
        if notes[i]:
            row["notes"] = {s: v.text for s, v in notes[i].items()}
        if c["fresh"]:
            row["messages"] = dict(inboxes[i])
            row["proposal_logps"] = {
                s: dict(zip(v.choice_table, recorded_logps(v, list(v.choice_table))))
                for s, v in proposed[i].items()
            }
        rows.append(row)
    return rows, {"seconds": seconds, "longest_prompt": actor.prompts.longest,
                  "truncated_prompts": actor.prompts.truncations}  # fmt: skip


def load_actor(checkpoint: str | None, batch: int, context: int):
    cfg = load_config("configs/global.yaml")
    m = cfg.model
    # Frozen inference only: half precision and batching are ~20x faster, and all
    # conditions share them. Training keeps float32 and exact scoring.
    m.dtype, m.logp_mode, m.max_batch, m.max_context_tokens = "bfloat16", "exact", batch, context
    actor, bank, _ = make_actor(cfg.validate())
    if checkpoint:
        from chess_consciousness.marl.trainer import read_checkpoint

        bank.load(read_checkpoint(checkpoint)[1]["adapters"])
    actor.exact = False
    return actor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--freeze", action="store_true", help="give E4 its fixed messages and proposals")
    args = ap.parse_args()
    plan = yaml.safe_load(Path(args.plan).read_text())
    if plan.get("gpu_share"):  # leave the rest of the card to a training run
        torch.cuda.set_per_process_memory_fraction(plan["gpu_share"])
    k, n = map(int, args.shard.split("/"))
    bench = Path(args.runs) / "benchmark"
    actor = load_actor(plan.get("checkpoint"), plan.get("batch", 96), plan.get("context", 4096))
    out = Path(args.runs) / "experiments" / plan["name"]
    out.mkdir(parents=True, exist_ok=True)
    path = bench / "cases_frozen.jsonl"
    if args.freeze and not path.exists():
        cases = load_cases(bench / "cases.jsonl")
        todo = [c for c in cases if not c["proposals"]]
        rows, _ = run_condition(actor, todo, {**DEFAULTS, "fresh": True})
        for c, r in zip(todo, rows):
            c["messages"], c["proposals"] = r["messages"], dict(r["candidates"])
        write_cases(path.with_suffix(".tmp"), cases)
        os.replace(path.with_suffix(".tmp"), path)
        print("froze E4 inputs", flush=True)
    while not path.exists():
        time.sleep(2)
    cases = load_cases(path)
    gpu = int(os.environ.get("CUDA_VISIBLE_DEVICES", str(k)).split(",")[0] or k)
    mine = list(plan["conditions"].items())[k::n]
    for name, spec in mine:
        target = out / f"{name}.jsonl"
        if target.exists():
            continue
        c = {**DEFAULTS, **plan.get("defaults", {}), **(spec or {})}
        use = [x for x in cases if not c["sets"] or set(c["sets"]) & set(x["sets"])][: args.limit]
        start = time.time()

        def note(phase):
            status = {"plan": plan["name"], "condition": name, "phase": phase, "gpu": gpu,
                      "position": mine.index((name, spec)) + 1, "of": len(mine), "updated": time.time()}  # fmt: skip
            (out / f"_status{k}.json").write_text(json.dumps(status))

        rows, meta = run_condition(actor, use, c, note)
        write_cases(target.with_suffix(".tmp"), rows)
        os.replace(target.with_suffix(".tmp"), target)
        meta |= {"condition": c, "cases": len(use), "total_seconds": time.time() - start}
        (out / f"{name}.meta.json").write_text(json.dumps(meta, indent=2))
        print(f"{name}: {len(use)} positions in {meta['total_seconds']:.0f}s", flush=True)
    (out / f"_status{k}.json").write_text(json.dumps({"plan": plan["name"], "condition": None, "phase": "finished", "gpu": gpu, "updated": time.time()}))


if __name__ == "__main__":
    main()
