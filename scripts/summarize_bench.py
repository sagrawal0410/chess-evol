"""Score every finished condition of a plan: runs/experiments/<plan>/summary.json

python -m scripts.summarize_bench --plan pilot1 [--watch]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from chess_consciousness.bench import score
from chess_consciousness.bench.cases import load_cases
from chess_consciousness.seeding import derive_rng

SETS = ("E1", "E2", "E3", "E4")
TEMPERATURES = (4.0, 2.0, 1.0)
_cases = {}


def groups_of(case):
    out = [s for s in case["sets"]]
    if "E1" in out:
        out.append(f"E1/{case['split']}")
    if "E4" in out:
        out.append(f"E4/{case['category']}")
    return out


def job(args):
    bench, path, base_path, rule, temperature = args
    if bench not in _cases:
        _cases[bench] = {c["id"]: c for c in load_cases(bench)}
    cases = _cases[bench]
    rows = load_cases(path)
    kept = [r for r in rows if len(r["candidates"]) > 1]
    scored = score.score_condition(rows, cases, rule, temperature)
    base = None
    if base_path:
        base_rows = [r for r in load_cases(base_path) if len(r["candidates"]) > 1]
        base = dict(
            zip([r["id"] for r in base_rows], score.score_condition(base_rows, cases, "plurality", 4.0))
        )
    out = {}
    for name in sorted({g for r in kept for g in groups_of(cases[r["id"]])}):
        pick = [i for i, r in enumerate(kept) if name in groups_of(cases[r["id"]])]
        games = [cases[kept[i]["id"]]["game"] for i in pick]
        rng = derive_rng(0, "bootstrap", name)
        entry = {"n": len(pick), "games": len(set(games))}
        for key in scored[0]:
            x = np.array([scored[i][key] for i in pick], dtype=float)
            entry[key] = float(np.nanmean(x)) if not np.isnan(x).all() else None
        for key in ("regret", "p_near", "p_best"):
            x = np.array([scored[i][key] for i in pick], dtype=float)
            entry[f"{key}_ci"] = score.bootstrap(x, games, rng)
        for key in ("mate_proposed", "mate_taken", "mate_played"):
            x = np.array([scored[i][key] for i in pick], dtype=float)
            if not np.isnan(x).all():
                entry[f"{key}_ci"] = score.bootstrap(x, games, rng)
        if base:  # paired against the original setup on the same positions
            both = [(i, kept[i]["id"]) for i in pick if kept[i]["id"] in base]
            for key in ("regret", "p_near", "p_best"):
                d = np.array([scored[i][key] - base[c][key] for i, c in both])
                g = [cases[c]["game"] for _, c in both]
                entry[f"{key}_change"] = float(d.mean())
                entry[f"{key}_change_ci"] = score.bootstrap(d, g, rng)
        entry["tokens"] = float(np.mean([sum(kept[i]["tokens"].values()) for i in pick]))
        out[name] = entry
    return {"rule": rule, "temperature": temperature, "sets": out}


def follow_up_report(args):
    """Confidence calibration, on every position and per set."""
    bench, path = args
    cases = {c["id"]: c for c in load_cases(bench)}
    rows = [r for r in load_cases(path) if len(r["candidates"]) > 1]
    if not rows or "confidence" not in rows[0]:
        return None
    names = sorted({g for r in rows for g in groups_of(cases[r["id"]]) if g in SETS})
    out = {"all": score.confidence_report(rows, cases)}
    for name in names:
        out[name] = score.confidence_report(
            [r for r in rows if name in groups_of(cases[r["id"]])], cases)
    return out


def adaptive_report(args):
    """Discuss only on close votes: scored from a quiet and a talking run of the same setup."""
    bench, quiet, talk, temperature = args
    cases = {c["id"]: c for c in load_cases(bench)}
    a, b = ({r["id"]: r for r in load_cases(p) if len(r["candidates"]) > 1} for p in (quiet, talk))
    ids = [i for i in a if i in b]
    out = {}
    for name in SETS:
        use = [i for i in ids if name in groups_of(cases[i])]
        if not use:
            continue
        got, always = [], []
        for i in use:
            v = cases[i]["values"]
            got.append(score.adaptive_case(a[i], b[i], v, temperature, derive_rng(0, "adaptive", i)))
            always.append(score.score_case(b[i], v, "plurality", temperature, derive_rng(0, "score", i)))
        d = np.array([x["regret"] - y["regret"] for x, y in zip(got, always)])
        games = [cases[i]["game"] for i in use]
        out[name] = {"n": len(use)} | {k: float(np.mean([x[k] for x in got])) for k in got[0]}
        out[name]["regret_vs_always"] = float(d.mean())
        out[name]["regret_vs_always_ci"] = score.bootstrap(d, games, derive_rng(0, "bootstrap", name))
    return out


def summarize(folder: Path, bench: Path, baseline: str, pool) -> dict:
    done = sorted(p for p in folder.glob("*.jsonl"))
    old = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").exists() else {}
    known = old.get("conditions", {})
    base = folder / f"{baseline}.jsonl"
    base = str(base) if base.exists() else None
    if old.get("baseline") != base:
        known = {}
    jobs, keys, fresh = [], [], []
    for p in done:
        if p.stem in known:
            continue
        fresh.append(p)
        with p.open() as f:
            fields = json.loads(f.readline())
        extra = [rule for rule, field in score.FOLLOW_UPS if field in fields]
        for rule in score.RULES + tuple(extra):
            for t in TEMPERATURES:
                jobs.append((str(bench), str(p), base, rule, t))
                keys.append(p.stem)
    for name, r in zip(keys, pool.map(job, jobs)):
        meta = json.loads((folder / f"{name}.meta.json").read_text())
        entry = known.setdefault(name, {"meta": meta, "scores": []})
        entry["scores"].append(r)
    for p, r in zip(fresh, pool.map(follow_up_report, [(str(bench), str(p)) for p in fresh])):
        if r:
            known[p.stem]["confidence"] = r
    return {"plan": folder.name, "baseline": base, "updated": time.time(), "conditions": known}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--baseline", default="A_original")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--adaptive", nargs=2, metavar=("QUIET", "TALK"),
                    help="only report 'discuss when the vote is close' from two finished conditions")
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args()
    folder = Path(args.runs) / "experiments" / args.plan
    bench = Path(args.runs) / "benchmark" / "cases_frozen.jsonl"
    if args.adaptive:
        quiet, talk = (str(folder / f"{x}.jsonl") for x in args.adaptive)
        for t in TEMPERATURES:
            print(f"T{t:g}", json.dumps(adaptive_report((str(bench), quiet, talk, t))))
        return
    seen = None
    with ProcessPoolExecutor(args.workers) as pool:
        while True:
            files = sorted(p.name for p in folder.glob("*.meta.json"))
            if files and files != seen:
                result = summarize(folder, bench, args.baseline, pool)
                tmp = folder / "summary.tmp"
                tmp.write_text(json.dumps(result))
                os.replace(tmp, folder / "summary.json")
                seen = files
                print("scored", len(files), "conditions", flush=True)
            if not args.watch:
                break
            time.sleep(5)


if __name__ == "__main__":
    main()
