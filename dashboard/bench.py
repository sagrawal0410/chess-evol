"""Results of the frozen-model experiments, read from runs/experiments."""
from __future__ import annotations

import json
from pathlib import Path

from .data import read_json


class Bench:
    def __init__(self, root: Path):
        self.root = root
        self._cases: tuple[float, dict] = (0.0, {})
        self._rows: dict[Path, dict] = {}

    def plans(self) -> list[Path]:
        return sorted(p for p in (self.root / "experiments").glob("*") if p.is_dir())

    def overview(self) -> dict:
        return {
            "benchmark": read_json(self.root / "benchmark" / "info.json"),
            "plans": [
                {
                    "name": p.name,
                    "done": len(list(p.glob("*.meta.json"))),
                    "status": [read_json(s) for s in sorted(p.glob("_status*.json"))],
                    "examples": self._ids(),
                }
                for p in self.plans()
            ],
        }

    def _plan(self, name: str) -> Path:
        return {p.name: p for p in self.plans()}[name]  # KeyError for unknown names

    def summary(self, plan: str) -> dict:
        return read_json(self._plan(plan) / "summary.json") or {"conditions": {}}

    def cases(self) -> dict:
        path = self.root / "benchmark" / "cases_frozen.jsonl"
        if not path.exists():
            return {}
        stamp = path.stat().st_mtime
        if self._cases[0] != stamp:
            with path.open() as f:
                self._cases = (stamp, {c["id"]: c for c in map(json.loads, f)})
        return self._cases[1]

    def _ids(self) -> list[str]:
        """Positions with exactly one near-optimal proposal first: the hardest votes."""
        cases = self.cases().values()
        return [c["id"] for c in sorted(cases, key=lambda c: "E2" not in c["sets"])][:200]

    def example(self, plan: str, condition: str, case_id: str) -> dict:
        path = {p.stem: p for p in self._plan(plan).glob("*.jsonl")}[condition]
        if path not in self._rows:
            with path.open() as f:
                self._rows[path] = {r["id"]: r for r in map(json.loads, f)}
        row, case = self._rows[path][case_id], self.cases()[case_id]
        return {
            "fen": case["fen"],
            "white": case["white"],
            "sets": case["sets"],
            "category": case["category"],
            "messages": row.get("messages") or case["messages"],
            "values": {u: case["values"][u]["v"] for _, u in row["candidates"]},
            "best_legal": max(x["v"] for x in case["values"].values()),
            **{k: row.get(k) for k in ("candidates", "voters", "discussion", "notes")},
        }
