"""Reads run folders incrementally. Never writes to the trainer's files."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import chess

from chess_consciousness.env.observations import canonical_uci
from chess_consciousness.env.piece_registry import SLOTS
from chess_consciousness.evaluation.arena import position_value

_ID = re.compile(r"(?<![A-Za-z])([PNBRQK])[_ ]?([a-h])(?![A-Za-z0-9])")
_SQUARE = re.compile(r"(?<![A-Za-z0-9])([a-h][1-8])(?![0-9])", re.I)


def mentions(text: str, sender: str, squares: dict[str, str]) -> list[str]:
    """Teammates a message refers to: by name (N_g) or by the square they stand on."""
    at = {sq: slot for slot, sq in squares.items()}
    found = {f"{a}_{b}" for a, b in _ID.findall(text)} & set(squares)
    found |= {at[s.lower()] for s in _SQUARE.findall(text) if s.lower() in at}
    return sorted(found - {sender}, key=SLOTS.index)


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


class Tail:
    """Complete lines appended to a file since the last call, with byte offsets."""

    def __init__(self, path: Path):
        self.path, self.offset = path, 0

    def read(self):
        try:
            with self.path.open("rb") as f:
                f.seek(self.offset)
                data = f.read()
        except OSError:
            return
        for line in data.splitlines(keepends=True):
            if not line.endswith(b"\n"):
                break
            start, self.offset = self.offset, self.offset + len(line)
            try:
                yield start, len(line), json.loads(line)
            except ValueError:
                continue


def light_row(i: int, r: dict) -> dict:
    proposers = [p for p, _ in r["candidates"]]
    squares = {a["agent_id"]: a["square"] for a in r["agents"]}
    votes = [[v, proposers[k]] for v, k in r["votes"].items()]
    t = r.get("trainer_only", {})
    return {
        "i": i,
        "time": r.get("time"),
        "iteration": r.get("iteration"),
        "game": r["game_id"],
        "turn": r["turn_index"],
        "side": r["side"],
        "move": r["chosen"]["canonical"],
        "by": r["chosen"]["proposer"],
        "tie": r["chosen"]["tie_broken"],
        "top": max(r["vote_counts"]),
        "voters": len(votes),
        "value": t.get("value_before"),
        "ended": bool(t.get("terminated") or t.get("truncated")),
        "votes": votes,
        "alive": list(squares),
        "mentions": [
            [s, m] for s, text in r["messages"] for m in mentions(text, s, squares)
        ],
    }


class Run:
    def __init__(self, folder: Path):
        self.folder, self.name = folder, folder.name
        self.lock = threading.Lock()
        self.tail = Tail(folder / "decisions.jsonl")
        self.rows: list[dict] = []
        self.where: list[tuple[int, int]] = []
        self.analysis: dict[int, dict] = {}
        for _, _, a in Tail(folder / "analysis.jsonl").read():
            self.analysis[a["i"]] = a

    def refresh(self) -> None:
        with self.lock:
            for start, size, row in self.tail.read():
                self.rows.append(light_row(len(self.rows), row))
                self.where.append((start, size))

    def decision(self, i: int) -> dict:
        start, size = self.where[i]
        with self.tail.path.open("rb") as f:
            f.seek(start)
            row = json.loads(f.read(size))
        return {**row, "i": i, "analysis": self.analysis.get(i), "light": self.rows[i]}

    def game(self, game_id: str) -> list[dict]:
        self.refresh()
        return [self.decision(r["i"]) for r in list(self.rows) if r["game"] == game_id]

    def summary(self) -> dict:
        self.refresh()
        status = read_json(self.folder / "status.json") or {}
        cfg = (read_json(self.folder / "run.json") or {}).get("config") or {}
        report = read_json(self.folder / "summary.json") or {}
        return {
            "name": self.name,
            "status": status,
            "decisions": len(self.rows),
            "settings": {
                "Sight": cfg.get("environment", {}).get("observation")
                or report.get("condition", {}).get("observation"),
                "Learning rate": cfg.get("ppo", {}).get("lr"),
                "Choice temperature": cfg.get("model", {}).get("choice_temperature"),
                "Decisions per update": cfg.get("rollout", {}).get("learner_decisions_per_update"),
                "Opponent": cfg.get("rollout", {}).get("opponent")
                or report.get("condition", {}).get("opponent"),
                "KL limit": cfg.get("ppo", {}).get("target_kl"),
                "Mismatch limit": cfg.get("ppo", {}).get("logratio_tolerance"),
            },
            "report": {k: report[k] for k in ("outcomes", "candidate_regret_mean") if k in report},
            "has_influence": "influence" in report,
        }

    def metrics(self) -> dict:
        self.refresh()
        rows = [r for _, _, r in Tail(self.folder / "metrics.jsonl").read()]
        for r in rows:
            ev = r.get("evaluation")
            if ev:
                r["evaluation"] = {k: ev[k] for k in ("condition", "outcomes", "engine_value_mean")}
        groups = defaultdict(list)
        for i, a in list(self.analysis.items()):
            if i < len(self.rows):
                groups[self.rows[i]["iteration"] or 0].append((a, self.rows[i]))
        quality = []
        for it in sorted(groups):
            g = groups[it]
            mean = lambda key: sum(a[key] for a, _ in g) / len(g)  # noqa: E731
            quality.append(
                {
                    "iteration": it,
                    "n": len(g),
                    "loss": mean("best") - mean("chosen"),
                    "random_loss": mean("best") - mean("legal_mean"),
                    "pick_loss": mean("team_best") - mean("chosen"),
                    "best_pick": sum(a["chosen"] >= a["team_best"] - 0.005 for a, _ in g) / len(g),
                    "random_pick": sum(a["near_best_share"] for a, _ in g) / len(g),
                }
            )
        return {
            "updates": rows,
            "quality": quality,
            "ppo": [r for _, _, r in Tail(self.folder / "ppo.jsonl").read()],
        }

    def games(self) -> list[dict]:
        self.refresh()
        out: dict[str, dict] = {}
        finished = {}
        for path in sorted((self.folder / "replays").glob("*.jsonl")):
            with path.open() as f:
                for line in f:  # game rows come first in each file
                    if '"type": "game"' not in line[:20]:
                        break
                    g = json.loads(line)
                    finished[g["game_id"]] = g
        for _, _, g in Tail(self.folder / "games.jsonl").read():
            if g.get("type") == "game":
                finished[g["game_id"]] = g
        for r in list(self.rows):
            g = out.setdefault(
                r["game"], {"game": r["game"], "side": r["side"], "turns": 0, "ended": False}
            )
            g["turns"] += 1
            g["ended"] |= r["ended"]
            g["last"] = r["i"]
        for name, g in out.items():
            f = finished.get(name)
            if f:
                g |= {"ended": True, "result": f["result"], "termination": f["termination"]}
            video = self.folder / "videos" / f"{name}.mp4"
            g["video"] = video.stat().st_mtime if video.exists() else None
            note = read_json(video.with_suffix(".json")) or {}
            g["video_turns"] = note.get("turns")
        return list(out.values())[::-1]


class Store:
    def __init__(self, root: Path):
        self.root, self.runs = root, {}
        self.lock = threading.Lock()

    def scan(self) -> list[Run]:
        with self.lock:
            for status in self.root.glob("*/status.json"):
                name = status.parent.name
                if name not in self.runs:
                    self.runs[name] = Run(status.parent)
            return [self.runs[n] for n in sorted(self.runs)]

    def get(self, name: str) -> Run:
        self.scan()
        return self.runs[name]  # KeyError for anything that is not a known run


class Analyst(threading.Thread):
    """Scores every legal move with its own engine, for the dashboard only.

    Runs outside the trainer, so nothing here can reach an agent or an update.
    """

    def __init__(self, store: Store, make_engine):
        super().__init__(daemon=True)
        self.store, self.make_engine = store, make_engine

    def analyse(self, critic, row: dict) -> dict:
        board = chess.Board(row["trainer_only"]["fen_before"])
        color = board.turn
        values = {}
        for m in list(board.legal_moves):
            uci = canonical_uci(m, color)
            board.push(m)
            values[uci] = position_value(critic, board, color)
            board.pop()
        team = [values[u] for _, u in row["candidates"]]
        best = max(values, key=values.get)
        return {
            "best": values[best],
            "best_move": best,
            "legal": len(values),
            "legal_mean": sum(values.values()) / len(values),
            "team": team,
            "team_best": max(team),
            "near_best_share": sum(v >= max(team) - 0.005 for v in team) / len(team),
            "chosen": values[row["chosen"]["canonical"]],
        }

    def run(self):
        critic = self.make_engine()
        while True:
            idle = True
            for run in self.store.scan():
                run.refresh()
                todo = [i for i in range(len(run.rows)) if i not in run.analysis][:40]
                for i in todo:
                    idle = False
                    result = {"i": i, **self.analyse(critic, run.decision(i))}
                    run.analysis[i] = result
                    with (run.folder / "analysis.jsonl").open("a") as f:
                        f.write(json.dumps(result) + "\n")
            if idle:
                time.sleep(2)


class SystemSampler(threading.Thread):
    """GPU, CPU, memory and disk every few seconds; keeps a day of history."""

    FIELDS = ("utilization.gpu", "memory.used", "memory.total", "power.draw", "power.limit",
              "temperature.gpu")  # fmt: skip

    def __init__(self, root: Path, every: float = 3.0):
        super().__init__(daemon=True)
        self.root, self.every = root, every
        self.samples: deque = deque(maxlen=int(86400 / every))
        self.path = root / "system.jsonl"
        for _, _, s in Tail(self.path).read():
            self.samples.append(s)
        self.names: list[str] = []

    @staticmethod
    def _number(path):
        try:
            return int(Path(path).read_text().split()[0])
        except (OSError, ValueError, IndexError):
            return None

    def _cpu_seconds(self):
        try:
            for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines():
                if line.startswith("usage_usec"):
                    return int(line.split()[1]) / 1e6
        except OSError:
            return None

    def sample(self) -> dict:
        s = {"t": time.time(), "gpu": []}
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name," + ",".join(self.FIELDS),
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10,
            ).stdout  # fmt: skip
            rows = [x.split(", ") for x in out.strip().splitlines()]
            self.names = [r[0] for r in rows]
            s["gpu"] = [[float(v) if v[:1].isdigit() else None for v in r[1:]] for r in rows]
        except (OSError, subprocess.TimeoutExpired):
            pass
        s["cpu_s"] = self._cpu_seconds()
        used = self._number("/sys/fs/cgroup/memory.current")
        s["ram"] = used and used / 1e9
        disk = shutil.disk_usage(self.root)
        s["disk"], s["disk_total"] = disk.used / 1e9, disk.total / 1e9
        return s

    def run(self):
        while True:
            s = self.sample()
            if self.samples and s["cpu_s"] is not None and self.samples[-1].get("cpu_s"):
                last = self.samples[-1]
                if 0 < s["t"] - last["t"] < 60 and s["cpu_s"] >= last["cpu_s"]:
                    s["cores"] = (s["cpu_s"] - last["cpu_s"]) / (s["t"] - last["t"])
            self.samples.append(s)
            try:
                with self.path.open("a") as f:
                    f.write(json.dumps(s) + "\n")
            except OSError:
                pass
            time.sleep(self.every)

    def history(self, minutes: float, points: int = 240) -> dict:
        since = time.time() - minutes * 60
        rows = [s for s in list(self.samples) if s["t"] >= since]
        size = max(1, -(-len(rows) // points))
        out = []
        for lo in range(0, len(rows), size):
            part = rows[lo : lo + size]

            def avg(values):
                values = [v for v in values if v is not None]
                return sum(values) / len(values) if values else None

            last = part[-1]
            out.append(
                {
                    "t": last["t"],
                    "gpu": [
                        [avg(p["gpu"][g][k] for p in part if len(p["gpu"]) > g) for k in range(6)]
                        for g in range(len(last["gpu"]))
                    ],
                    "cores": avg(p.get("cores") for p in part),
                    "ram": avg(p.get("ram") for p in part),
                    "disk": last["disk"],
                    "disk_total": last["disk_total"],
                }
            )
        return {"names": self.names, "samples": out}
