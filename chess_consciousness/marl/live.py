"""Append-only live feed of a run, for the dashboard.

Files in the run directory:
  status.json      what the process is doing right now (replaced atomically)
  decisions.jsonl  every team decision as soon as it is made
  ppo.jsonl        every optimizer step

The feed only observes: it draws no random numbers and touches no model state. A failed
write is reported once and never stops a run.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path


class LiveFeed:
    def __init__(self, folder, **fixed):
        self.folder = Path(folder)
        self.fixed = {**fixed, "pid": os.getpid(), "started": time.time()}
        self.state: dict = {}
        self._last = 0.0
        self._warned = False

    def _safely(self, write) -> None:
        try:
            write()
        except OSError as e:
            if not self._warned:
                print(f"live feed disabled for now: {e}", file=sys.stderr, flush=True)
            self._warned = True

    def status(self, phase: str, throttle: float = 0.0, **data) -> None:
        now = time.time()
        if throttle and phase == self.state.get("phase") and now - self._last < throttle:
            return
        if phase != self.state.get("phase"):
            self.state = {"phase_started": now}
        self.state |= {"phase": phase, **data}
        self._last = now

        def write():
            self.folder.mkdir(parents=True, exist_ok=True)
            tmp = self.folder / "status.json.tmp"
            tmp.write_text(json.dumps({**self.fixed, **self.state, "updated": now}))
            os.replace(tmp, self.folder / "status.json")

        self._safely(write)

    def append(self, name: str, row: dict) -> None:
        def write():
            self.folder.mkdir(parents=True, exist_ok=True)
            with (self.folder / name).open("a") as f:
                f.write(json.dumps({"time": time.time(), **row}) + "\n")

        self._safely(write)
