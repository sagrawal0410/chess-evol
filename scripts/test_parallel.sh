#!/bin/sh
# Run every test file in its own process, side by side. Same tests as `pytest -q`.
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-.venv/bin/python}
logs=$(mktemp -d)
pids=""
for f in tests/test_*.py; do
  "$PY" -m pytest -q "$f" >"$logs/$(basename "$f").log" 2>&1 &
  pids="$pids $!"
done
status=0
for p in $pids; do wait "$p" || status=1; done
tail -n 25 "$logs"/*.log
exit $status
