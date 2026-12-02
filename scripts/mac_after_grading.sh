#!/usr/bin/env bash
# Runs after the main candidate grading finishes (laptop). Each step is resumable: execute
# skips programs that already have a result file.
#   1. re-run candidates: picks up the 4 programs quarantined after the Mac slept on battery
#   2. grade the greedy (temperature 0) answers: the anchor against SecRepoBench's Table 2
set -euo pipefail
cd "$(dirname "$0")/.."
WAIT_PID="${1:-}"
if [ -n "$WAIT_PID" ]; then
  echo "[$(date +%T)] waiting for grading process $WAIT_PID to finish"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
echo "[$(date +%T)] == [1/2] re-run candidates (only missing programs run)"
.venv/bin/python -m tiebreak.execute --candidates results/gen/candidates.jsonl --tasks $(cat configs/tasks_exec.txt) --out results --workers 4 --prune-images
echo "[$(date +%T)] == [2/2] greedy anchors"
.venv/bin/python -m tiebreak.execute --candidates results/gen/greedy.jsonl --tasks $(cat configs/tasks_exec.txt) --out results --workers 4 --prune-images
echo "[$(date +%T)] == all grading done"
