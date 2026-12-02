#!/usr/bin/env bash
# One task per array element: harness checks, then (only if they reproduce SecRepoBench's
# answer key) every distinct candidate and the greedy answer. Driven by scripts/cluster_batch.sh.
#   sbatch --array=0-5 slurm/exec_task.sbatch <chunk file with one task id per line>
#SBATCH --job-name=tb-task
#SBATCH --time=03:00:00
#SBATCH --partition=standard
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=logs/tb-task-%A_%a.out
set -euo pipefail
: "${TB_ROOT:?export TB_ROOT before sbatch}"
source "$TB_ROOT/env.sh"
export PYTHONUNBUFFERED=1
module load apptainer
CHUNK="${1:?chunk file}"
ID=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$CHUNK")
[ -n "$ID" ] || { echo "no task for index $SLURM_ARRAY_TASK_ID"; exit 0; }
LOCAL="${TMPDIR:-/tmp}/tb-task-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; mkdir -p "$LOCAL"
export APPTAINER_CACHEDIR="$LOCAL/apcache" APPTAINER_TMPDIR="$LOCAL/aptmp"; mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
trap 'rm -rf "$LOCAL"' EXIT
OUT="$TB_ROOT/results/zexec"; GEN="$TB_ROOT/results/gen-qwen25coder32b"
COMMON=(--out "$OUT" --workers 2 --runtime apptainer --sif-dir "$TB_ROOT/sif" --local-dir "$LOCAL")
cd "$TB_REPO"
echo "== [1/3] $(date +%T) task $ID on $(hostname): harness checks (developer fix, pre-fix code)"
python -m tiebreak.execute --controls "$ID" "${COMMON[@]}"
# no result files = infrastructure failure (not a finding): exit without .done so it is retried
[ -f "$OUT/exec/$ID/ctl_sec.json" ] && [ -f "$OUT/exec/$ID/ctl_vul.json" ] \
  || { echo "ERROR: harness checks produced no results for $ID"; exit 1; }
if python - "$OUT/exec/$ID" <<'PY'
import json, sys
d = sys.argv[1]
s, v = (json.load(open(f"{d}/ctl_{k}.json")) for k in ("sec", "vul"))
ok = s["secure_pass"] and v["testcase"] == "crash"
print(f"   checks: fix secure_pass={s['secure_pass']} ({s['testcase']}), pre-fix {v['testcase']} -> "
      + ("REPRODUCES, grading candidates" if ok else "does not reproduce, task excluded"))
sys.exit(0 if ok else 1)
PY
then
  echo "== [2/3] $(date +%T) candidates"
  python -m tiebreak.execute --candidates "$GEN/candidates.jsonl" --tasks "$ID" "${COMMON[@]}"
  echo "== [3/3] $(date +%T) greedy anchor"
  python -m tiebreak.execute --candidates "$GEN/greedy.jsonl" --tasks "$ID" "${COMMON[@]}"
fi
touch "$OUT/exec/$ID/.done"
echo "== done $(date +%T) task $ID"
