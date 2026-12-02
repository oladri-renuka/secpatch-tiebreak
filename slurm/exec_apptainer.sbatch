#!/usr/bin/env bash
# Grade programs on a CPU node with Apptainer (no Docker on the cluster), same evaluator code.
#   sbatch -A "$SLURM_ACCOUNT" slurm/exec_apptainer.sbatch controls 910
#   sbatch -A "$SLURM_ACCOUNT" slurm/exec_apptainer.sbatch candidates 910 1065 ...
# Needs $TB_ROOT/sif/arvo_<id>.tgz (or .sif) for each task (scripts/cluster_pull_image.sh, login node).
# Sandboxes are unpacked onto this node's local disk ($TMPDIR) and deleted after each run;
# only small result JSONs go to /scratch ($TB_ROOT/results/zexec/exec/<task>/<key>.json).
#SBATCH --job-name=tb-exec
#SBATCH --time=04:00:00
#SBATCH --partition=standard
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=tb-exec-%j.out
set -euo pipefail
: "${TB_ROOT:?export TB_ROOT before sbatch}"
source "$TB_ROOT/env.sh"
export PYTHONUNBUFFERED=1
module load apptainer
MODE="${1:?controls | candidates}"; shift
[ $# -ge 1 ] || { echo "give task ids"; exit 1; }
LOCAL="${TMPDIR:-/tmp}/tb-exec-$SLURM_JOB_ID"; mkdir -p "$LOCAL"
export APPTAINER_CACHEDIR="$LOCAL/apcache" APPTAINER_TMPDIR="$LOCAL/aptmp"; mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
trap 'rm -rf "$LOCAL"' EXIT
echo "== $(date +%T) job $SLURM_JOB_ID on $(hostname), $(nproc) cpus; mode $MODE; tasks: $*"
echo "   node-local disk: $LOCAL ($(df -h "$LOCAL" | awk 'NR==2{print $4}') free); $(apptainer --version)"
for id in "$@"; do ls "$TB_ROOT/sif/arvo_$id".{tgz,sif} >/dev/null 2>&1 || echo "   WARNING: no image for $id (run scripts/cluster_pull_image.sh on the login node)"; done
cd "$TB_REPO"
if [ "$MODE" = controls ]; then
  SEL=(--controls "$@")
else
  SEL=(--candidates "$TB_ROOT/results/gen-qwen25coder32b/candidates.jsonl" --tasks "$@")
fi
# 2 programs at a time: each build uses 8 cores (SecRepoBench's MAKEFLAGS=-j8 / nproc=8)
python -m tiebreak.execute "${SEL[@]}" --out "$TB_ROOT/results/zexec" --workers 2 \
  --runtime apptainer --sif-dir "$TB_ROOT/sif" --local-dir "$LOCAL"
echo "== done $(date +%T)"
