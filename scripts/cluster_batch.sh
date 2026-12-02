#!/usr/bin/env bash
# LOGIN node driver: grade many tasks on CPU nodes within a small shared quota.
#   nohup bash scripts/cluster_batch.sh configs/tasks_batch2.txt 6 > batch2.log 2>&1 &
#   tail -f batch2.log          # progress; safe to log out, it keeps going
# Loop: take the next CHUNK tasks not yet done -> fetch their images (login node has internet)
# -> one Slurm array job, one CPU node per task, and wait for it -> delete those images.
# Resumable: tasks with $TB_ROOT/results/zexec/exec/<id>/.done are skipped. Stop: kill the
# driver (and scancel its job); finished tasks stay.
set -uo pipefail
: "${TB_ROOT:?set TB_ROOT}"
LIST="${1:?task list file}"; CHUNK="${2:-6}"
cd "$(dirname "$0")/.."
mkdir -p logs "$TB_ROOT/chunks"
ALL=($(cat "$LIST")); N=${#ALL[@]}; T0=$(date +%s); round=0
while :; do
  todo=(); for id in "${ALL[@]}"; do [ -f "$TB_ROOT/results/zexec/exec/$id/.done" ] || todo+=("$id"); done
  done_n=$((N - ${#todo[@]}))
  el=$(( $(date +%s) - T0 ))
  if [ "$done_n" -gt 0 ] && [ "$round" -gt 0 ]; then eta=$(( el * ${#todo[@]} / (round * CHUNK) )); else eta=0; fi
  echo "[$(date +%T)] tasks done $done_n/$N | elapsed $((el/60)) min | ETA ~$((eta/60)) min"
  [ ${#todo[@]} -eq 0 ] && { echo "ALL DONE"; break; }
  chunk=("${todo[@]:0:$CHUNK}"); round=$((round + 1))
  cf="$TB_ROOT/chunks/chunk_$round.txt"; printf "%s\n" "${chunk[@]}" > "$cf"
  echo "  round $round: ${chunk[*]} -> fetching images"
  bash scripts/cluster_pull_image.sh "${chunk[@]}" || echo "  (some images failed; those tasks will error and be retried next round)"
  echo "  round $round: grading on ${#chunk[@]} CPU nodes (waits for the array job)"
  sbatch --wait -A "$SLURM_ACCOUNT" --array=0-$(( ${#chunk[@]} - 1 )) slurm/exec_task.sbatch "$cf" \
    || echo "  array job reported a failure; see logs/tb-task-*"
  for id in "${chunk[@]}"; do
    rm -f "$TB_ROOT/sif/arvo_$id.tgz"
    if [ ! -f "$TB_ROOT/results/zexec/exec/$id/.done" ]; then
      # a task that fails twice is marked done-with-error instead of looping forever
      if [ -f "$TB_ROOT/chunks/failed_once_$id" ]; then
        mkdir -p "$TB_ROOT/results/zexec/exec/$id"; echo "gave up after 2 attempts" > "$TB_ROOT/results/zexec/exec/$id/.done"
        echo "  $id: failed twice, skipped"
      else touch "$TB_ROOT/chunks/failed_once_$id"; echo "  $id: failed, will retry"; fi
    fi
  done
done
