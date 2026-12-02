#!/usr/bin/env bash
# Judge stage that writes NOTHING to /scratch (for when the group quota is full).
# Same work as slurm/judge.sbatch; only where files go changes:
#   reads  : model weights, candidates.jsonl, code (all on /scratch; reading is allowed)
#   writes : vLLM/torch/triton caches, server log, results -> node-local disk $LOCAL
#            Slurm log + packed results -> $HOME (a few MB to tens of MB, gzip)
# Resumable: on start it restores $HOME/tb-results/<judge>.tgz if present, and every 10 min
# (and at exit, incl. the time limit) it saves the results back there.
#   sbatch -A "$SLURM_ACCOUNT" slurm/judge_local.sbatch qwen3-8b
#SBATCH --job-name=tb-judge-local
#SBATCH --time=08:00:00
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/home/%u/tb-judge-local-%j.out
set -euo pipefail
: "${TB_ROOT:?export TB_ROOT before sbatch}"
source "$TB_ROOT/env.sh"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1   # no .pyc writes into /scratch
export VLLM_USE_FLASHINFER_SAMPLER=0                  # see slurm/judge.sbatch
JUDGE="${1:?judge name: qwen3-8b | llama31-8b}"
CANDS="${2:-$TB_ROOT/results/gen-qwen25coder32b/candidates.jsonl}"
case "$JUDGE" in
  qwen3-8b)   MODEL_PATH="$JUDGE_QWEN";  EXTRA=(--no-think) ;;
  llama31-8b) MODEL_PATH="$JUDGE_LLAMA"; EXTRA=() ;;
  *) echo "unknown judge $JUDGE"; exit 1 ;;
esac
[ -f "$MODEL_PATH/config.json" ] || { echo "ERROR: model missing at $MODEL_PATH"; exit 1; }

# ---- every writable location -> node-local disk ----
LOCAL="${TMPDIR:-/tmp}/tb-$SLURM_JOB_ID"
mkdir -p "$LOCAL"/{cache,tmp,results/judge}
export TMPDIR="$LOCAL/tmp" XDG_CACHE_HOME="$LOCAL/cache" PIP_CACHE_DIR="$LOCAL/cache/pip"
export TRITON_CACHE_DIR="$LOCAL/cache/triton" TRITON_HOME="$LOCAL/cache"
export TORCHINDUCTOR_CACHE_DIR="$LOCAL/cache/inductor" TORCH_HOME="$LOCAL/cache/torch"
export FLASHINFER_WORKSPACE_BASE="$LOCAL/cache" NUMBA_CACHE_DIR="$LOCAL/cache/numba"
export HF_HUB_OFFLINE=1 HF_HOME="$LOCAL/cache/hf"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# reuse the compiled graphs already on /scratch (read-only copy, a few MB)
cp -r "$VLLM_CACHE_ROOT" "$LOCAL/vllm_cache" 2>/dev/null || mkdir -p "$LOCAL/vllm_cache"
export VLLM_CACHE_ROOT="$LOCAL/vllm_cache"

SAVE="$HOME/tb-results"; mkdir -p "$SAVE"
OUTDIR="$LOCAL/results/judge"
save() {  # pack this judge's results into $HOME (small: jsonl compresses ~10x)
  [ -d "$OUTDIR/$JUDGE" ] || return 0
  tar -czf "$SAVE/$JUDGE.tgz.tmp" -C "$OUTDIR" "$JUDGE" && mv -f "$SAVE/$JUDGE.tgz.tmp" "$SAVE/$JUDGE.tgz"
  echo "   $(date +%T) saved results -> $SAVE/$JUDGE.tgz ($(du -h "$SAVE/$JUDGE.tgz" | cut -f1))"
}
if [ -f "$SAVE/$JUDGE.tgz" ]; then
  tar -xzf "$SAVE/$JUDGE.tgz" -C "$OUTDIR"
  echo "== resuming: restored $(wc -l < "$OUTDIR/$JUDGE/selection.jsonl" 2>/dev/null || echo 0) finished units from $SAVE/$JUDGE.tgz"
fi

echo "== [1/3] $(date +%T) job $SLURM_JOB_ID on $(hostname): judge $JUDGE, local dir $LOCAL ($(df -h "$LOCAL" | awk 'NR==2{print $4}') free)"
echo "   home free: $(df -h "$HOME" | awk 'NR==2{print $4}')"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
PORT=$((20000 + SLURM_JOB_ID % 20000))
LOG="$LOCAL/vllm-$JUDGE.log"
echo "== [2/3] $(date +%T) starting vLLM server (first import from /scratch can take 15+ min)"
python -m vllm.entrypoints.openai.api_server --model "$MODEL_PATH" --served-model-name judge \
  --dtype bfloat16 --max-model-len 32768 --host 127.0.0.1 --port "$PORT" \
  --gpu-memory-utilization 0.9 --load-format auto --enforce-eager --seed 0 > "$LOG" 2>&1 &
SERVER=$!
SYNC=""
cleanup() {
  kill $SERVER 2>/dev/null || true
  [ -n "$SYNC" ] && kill $SYNC 2>/dev/null || true
  save
  cp -f "$LOG" "$SAVE/vllm-$JUDGE-$SLURM_JOB_ID.log" 2>/dev/null || true
}
trap cleanup EXIT
trap 'echo "== $(date +%T) got SIGTERM (time limit?), saving"; exit 143' TERM
for i in $(seq 1 1080); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "ERROR: vLLM exited; tail of $LOG:"; tail -50 "$LOG"; exit 1; }
  [ $((i % 6)) -eq 0 ] && echo "   waiting for server: $((i * 5))s | $(tail -1 "$LOG" | cut -c1-120)"
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null || { echo "ERROR: server not up after 90 min"; tail -50 "$LOG"; exit 1; }
( while sleep 600; do save; done ) &   # periodic safety copy to $HOME
SYNC=$!
echo "== [3/3] $(date +%T) server up; running selection (one progress line per task, with ETA)"
cd "$TB_REPO"
python -m tiebreak.select --candidates "$CANDS" --endpoint "http://127.0.0.1:$PORT" \
  --served-model judge --judge-name "$JUDGE" --repeats 3 --out "$OUTDIR" "${EXTRA[@]}"
echo "== done $(date +%T); results in $SAVE/$JUDGE.tgz"
echo "copy to your laptop with: scp $USER@<cluster-login-host>:$SAVE/$JUDGE.tgz ."
