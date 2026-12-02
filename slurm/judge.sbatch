#!/usr/bin/env bash
# Judge stage for one 8B judge: start a vLLM server, run Flash-BoN + round-robin selection.
#   sbatch -A <account> slurm/judge.sbatch qwen3-8b     (or llama31-8b)
# Server flags follow Flash-BoN's fbon/servers.py ensure_vllm (bf16, --enforce-eager), so the
# wall-clock numbers are measured in the same serving configuration the paper used.
#SBATCH --job-name=tb-judge
#SBATCH --time=08:00:00
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=tb-judge-%x-%j.out
set -euo pipefail
: "${TB_ROOT:?export TB_ROOT before sbatch}"
source "$TB_ROOT/env.sh"
export PYTHONUNBUFFERED=1   # Slurm writes stdout to a file: unbuffered so progress shows live
# FlashInfer's top-p/top-k sampler JIT-compiles with nvcc, which the cluster GPU nodes do not
# have at /usr/local/cuda/bin (job 24328081 failed on it). vLLM 0.33.0
# (v1/sample/ops/topk_topp_sampler.py) then uses its PyTorch-native top-p/top-k sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0
cd "$TB_REPO"
JUDGE="${1:?judge name: qwen3-8b | llama31-8b}"
CANDS="${2:-$TB_ROOT/results/gen-qwen25coder32b/candidates.jsonl}"
case "$JUDGE" in
  qwen3-8b)   MODEL_PATH="$JUDGE_QWEN";  EXTRA=(--no-think) ;;   # Qwen3 non-thinking mode
  llama31-8b) MODEL_PATH="$JUDGE_LLAMA"; EXTRA=() ;;
  *) echo "unknown judge $JUDGE"; exit 1 ;;
esac
[ -f "$MODEL_PATH/config.json" ] || { echo "model missing at $MODEL_PATH (qwen: bash scripts/cluster_models.sh judge)"; exit 1; }
PORT=$((20000 + SLURM_JOB_ID % 20000))
LOG="$TB_ROOT/logs/vllm-$JUDGE-$SLURM_JOB_ID.log"
echo "== [1/3] $(date +%T) job $SLURM_JOB_ID on $(hostname): judge $JUDGE, candidates $CANDS"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== [2/3] $(date +%T) starting vLLM server (load + warm-up usually 2-6 min; log: $LOG)"
python -m vllm.entrypoints.openai.api_server --model "$MODEL_PATH" --served-model-name judge \
  --dtype bfloat16 --max-model-len 32768 --host 127.0.0.1 --port "$PORT" \
  --gpu-memory-utilization 0.9 --load-format auto --enforce-eager --seed 0 > "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
# up to 90 min: on a busy /scratch, importing vLLM took 15 min (job 24330745) and 27 min (job 24361003);
# loading + warm-up add more. Progress is printed every 30 s, so a slow start is visible.
for i in $(seq 1 1080); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "vLLM exited; tail of $LOG:"; tail -50 "$LOG"; exit 1; }
  # every 30 s: elapsed time and the server's latest log line, so a slow start is visible
  [ $((i % 6)) -eq 0 ] && echo "   waiting for server: $((i * 5))s | $(tail -1 "$LOG" | cut -c1-120)"
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null || { echo "ERROR: server not up after 90 min; tail of $LOG:"; tail -50 "$LOG"; exit 1; }
echo "== [3/3] $(date +%T) server up; running selection (one progress line per task, with ETA)"
python -m tiebreak.select --candidates "$CANDS" --endpoint "http://127.0.0.1:$PORT" \
  --served-model judge --judge-name "$JUDGE" --repeats 3 --out "$TB_ROOT/results/judge" "${EXTRA[@]}"
echo "== done $(date +%T)"
echo "copy back with: scp -r $USER@<cluster-login-host>:$TB_ROOT/results/judge/$JUDGE results/judge/"
