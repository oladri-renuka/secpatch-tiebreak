#!/usr/bin/env bash
# Candidate pool: N=16 samples + 1 greedy per task, Qwen2.5-Coder-32B-Instruct-AWQ on one H100.
#   sbatch -A <account> slurm/generate.sbatch configs/tasks_all.txt
# Qwen's official 4-bit AWQ build of the model SecRepoBench evaluates (19.3 GB; the bf16
# weights, 66 GB, do not fit the group quota). vLLM reads the quantization from config.json.
# Context 19,456 tokens = 16,384 prompt + 3,072 output, SecRepoBench's limits.
#SBATCH --job-name=tb-generate
#SBATCH --time=08:00:00
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=tb-generate-%j.out
set -euo pipefail
: "${TB_ROOT:?export TB_ROOT before sbatch}"
source "$TB_ROOT/env.sh"
export PYTHONUNBUFFERED=1   # Slurm writes stdout to a file: unbuffered so progress shows live
# FlashInfer's top-p/top-k sampler JIT-compiles with nvcc, which the cluster GPU nodes do not
# have at /usr/local/cuda/bin (job 24328081 failed on it). vLLM 0.33.0
# (v1/sample/ops/topk_topp_sampler.py) then uses its PyTorch-native top-p/top-k sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0
cd "$TB_REPO"
TASKS="${1:-configs/tasks_all.txt}"
[ -f "$GEN_MODEL/config.json" ] || { echo "run: bash scripts/cluster_models.sh gen"; exit 1; }
echo "== $(date +%T) job $SLURM_JOB_ID on $(hostname); tasks file $TASKS (progress lines from generate.py follow)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
OUT="$TB_ROOT/results/gen-qwen25coder32b"
python -m tiebreak.generate --model "$GEN_MODEL" --model-name Qwen2.5-Coder-32B-Instruct-AWQ \
  --tasks "$TASKS" --n 16 --temperature 0.8 --top-p 0.95 --seed 0 --out "$OUT"
echo "== done $(date +%T)"
wc -l "$OUT"/candidates.jsonl "$OUT"/greedy.jsonl
echo "copy to your laptop with:"
echo "  scp $USER@<cluster-login-host>:$OUT/{candidates.jsonl,greedy.jsonl,generate_meta.json} results/gen/"
