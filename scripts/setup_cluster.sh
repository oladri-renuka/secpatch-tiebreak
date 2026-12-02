#!/usr/bin/env bash
# One-time setup on a cluster LOGIN node (compute nodes have no internet).
#
#   export VF_ROOT=$PROJECT_SCRATCH/$USER/vfault      # existing vLLM install
#   export TB_ROOT=$PROJECT_SCRATCH/$USER/tiebreak    # this study
#   bash scripts/setup_cluster.sh 2>&1 | tee setup.log
#
# Reuses the vLLM 0.33.0 environment that the faultline-vllm cluster setup script built under
# $VF_ROOT (standalone CPython 3.12, the source-built llguidance wheel, all caches on scratch).
# Llama-3.1-8B-Instruct @0e9e39f2 is already downloaded there. This script adds:
#   * this package, installed editable into that venv (its deps are numpy, requests and
#     alive-progress, which do not touch vLLM's pins)
#   * SecRepoBench @759cb303 and flash-bon @7d80d27c (scripts/fetch_third_party.sh)
# Models are NOT downloaded here: the shared group quota is too small to hold them together.
# scripts/cluster_models.sh fetches the generator (Qwen2.5-Coder-32B-Instruct-AWQ, 19.3 GB),
# removes it after generation, then fetches the judge (Qwen3-8B, 16.4 GB).
set -euo pipefail
: "${VF_ROOT:?set VF_ROOT to the faultline-vllm install (it holds the vLLM 0.33.0 venv)}"
: "${TB_ROOT:?set TB_ROOT to a directory on scratch for this study}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$VF_ROOT/env.sh" ] || { echo "no $VF_ROOT/env.sh: run the faultline-vllm cluster setup script first"; exit 1; }
case "$TB_ROOT" in "$HOME"/*|"$HOME") echo "TB_ROOT is under \$HOME (small quota)"; exit 1;; esac
mkdir -p "$TB_ROOT"/{models,results,logs}
# shellcheck disable=SC1091
source "$VF_ROOT/env.sh"
unset HF_HUB_OFFLINE   # downloads happen here, on the login node
python -c "import vllm; assert vllm.__version__ == '0.33.0', vllm.__version__; print('vllm', vllm.__version__)"

echo "== [1/4] this package + upstream checkouts"
pip install -e "$REPO[dev]"
bash "$REPO/scripts/fetch_third_party.sh"

echo "== [2/4] models: downloaded one at a time by scripts/cluster_models.sh (group quota)"
[ -d "$VF_ROOT/models/Llama-3.1-8B-Instruct" ] || { echo "Llama-3.1-8B-Instruct missing under $VF_ROOT/models"; exit 1; }

echo "== [3/4] tests"
(cd "$REPO" && python -m pytest -q)

echo "== [4/4] writing $TB_ROOT/env.sh"
cat > "$TB_ROOT/env.sh" <<EOF2
source "$VF_ROOT/env.sh"
export TB_ROOT="$TB_ROOT" TB_REPO="$REPO"
export GEN_MODEL="$TB_ROOT/models/Qwen2.5-Coder-32B-Instruct-AWQ"
export JUDGE_QWEN="$TB_ROOT/models/Qwen3-8B"
export JUDGE_LLAMA="$VF_ROOT/models/Llama-3.1-8B-Instruct"
EOF2
scratch_quota 2>/dev/null | grep -E "Group|${QUOTA_GROUP:-Group}" || true
echo "setup done; jobs source $TB_ROOT/env.sh"
