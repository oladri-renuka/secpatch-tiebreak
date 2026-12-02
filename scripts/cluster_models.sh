#!/usr/bin/env bash
# Download / remove models one at a time: the group quota (250 GB, shared) had only
# ~42 GB free on 2026-11-29, so the generator and the judge are never on disk together.
#   bash scripts/cluster_models.sh gen      # Qwen2.5-Coder-32B-Instruct-AWQ, 19.3 GB (before generate.sbatch)
#   bash scripts/cluster_models.sh rm-gen   # after generation finished and candidates.jsonl is copied
#   bash scripts/cluster_models.sh judge    # Qwen3-8B, 16.4 GB (before judge.sbatch qwen3-8b)
#   bash scripts/cluster_models.sh rm-judge # after the Qwen3-8B judge job finished
#   bash scripts/cluster_models.sh rm-llama # frees 16 GB: Llama-3.1-8B under $VF_ROOT/models
#   bash scripts/cluster_models.sh llama    # restores it, same pinned revision (needs HF token)
# On 2026-11-30 the group had only ~15 GB free after the vLLM install, less than the 19.3 GB
# generator. Llama re-downloads in under a minute at the same revision (identical files), so
# the order is: rm-llama, gen, generate, rm-gen, judge, Qwen judge job, rm-judge, llama,
# Llama judge job. At most one model is on disk at any time.
set -euo pipefail
: "${TB_ROOT:?set TB_ROOT}"
source "$TB_ROOT/env.sh"
unset HF_HUB_OFFLINE   # login node has internet
need_gb() {  # abort if the group quota has less than $1 GB free
  local line used quota
  line=$(scratch_quota 2>/dev/null | awk -v g="$QUOTA_GROUP" '$0 ~ g {print $2, $4}')
  [ -n "$line" ] || { echo "could not read scratch_quota; continuing"; return 0; }
  used=${line% *}; quota=${line#* }
  python - "$used" "$quota" "$1" <<'PY'
import sys
used, quota, need = map(float, sys.argv[1:])
free = quota - used
print(f"group quota: {used:.1f}/{quota:.1f} GB used, {free:.1f} GB free, need {need:.0f} GB")
sys.exit(0 if free > need else 1)
PY
}
dl() {  # repo revision dir need_gb
  need_gb "$4" || { echo "not enough group quota; free space first"; exit 1; }
  python - "$1" "$2" "$TB_ROOT/models/$3" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, rev, dest = sys.argv[1:]
print("model at", snapshot_download(repo, revision=rev, local_dir=dest,
      allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*"]))
PY
  du -sh "$TB_ROOT/models/$3"
}
echo "== $(date +%T) cluster_models.sh $1"
case "${1:?gen | rm-gen | judge | rm-judge | rm-llama | llama}" in
  gen)    dl Qwen/Qwen2.5-Coder-32B-Instruct-AWQ 1ed0a6145da0ce550c628e8e8b678f51e695995d Qwen2.5-Coder-32B-Instruct-AWQ 22 ;;
  rm-gen) rm -rf "$TB_ROOT/models/Qwen2.5-Coder-32B-Instruct-AWQ" "$TB_ROOT/models/.cache"; echo removed ;;
  judge)  dl Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 Qwen3-8B 19 ;;
  rm-judge) rm -rf "$TB_ROOT/models/Qwen3-8B"; echo removed ;;
  rm-llama) rm -rf "$VF_ROOT/models/Llama-3.1-8B-Instruct"; echo "removed; restore with: $0 llama" ;;
  llama)
    need_gb 18 || { echo "not enough group quota; free space first"; exit 1; }
    python - <<PY
from huggingface_hub import snapshot_download
# exactly the call the faultline-vllm cluster setup script makes, so the files are identical
print("model at", snapshot_download("meta-llama/Llama-3.1-8B-Instruct",
      revision="0e9e39f249a16976918f6564b8830bc894c89659",
      local_dir="$VF_ROOT/models/Llama-3.1-8B-Instruct",
      allow_patterns=["*.json", "*.safetensors", "tokenizer*"], ignore_patterns=["original/*"]))
PY
    du -sh "$VF_ROOT/models/Llama-3.1-8B-Instruct" ;;
  *) echo "usage: $0 gen | rm-gen | judge | rm-judge | rm-llama | llama"; exit 1 ;;
esac
