#!/usr/bin/env bash
# LOGIN node (compute nodes have no internet): fetch ARVO task images for the CPU grading job.
#   bash scripts/cluster_pull_image.sh 910 1065 ...      -> $TB_ROOT/sif/arvo_<id>.tgz
# Why a .tgz of a sandbox folder and not a .sif: making a .sif runs mksquashfs, which dies on
# the login node's per-user thread cap ("Failed to create thread"; neither `pull` nor
# `taskset -c 0` avoids it on 2026-12-01). `build --sandbox` needs no mksquashfs and worked
# here before (probe, 570 s). The folder is built on the login node's LOCAL /tmp, packed into
# one gzip file on /scratch (~0.5 GB, one file = cheap on quota), and the local copy deleted.
set -euo pipefail
: "${TB_ROOT:?set TB_ROOT}"
module load apptainer 2>/dev/null || true
command -v apptainer >/dev/null || { echo "no apptainer"; exit 1; }
mkdir -p "$TB_ROOT/sif"
W="/tmp/$USER-arvo"; mkdir -p "$W"
export APPTAINER_CACHEDIR="$W/cache" APPTAINER_TMPDIR="$W/tmp"; mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
echo "[$(date +%T)] login-node /tmp free: $(df -h /tmp | awk 'NR==2{print $4}') (need ~3 GB per image while it is packed)"
n=$#; i=0; failed=0
for id in "$@"; do
  i=$((i + 1)); out="$TB_ROOT/sif/arvo_$id.tgz"
  if [ -s "$out" ]; then echo "[$(date +%T)] $i/$n $id: already have $(du -h --apparent-size "$out" | cut -f1)"; continue; fi
  free=$(scratch_quota 2>/dev/null | awk -v g="$QUOTA_GROUP" '$0 ~ g {print $4 - $2}')
  echo "[$(date +%T)] $i/$n $id: building sandbox from n132/arvo:$id-fix (~5-10 min; group quota free: ${free:-?} GB)"
  if [ -n "$free" ] && awk -v f="$free" 'BEGIN { exit !(f < 3) }'; then
    echo "  less than 3 GB free in the group quota; stopping"; exit 1
  fi
  t0=$(date +%s); sb="$W/arvo_$id"
  if ! apptainer build --force --sandbox "$sb" "docker://n132/arvo:$id-fix" > "$W/build_$id.log" 2>&1; then
    tail -5 "$W/build_$id.log"; rm -rf "$sb"; echo "  FAILED $id"; failed=$((failed + 1)); continue
  fi
  # Docker starts in the image's WORKDIR (/src/<project>; OSS-Fuzz build.sh runs ./configure
  # there) as root with HOME=/root. Apptainer keeps neither, so record WORKDIR from the
  # image config on Docker Hub; the grading job passes it as --pwd.
  python3 - "$id" "$sb/.tb_workdir" <<'PY' || { echo "  FAILED to read WORKDIR for $id"; rm -rf "$sb"; failed=$((failed + 1)); continue; }
import json, sys, urllib.request
tag, dest = sys.argv[1] + "-fix", sys.argv[2]
def get(url, headers={}):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60).read()
tok = json.loads(get("https://auth.docker.io/token?service=registry.docker.io&scope=repository:n132/arvo:pull"))["token"]
auth = {"Authorization": "Bearer " + tok}
m = json.loads(get("https://registry-1.docker.io/v2/n132/arvo/manifests/" + tag, dict(auth, Accept=
    "application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json")))
cfg = json.loads(get("https://registry-1.docker.io/v2/n132/arvo/blobs/" + m["config"]["digest"], auth))["config"]
wd = cfg.get("WorkingDir") or "/"
open(dest, "w").write(wd + "\n")
print("  image WORKDIR:", wd, "| USER:", repr(cfg.get("User") or "root"))
PY
  echo "  sandbox built in $(( $(date +%s) - t0 ))s ($(du -sh --apparent-size "$sb" | cut -f1)); packing"
  tar -C "$W" --warning=no-file-ignored -czf "$out.part" "arvo_$id" && mv "$out.part" "$out"
  rm -rf "$sb" "$APPTAINER_CACHEDIR"/*
  echo "  done in $(( $(date +%s) - t0 ))s -> $out ($(du -h --apparent-size "$out" | cut -f1))"
done
echo "[$(date +%T)] images ready: $(ls "$TB_ROOT/sif"/*.tgz 2>/dev/null | wc -l), total $(du -sh --apparent-size "$TB_ROOT/sif" | cut -f1)"
[ "$failed" -eq 0 ] || { echo "$failed image(s) FAILED"; exit 1; }   # nonzero so `&& sbatch` does not run
