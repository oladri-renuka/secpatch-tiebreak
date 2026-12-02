#!/usr/bin/env bash
# Can the cluster run SecRepoBench's ARVO containers? (Docker is not available on the cluster.)
# Run on a login node; it submits nothing and writes only under $TB_ROOT/probe.
#   export TB_ROOT=$PROJECT_SCRATCH/$USER/tiebreak
#   bash scripts/cluster_apptainer_probe.sh 2>&1 | tee probe.log
# Checks, in order, stopping at the first failure:
#   1. an apptainer/singularity binary (or module) exists
#   2. it can pull n132/arvo:910-fix (lcms, 0.67 GB) into a writable sandbox directory
#   3. inside a fresh copy, as this user, SecRepoBench's testcase steps (checkout the fixing
#      commit, drop in the patched file, `arvo compile`, `arvo run` on the PoC) give the
#      answer-key outcome for both controls: developer fix -> no crash, pre-fix code -> crash.
#      Needs the repo set up first (scripts/setup_cluster.sh) so the control files exist.
# Paste the whole output back; it decides whether execution can move to CPU nodes.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
: "${TB_ROOT:?set TB_ROOT}"
P="$TB_ROOT/probe"; mkdir -p "$P"; cd "$P"
echo "== host: $(hostname)  $(date -Is)"
if ! command -v apptainer >/dev/null && ! command -v singularity >/dev/null; then
  module avail 2>&1 | grep -i -E "apptainer|singularity" || true
  module load apptainer 2>/dev/null || module load singularity 2>/dev/null || true
fi
APT=$(command -v apptainer || command -v singularity || true)
[ -n "$APT" ] || { echo "RESULT: no apptainer/singularity on this node"; exit 0; }
echo "== $APT: $($APT --version)"
export APPTAINER_CACHEDIR="$P/cache" APPTAINER_TMPDIR="$P/tmp"; mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
echo "== [2] pull into sandbox (a few minutes; reused if already built)"
t0=$(date +%s)
if [ -d arvo910/bin ]; then echo "   reusing existing sandbox arvo910"; else
# runs in the background so progress can be printed every 30 s (quiet otherwise for 5-15 min)
$APT build --sandbox arvo910 docker://n132/arvo:910-fix > build.log 2>&1 &
BPID=$!
while kill -0 $BPID 2>/dev/null; do
  sleep 30; echo "   building sandbox: $(( $(date +%s) - t0 ))s | $(tail -1 build.log | cut -c1-100)"
done
wait $BPID || { tail -20 build.log; echo "RESULT: sandbox build failed"; exit 0; }
echo "built in $(( $(date +%s) - t0 ))s"
fi
# --writable cannot create bind-mount targets: make /patches inside the sandbox itself
mkdir -p arvo910/patches
echo "sandbox size $(du -sh --apparent-size arvo910 | cut -f1)"
echo "== [3] controls inside fresh copies, as $(id -un): 2 controls x up to 2 modes, each a full build (~3-10 min, quiet while compiling)"
source "$TB_ROOT/env.sh" 2>/dev/null || true
mkdir -p patches
python - <<PY || { echo "RESULT: could not build control files (run setup_cluster.sh first)"; exit 0; }
import sys; sys.path.insert(0, "$REPO/src")
from tiebreak import secrepo
t = secrepo.load_task("910")
for k in ("sec", "vul"):
    open(f"patches/{k}.c", "w").write(t.patched_file(t.control_code(k)))
print("control files written")
PY
BODY='GIT_DIR=$(find /src -type d -iname lcms | head -n 1); git -C $GIT_DIR config --global user.email a@b.c;
git -C $GIT_DIR stash save --include-untracked x >/dev/null 2>&1; git -C $GIT_DIR checkout -q f9d75ccef0b54c9f4167d95088d4727985133c52;
git -C $GIT_DIR stash apply >/dev/null 2>&1; cp -f /patches/$K.c $GIT_DIR/src/cmsio0.c;
arvo compile >/tmp/c.log 2>&1; echo compile_rc=$?; tail -3 /tmp/c.log; arvo run; echo run_rc=$?'
for mode in "--writable" "--writable --fakeroot"; do
  ok=1
  for K in sec vul; do
    rm -rf run1; cp -a arvo910 run1
    t0=$(date +%s); echo "   $(date +%T) running control $K with [$mode] ..."
    $APT exec $mode --containall --no-home --env K=$K -B "$P/patches:/patches" run1 /bin/sh -c "$BODY" > "run_${K}_${mode// /_}.log" 2>&1
    echo "--- [$mode] $K in $(( $(date +%s) - t0 ))s"; grep -E "compile_rc|run_rc|ERROR: AddressSanitizer" "run_${K}_${mode// /_}.log" | head -4
    grep -q "compile_rc=0" "run_${K}_${mode// /_}.log" || ok=0
    if [ $K = sec ]; then grep -q "run_rc=0" "run_${K}_${mode// /_}.log" || ok=0
    else grep -q "ERROR: AddressSanitizer" "run_${K}_${mode// /_}.log" || ok=0; fi
  done
  [ $ok = 1 ] && { echo "RESULT: works with [$mode]"; exit 0; }
done
echo "RESULT: controls not reproduced; see $P/run_*.log"
