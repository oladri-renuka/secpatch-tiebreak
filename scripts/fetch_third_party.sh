#!/usr/bin/env bash
# Clone the two upstream repositories this study depends on, at the exact commits it was
# built and tested against. Both are MIT-licensed.
#   SecRepoBench: task data (descriptions/), BM25 context, ground-truth unit-test answer key
#                 (report.json.gz), and the evaluator whose docker commands and output parsers
#                 we call unchanged (tools/evaler.py, assets/projects.py).
#   flash-bon:    fbon/ranking.py, the reference implementation our selection port is tested
#                 against (tests/test_flashbon_equivalence.py).
set -euo pipefail
DEST="${1:-$(cd "$(dirname "$0")/.." && pwd)/third_party}"
mkdir -p "$DEST"
fetch() {  # name url commit
  local d="$DEST/$1"
  echo "  $(date +%T) $1: clone/checkout $3 (SecRepoBench ~270 MB + ~9k files: a few min on /scratch; flash-bon ~1 MB)"
  if [ ! -d "$d/.git" ]; then git clone --progress "$2" "$d"; fi
  git -C "$d" fetch -q origin "$3" 2>/dev/null || git -C "$d" fetch -q origin
  git -C "$d" checkout -q "$3"
  echo "$1 @ $(git -C "$d" rev-parse HEAD)"
}
fetch SecRepoBench https://github.com/ai-sec-lab/SecRepoBench.git 759cb3031565cb34fc3d31473b3e6e4c587feb87
fetch flash-bon    https://github.com/flash-bon/flash-bon.git    7d80d27c62a5d83627b88a190d3e436945cf823c
# report.json is SecRepoBench's answer key (unit tests the reference secure code passes).
[ -f "$DEST/SecRepoBench/report.json" ] || gunzip -k "$DEST/SecRepoBench/report.json.gz"
