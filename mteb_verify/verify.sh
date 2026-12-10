#!/usr/bin/env bash
# Verify wiiiktor/chopper-0.31B for embeddings-benchmark/results#870 in one command:
#   1. leak   training data (all 3 stages, from the public dataset) vs the 8 MTEB tasks          -> leak.json, leak.log
#   2. mteb   rerun the 8 tasks with the released model and mteb's reference wrapper, vs #870   -> mteb.log, mteb/summary.json
#
#   bash verify.sh [all | leak | mteb]      (default all)
#   SMOKE=1 bash verify.sh                  ~5 min test: Syntec only, 200 training rows per file
#
# Needs Linux, Python 3.10+, one CUDA GPU (any with >= 8 GB), ~10 GB disk. WORK= sets the working directory.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
STEP=${1:-all}; SMOKE=${SMOKE:-0}; PY=${PY:-python3}
WORK=${WORK:-$PWD/chopper_verify}; mkdir -p "$WORK"; cd "$WORK"
log() { echo "[$(date +%H:%M:%S)] $*"; }

if [ ! -x venv/bin/python ]; then
  log "creating venv"
  PKGS=("torch>=2.4" "transformers>=4.51" safetensors huggingface_hub numpy "mteb==2.27.36" "chopper-rag==0.1.11")
  if command -v uv >/dev/null; then uv venv -q --python "$PY" venv && uv pip install -q --python venv/bin/python "${PKGS[@]}"
  else $PY -m venv venv && venv/bin/pip install -q --upgrade pip && venv/bin/pip install -q "${PKGS[@]}"; fi
fi
P="$WORK/venv/bin/python"

do_leak() {
  X=""; [ "$SMOKE" = 1 ] && X="--tasks SyntecReranking --max-rows 200"
  log "leak check: downloads the training files (pinned commit), CPU only"
  "$P" "$HERE/leak_check.py" leak.json $X | tee leak.log
}
do_mteb() {
  X=""; [ "$SMOKE" = 1 ] && X="--tasks SyntecReranking"
  log "MTEB rerun, released model"
  "$P" "$HERE/mteb_rerun.py" wiiiktor/chopper-0.31B mteb $X | tee mteb.log
}
case "$STEP" in
  leak) do_leak ;; mteb) do_mteb ;; all) do_leak; do_mteb ;;
  *) echo "usage: $0 [all|leak|mteb]"; exit 2 ;;
esac
log "DONE ($STEP) - results in $WORK"
