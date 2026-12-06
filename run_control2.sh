#!/usr/bin/env bash
# Camera-ready: C3, C5, C4, C7 for Gemma-4-E4B and Qwen3-14B (reviewer 3), one server session per model.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
LMS=~/.lmstudio/bin/lms
run_set () {
  $LMS unload --all || true
  $LMS load "$1" --context-length 32768 -y
  $PY src/07_generate.py "$2"
  $PY src/08_evaluate.py "$2"
}
run_set google/gemma-4-e4b control2_gemma
run_set qwen/qwen3-14b     control2_qwen14b
echo "ALL CONTROL2 RUNS DONE"
