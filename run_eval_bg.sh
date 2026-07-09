#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
nohup .venv/bin/python scripts/evaluate.py --configs configs/eval/small_chunks_k5.yaml > eval_results/small_chunks_k5.log 2>&1 &
disown
echo "started pid $!"
