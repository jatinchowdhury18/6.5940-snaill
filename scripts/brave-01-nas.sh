#!/bin/bash
# BRAVE search with a 5 ms target, on the drumset from the BRAVE repo next to this one.
# Feasible candidates are saved to runs/brave-targ5-budg1000-loss8/checkpoints/ (see brave-02-trainbest.sh)
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m snaill.run --task brave --data-root ../BRAVE/evaluation/dataset/drumset --device cuda \
    --target-ms 5 --budget 1000 --target-loss 8 --out runs/brave-targ5-budg1000-loss8
