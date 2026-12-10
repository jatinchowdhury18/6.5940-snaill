#!/usr/bin/env bash
# runs the snaill searches and writes their pareto plots to runs/
#
#   ./reproduce.sh quick            toy wavenet search on cpu, no data, a few minutes
#   ./reproduce.sh brave            brave search on the brave drumset (downloads 620 MB)
#   ./reproduce.sh same DATA_ROOT   same-s search, DATA_ROOT built with tools/make_dataset.py (about 5 h)
#
# DEVICE picks the device for brave and same (cuda by default, or mps, or cpu)
# PYTHON picks the interpreter (python3 by default)

set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python3}
DEVICE=${DEVICE:-cuda}
DRUMSET_URL=https://pub-814e66019388451395cf43c0b6f10300.r2.dev/lhnas-drumset-raw-v3.tar.gz

case "${1:-quick}" in
  quick)
    $PYTHON -m snaill.run --task wavenet --device cpu --n-evals 10 --out runs/quick
    ;;
  brave)
    if [ ! -d data/drumset/train ]; then
      mkdir -p data
      curl -L "$DRUMSET_URL" | tar -xz -C data --strip-components=1
    fi
    $PYTHON -m snaill.run --task brave --data-root data/drumset --device "$DEVICE" \
      --budget 1000 --target-ms 10 --target-loss 30 --out runs/brave
    ;;
  same)
    data=${2:?"give the dataset folder, ./reproduce.sh same DATA_ROOT"}
    $PYTHON -m snaill.run --task same_s --data-root "$data" --device "$DEVICE" \
      --task-kwargs '{"compressions": [32], "patch_sizes": [64], "strides": [2, 4, 8], "widths": [128, 256], "budget_stride_exponent": 0.66}' \
      --budget 3000 --n-evals 40 --target-ms 100 --target-loss 4 --out runs/same_s
    $PYTHON -m snaill.plot runs/same_s --max-ms 40 --target-ms 100 --max-loss 4 \
      --title "SAME-S style autoencoders, 32x compression" --out runs/same_s/pareto_40ms.png
    ;;
  *)
    echo "usage ./reproduce.sh quick | brave | same DATA_ROOT" >&2
    exit 1
    ;;
esac
