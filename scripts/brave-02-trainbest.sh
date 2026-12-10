#!/bin/bash
# Train a model from a config.gin with BRAVE's `rave train`, e.g. one that brave-01-nas.sh saved in
# runs/SEARCH/checkpoints/NAME/config.gin. Training starts from scratch (step 0), not from the
# search's best.ckpt. The checkpoint with the lowest validation loss is saved in the config's folder
# as best-train.ckpt. Other checkpoints and TensorBoard logs go to rave train's runs/NAME_HASH/.
#
# usage: ./brave-02-trainbest.sh --config CONFIG.gin [rave train options]
#   e.g. ./brave-02-trainbest.sh --config runs/brave-targ5-budg1000-loss8/checkpoints/NAME/config.gin --max_steps 100000
set -euo pipefail
usage() { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-1}"; }
config=""
extra=()
while [ $# -gt 0 ]; do
    case "$1" in
        --config) config="${2:?--config needs a path}"; shift 2 ;;
        --config=*) config="${1#*=}"; shift ;;
        --ckpt|--ckpt=*) echo "error: give the run's config.gin with --config, not a checkpoint" >&2; exit 1 ;;
        -h|--help) usage 0 ;;
        *) extra+=("$1"); shift ;;
    esac
done
[ -n "$config" ] || usage
if [ ! -f "$config" ] || [ "${config##*.}" != "gin" ]; then
    echo "error: $config is not a .gin file" >&2; exit 1
fi
config="$(realpath "$config")"
cd "$(dirname "$0")/.."  # Paths below are relative to the repo root (BRAVE is cloned next to it)

source ../BRAVE/.venv/bin/activate
# `rave train` with its best checkpoint redirected to the config's folder and renamed
CKPT_DIR="$(dirname "$config")" python - --config "$config" \
--db_path ../BRAVE/evaluation/dataset/drumset/data \
--max_steps 500000 \
--save_every 100000 \
--val_every 10000 \
--name snaill-best-500k \
--gpu 0 \
"${extra[@]}" <<'EOF'
import os, sys
import pytorch_lightning as pl
from absl import app

ckpt_dir = os.environ["CKPT_DIR"]
init = pl.callbacks.ModelCheckpoint.__init__

def checkpoint_init(self, *args, **kwargs):
    if kwargs.get("monitor") == "validation":  # rave train's best.ckpt
        kwargs["dirpath"] = ckpt_dir
        kwargs["filename"] = "best-train"
    init(self, *args, **kwargs)

pl.callbacks.ModelCheckpoint.__init__ = checkpoint_init

from scripts import train
sys.argv[0] = train.__name__
app.run(train.main)
EOF
