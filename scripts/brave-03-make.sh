#!/bin/bash
# Export a checkpoint of a brave-02-trainbest.sh run as plugin models, next to the checkpoint and
# with its name (checkpoints/best.ckpt -> checkpoints/best.ts, checkpoints/best.h5):
#   --ts  streaming TorchScript model for IRCAM's RAVE VST (also nn~ for Max / PureData), by `rave export`
#   --h5  BRAVE plugin model for Minifusion, by BRAVE/scripts/export_brave_plugin.py
#
# usage: ./brave-03-make.sh --ckpt CHECKPOINT [--config CONFIG.gin] [--ts] [--h5] [rave export options]
#   --ckpt  a .ckpt, e.g. runs/brave-.../checkpoints/NAME/best-train.ckpt or ../BRAVE/configs/best-train.ckpt
#   --config  the model's gin config; default: config.gin in the checkpoint's folder (or its
#             parent or grandparent), else the only .gin file in the checkpoint's folder
#   --ts / --h5  formats to export, either or both (neither: --ts)
#   other options go to rave export (--ts), e.g. --sr 48000 to resample for a 48 kHz host
set -euo pipefail

usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-1}"; }

ckpt=""
config=""
ts=0 h5=0
extra=()
while [ $# -gt 0 ]; do
    case "$1" in
        --ckpt) ckpt="${2:?--ckpt needs a path}"; shift 2 ;;
        --ckpt=*) ckpt="${1#*=}"; shift ;;
        --config) config="${2:?--config needs a path}"; shift 2 ;;
        --config=*) config="${1#*=}"; shift ;;
        --ts) ts=1; shift ;;
        --h5) h5=1; shift ;;
        -h|--help) usage 0 ;;
        *) extra+=("$1"); shift ;;
    esac
done
[ -n "$ckpt" ] || usage
[ $ts = 1 ] || [ $h5 = 1 ] || ts=1
if [ $ts = 0 ] && [ ${#extra[@]} -gt 0 ]; then
    echo "error: ${extra[*]}: options for rave export need --ts" >&2
    exit 1
fi

ckpt="$(realpath "$ckpt")"
if [ ! -f "$ckpt" ] || [ "${ckpt##*.}" != "ckpt" ]; then
    echo "error: $ckpt is not a .ckpt file" >&2
    exit 1
fi
dir="$(dirname "$ckpt")"
if [ -z "$config" ]; then
    for c in "$dir/config.gin" "$dir/../config.gin" "$dir/../../config.gin"; do
        if [ -f "$c" ]; then config="$c"; break; fi
    done
fi
if [ -z "$config" ]; then
    gins=("$dir"/*.gin)
    if [ ${#gins[@]} = 1 ] && [ -f "${gins[0]}" ]; then
        config="${gins[0]}"
    else
        echo "error: no config.gin found for $ckpt: give it with --config" >&2
        exit 1
    fi
fi
if [ ! -f "$config" ] || [ "${config##*.}" != "gin" ]; then
    echo "error: $config is not a .gin file" >&2
    exit 1
fi
config="$(realpath "$config")"
echo "config: $config"
here="$(cd "$(dirname "$0")" && pwd)"
brave="$here/../../BRAVE"  # Cloned next to this repo

# Both exporters read the config as config.gin next to the checkpoint: stage them in a temporary folder
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/run" "$tmp/out"
ln -s "$ckpt" "$tmp/run/model.ckpt"
cp "$config" "$tmp/run/config.gin"

if [ $ts = 1 ]; then
    # rave export names its file NAME_streaming.ts in --output: export to a temporary folder, then move
    "$brave/.venv/bin/rave" export --run "$tmp/run/model.ckpt" --streaming --output "$tmp/out" --name model "${extra[@]}"
    mv "$tmp/out/model_streaming.ts" "${ckpt%.ckpt}.ts"
    echo "wrote ${ckpt%.ckpt}.ts"
fi

if [ $h5 = 1 ]; then
    "$brave/.venv/bin/python" "$brave/scripts/export_brave_plugin.py" --model "$tmp/run/model.ckpt" --output_path "${ckpt%.ckpt}.h5"
    echo "wrote ${ckpt%.ckpt}.h5"
fi
