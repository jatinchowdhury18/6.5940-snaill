"""Train one SAME-S task candidate with the two-stage recipe

1. Reconstruction: paper loss + pre-emphasised waveform MSE (weight 30) + softnorm, lr 1e-4, batch 4
2. Decoder only (encoder and bottleneck frozen): paper loss + log magnitude L1 + the Stage 1
   adversarial and feature matching losses (weights 0.1 and 1), no waveform MSE, lr 1e-5,
   2 synthetic chirps per batch

The adversarial stage helped the w768 d6 decoders and hurt w256 d4 ones (frame artifacts)
Saves <out>/<name>.pt after stage 1 and <out>/<name>_adv.pt after stage 2, each with the config,
step count and state dict (build with SameSTask().build(config))

python tools/train_same.py --candidate A_L1024_P256 --data-root data/music_8h --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from snaill.tasks.same_s import SameSTask, receptive_field


def candidate(P: int, S: int, C: int, shift: bool = False) -> dict:
    return {"patch_size": P, "stride": S, "chunk_latents": C, "shift": shift, "dec_conv": True, "depth": 6,
            "width": 768, "compression": 32, "variable_stride": True, "dec_mask_noise": 0.01}


# The NAS candidates. Name: latency tier (ms), samples per latent (P S), patch size
CANDIDATES = {
    # About 95 ms (4096 sample buffer)
    "A_L1024_P64": candidate(64, 16, 4),
    "A_L1024_P128": candidate(128, 8, 4),
    "A_L1024_P256": candidate(256, 4, 4),
    "A_L2048_P64": candidate(64, 32, 2),
    "A_L2048_P128": candidate(128, 16, 2),
    "A_L2048_P256": candidate(256, 8, 2),
    "A_L4096_P128": candidate(128, 32, 1),
    "A_L4096_P256": candidate(256, 16, 1),
    # About 50 ms (2048 sample buffer), and 64 ms with the shift (1024 sample buffer)
    "B48_L1024_P64": candidate(64, 16, 2),
    "B48_L1024_P256": candidate(256, 4, 2),
    "B60s_L512_P256": candidate(256, 2, 2, shift=True),
    # About 25 to 30 ms (1024 sample buffer)
    "C25_L1024_P64": candidate(64, 16, 1),
    "C25_L1024_P256": candidate(256, 4, 1),
    "C25_L512_P256": candidate(256, 2, 2),
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--candidate", choices=sorted(CANDIDATES))
    p.add_argument("--config", type=json.loads, help="config as JSON, instead of --candidate")
    p.add_argument("--name", help="output name (default: the candidate's)")
    p.add_argument("--data-root", required=True)
    p.add_argument("--steps", type=int, default=30000, help="reconstruction steps")
    p.add_argument("--adv-steps", type=int, default=10000, help="decoder-only adversarial steps (0: skip)")
    p.add_argument("--eval-every", type=int, default=2500)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="runs/train_same")
    args = p.parse_args()

    config = args.config or CANDIDATES[args.candidate]
    name = args.name or args.candidate
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    past, future = receptive_field(config)
    print(f"{name}: {config}\nlatency bound {future} samples ({1000 * future / 44100:.1f} ms)", flush=True)

    def stage(task: SameSTask, model: torch.nn.Module, steps: int, path: Path) -> None:
        budgets = list(range(args.eval_every, steps, args.eval_every)) + [steps]
        def on_budget(step: int, m: torch.nn.Module) -> None:
            torch.save({"config": config, "steps": step, "state_dict": m.state_dict()}, path)
        for r in task.train_eval_multi(model, config, budgets, args.seed, args.device, on_budget):
            print(f"{path.stem} {r['budget']:6d}  nmse {r['nmse_db']:5.1f} dB  frame depth {r['frame_depth_db']:5.1f} dB"
                  f"  hf ratio {r['hf_ratio']:.3f}  ({r['train_seconds']:.0f} s)", flush=True)

    task = SameSTask(data_root=args.data_root, batch_size=args.batch)
    model = task.build(config).to(args.device)
    stage(task, model, args.steps, out / f"{name}.pt")
    if args.adv_steps > 0:
        adv = SameSTask(data_root=args.data_root, batch_size=args.batch, lr=1e-5, wave_weight=0.0, adv_weight=0.1,
                        fm_weight=1.0, logmag_weight=1.0, freeze_encoder=True, chirps=2)
        stage(adv, model, args.adv_steps, out / f"{name}_adv.pt")


if __name__ == "__main__":
    main()
