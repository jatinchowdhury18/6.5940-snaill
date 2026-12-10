"""Export a BraveModel as a checkpoint that `rave train --ckpt` (BRAVE/, RAVE/) can resume

Writes into one folder:
 - config.gin: the BRAVE gin config (BRAVE/configs/brave.gin) with this model's values
 - best.ckpt: a pytorch lightning 1.9 checkpoint of rave.RAVE, in the layout `rave train` saves:
   the weights (renamed to RAVE's module names, weight norm as weight_g / weight_v), the buffers
   RAVE keeps (PQMF filters, STFT windows, latent PCA), the Adam states, the LinearLR schedule
   and the step counters, all set as if RAVE had trained the model for the search's budget steps

rave.core.search_for_config finds config.gin next to the checkpoint, so continue training with
    rave train --ckpt DIR/best.ckpt --db_path DATASET --name NAME [--max_steps N]
(with --ckpt, the config comes from the checkpoint's folder and --config is ignored)

This module only needs torch: it writes the files without importing rave, gin or lightning.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from .brave_model import (
    BraveConfig,
    BraveModel,
    MultiScaleDiscriminator,
    VariationalEncoder,
    get_prototype,
    get_qmf_bank,
    _center_pad_next_pow_2,
)

# BRAVE/configs/*.gin: phase 1 lasts 1M steps, and the LinearLR decay spans it
DEFAULT_PHASE_1_DURATION = 1_000_000
GEN_LR, DIS_LR, BETAS = 1e-3, 1e-4, (0.5, 0.9)  # rave.RAVE.configure_optimizers
LIGHTNING_VERSION = "1.9.0"  # acids-rave 2.3 pins pytorch_lightning 1.9


@dataclass
class TrainState:
    """What train_eval leaves behind for the export, besides the weights"""
    steps: int  # Training steps taken (RAVE's global_step)
    phase_1_steps: int  # Steps before the discriminator started
    gen_opt: dict  # Adam state_dict over [*encoder.parameters(), *decoder.parameters()]
    discriminator: MultiScaleDiscriminator | None = None  # Only if phase 2 ran
    dis_opt: dict | None = None


# Weights


def _rave_key(key: str) -> str:
    """snaill BraveModel / MultiScaleDiscriminator state_dict key to rave.RAVE's"""
    key = key.replace(".parametrizations.weight.original0", ".weight_g")
    key = key.replace(".parametrizations.weight.original1", ".weight_v")
    # ResidualStack.blocks[k][j] (ResidualLayer.net) to
    # ResidualStack.net.branches[k].net[j] (ResidualBlock.net[j].net.aligned.branches[0])
    key = re.sub(r"\.blocks\.(\d+)\.(\d+)\.net\.", r".net.branches.\1.net.\2.net.aligned.branches.0.", key)
    key = key.replace("decoder.wave_gen.", "decoder.synth.branches.0.")
    key = key.replace("decoder.loud_gen.", "decoder.synth.branches.1.")
    key = key.replace("pqmf.hkf", "pqmf.forward_conv.weight")
    key = key.replace("pqmf.hki", "pqmf.inverse_conv.weight")
    return key


def _stft_windows(prefix: str, scales) -> dict[str, torch.Tensor]:
    # torchaudio Spectrogram: periodic Hann window of win_length = n_fft
    return {f"{prefix}.multiscale_stft.stfts.{i}.window": torch.hann_window(s) for i, s in enumerate(scales)}


def rave_state_dict(
    model: BraveModel,
    discriminator: MultiScaleDiscriminator,
    latent_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    stft_scales=(2048, 1024, 512, 256, 128),
) -> dict[str, torch.Tensor]:
    """state_dict of the rave.RAVE that the config.gin of export() builds
    latent_stats: (latent_pca, latent_mean, fidelity), as RAVE.validation_epoch_end computes them"""
    cfg = model.cfg
    L = cfg.latent_size
    pca, mean, fidelity = latent_stats or (torch.eye(L), torch.zeros(L), torch.zeros(L))
    sd: dict[str, torch.Tensor] = {
        "latent_pca": pca,
        "latent_mean": mean,
        "fidelity": fidelity,
        # Zero: RAVE measures it at its first validation (rave.core.get_rave_receptive_field)
        "receptive_field": torch.zeros(2, dtype=torch.long),
    }
    # rave.pqmf.PQMF keeps the prototype and the padded filter bank as buffers too
    h = torch.from_numpy(get_prototype(cfg.pqmf_attenuation, cfg.n_band)).float()
    sd["pqmf.hk"] = _center_pad_next_pow_2(get_qmf_bank(h, cfg.n_band))
    sd["pqmf.h"] = h
    for k, v in model.state_dict().items():
        sd[_rave_key(k)] = v
    sd["encoder.warmed_up"] = torch.tensor(0)
    sd["decoder.warmed_up"] = torch.tensor(0)
    for k, v in discriminator.state_dict().items():
        sd[_rave_key("discriminator." + k)] = v
    sd.update(_stft_windows("audio_distance", stft_scales))
    sd.update(_stft_windows("multiband_audio_distance", stft_scales))
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


@torch.no_grad()
def latent_statistics(model: BraveModel, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """latent_pca, latent_mean, fidelity from the latent means of clips x [B, 1, T]
    (RAVE.validation_epoch_end, with sklearn's PCA done by SVD)"""
    was_training = model.training
    model.eval()
    z, _ = model.encode(x)
    model.train(was_training)
    z = VariationalEncoder.mean(z).transpose(1, 2).reshape(-1, model.cfg.latent_size).double().cpu()
    mean = z.mean(0)
    _, s, vh = torch.linalg.svd(z - mean, full_matrices=False)
    # sklearn's svd_flip: the largest entry of each component is positive
    signs = torch.sign(vh.gather(1, vh.abs().argmax(1, keepdim=True)))
    vh = vh * torch.where(signs == 0, 1.0, signs)
    var = s**2
    fidelity = torch.cumsum(var / var.sum(), 0)
    return vh.float(), mean.float(), fidelity.float()


# Optimizers, schedule, trainer state


def _linear_lr(step: int, total: int, start: float = 1.0, end: float = 0.1) -> float:
    """torch LinearLR factor after `step` scheduler steps"""
    return start + (end - start) * min(step, total) / total


def _adam_state(state: dict | None, n_params: int, lr: float, initial_lr: float) -> dict:
    """Adam state_dict over n_params, from snaill's (same parameter order) or fresh"""
    if state is None:
        state = {"state": {}, "param_groups": [{"params": list(range(n_params))}]}
    (group,) = state["param_groups"]
    if len(group["params"]) != n_params:
        raise ValueError(f"optimizer has {len(group['params'])} params, RAVE expects {n_params}")
    group = {
        **group,
        "lr": lr,
        "betas": group.get("betas", BETAS),
        "eps": group.get("eps", 1e-8),
        "weight_decay": group.get("weight_decay", 0),
        "amsgrad": group.get("amsgrad", False),
        "maximize": group.get("maximize", False),
        "foreach": group.get("foreach"),
        "capturable": group.get("capturable", False),
        "differentiable": group.get("differentiable", False),
        "fused": group.get("fused"),
        "initial_lr": initial_lr,
    }
    tensors = {i: {k: v.detach().cpu().clone() if torch.is_tensor(v) else v for k, v in s.items()}
               for i, s in state["state"].items()}
    return {"state": tensors, "param_groups": [group]}


def _progress(n: int, *fields: str) -> dict:
    return {"total": {f: n for f in fields}, "current": {f: n for f in fields}}


def _loops(steps: int) -> dict:
    """Trainer loop state after `steps` manual optimization steps in epoch 0, saved at the end of
    the epoch (the layout of a `rave train` checkpoint). Resuming starts epoch 1 at global_step = steps"""
    batch = ("ready", "started", "processed", "completed")
    empty_eval = {
        "state_dict": {},
        "dataloader_progress": _progress(0, "ready", "completed"),
        "epoch_loop.state_dict": {},
        "epoch_loop.batch_progress": {**_progress(0, *batch), "is_last_batch": False},
    }
    fit = {
        "state_dict": {},
        "epoch_loop.state_dict": {"_batches_that_stepped": steps},
        "epoch_loop.batch_progress": {**_progress(steps, *batch), "is_last_batch": True},
        "epoch_loop.scheduler_progress": _progress(0, "ready", "completed"),
        "epoch_loop.batch_loop.state_dict": {},
        "epoch_loop.batch_loop.optimizer_loop.state_dict": {},
        "epoch_loop.batch_loop.optimizer_loop.optim_progress": {
            "optimizer": {
                "step": _progress(0, "ready", "completed"),
                "zero_grad": _progress(0, "ready", "started", "completed"),
            },
            "optimizer_position": 0,
        },
        "epoch_loop.batch_loop.manual_loop.state_dict": {},
        "epoch_loop.batch_loop.manual_loop.optim_step_progress": _progress(steps, "ready", "completed"),
        "epoch_loop.val_loop.state_dict": {},
        "epoch_loop.val_loop.dataloader_progress": _progress(0, "ready", "completed"),
        "epoch_loop.val_loop.epoch_loop.state_dict": {},
        "epoch_loop.val_loop.epoch_loop.batch_progress": {**_progress(0, *batch), "is_last_batch": False},
        "epoch_progress": {"total": {"ready": 1, "started": 1, "processed": 0, "completed": 0},
                           "current": {"ready": 1, "started": 1, "processed": 0, "completed": 0}},
    }
    return {"fit_loop": fit, "validate_loop": empty_eval, "test_loop": empty_eval, "predict_loop": empty_eval}


def lightning_checkpoint(
    model: BraveModel,
    train_state: TrainState,
    latent_stats=None,
    phase_1_duration: int = DEFAULT_PHASE_1_DURATION,
) -> dict:
    disc = train_state.discriminator or MultiScaleDiscriminator(model.cfg.capacity)
    steps = train_state.steps
    n_gen = sum(1 for m in (model.encoder, model.decoder) for _ in m.parameters())
    n_dis = sum(1 for _ in disc.parameters())
    lr = GEN_LR * _linear_lr(steps, phase_1_duration)
    scheduler = {
        "start_factor": 1.0, "end_factor": 0.1, "total_iters": phase_1_duration,
        "base_lrs": [GEN_LR], "last_epoch": steps, "_step_count": steps + 1,
        "_is_initial": False, "_get_lr_called_within_step": False, "_last_lr": [lr],
    }
    counters = {"training_steps": steps}
    return {
        "epoch": 0,
        "global_step": steps,
        "pytorch-lightning_version": LIGHTNING_VERSION,
        "state_dict": rave_state_dict(model, disc, latent_stats),
        "loops": _loops(steps),
        "callbacks": {"WarmupCallback": dict(counters), "QuantizeCallback": dict(counters),
                      "BetaWarmupCallback": dict(counters)},
        "optimizer_states": [
            _adam_state(train_state.gen_opt, n_gen, lr, GEN_LR),
            _adam_state(train_state.dis_opt, n_dis, DIS_LR, DIS_LR),
        ],
        "lr_schedulers": [scheduler],
    }


# Gin config


def gin_config(cfg: BraveConfig, phase_1_duration: int = DEFAULT_PHASE_1_DURATION) -> str:
    """BRAVE/configs/brave.gin with this model's values (the same settings brave_model.py fixes)"""
    dilations = ", ".join(f"[{d}, 1]" for d in cfg.dilations)
    return f"""# Exported by snaill (6.5940-snaill/snaill/tasks/brave_export.py)
# Based on BRAVE/configs/brave.gin
from __gin__ import dynamic_registration

import rave
from rave import pqmf
from rave import core
from rave import blocks
from rave import discriminator
from rave import dataset

import cached_conv as cc
import torch

cc.get_padding.mode = 'causal'

SAMPLING_RATE = {cfg.sample_rate}
CAPACITY = {cfg.capacity}
N_BAND = {cfg.n_band}
LATENT_SIZE = {cfg.latent_size}
RATIOS = {list(cfg.ratios)}
PHASE_1_DURATION = {phase_1_duration}

# CORE CONFIGURATION
core.AudioDistanceV1:
    multiscale_stft = @core.MultiScaleSTFT
    log_epsilon = 1e-7

core.MultiScaleSTFT:
    scales = [2048, 1024, 512, 256, 128]
    sample_rate = %SAMPLING_RATE
    magnitude = True

dataset.split_dataset.max_residual = 1000

# CONVOLUTION CONFIGURATION
cc.Conv1d.bias = False
cc.ConvTranspose1d.bias = False

# PQMF
pqmf.CachedPQMF:
    attenuation = {cfg.pqmf_attenuation:g}
    n_band = %N_BAND

blocks.normalization.mode = 'weight_norm'

# ENCODER
blocks.Encoder:
    data_size = %N_BAND
    capacity = %CAPACITY
    latent_size = %LATENT_SIZE
    ratios = %RATIOS
    sample_norm = False
    repeat_layers = 1

variational/blocks.Encoder.n_out = 2

blocks.VariationalEncoder:
    encoder = @variational/blocks.Encoder

# DECODER
blocks.Generator:
    latent_size = %LATENT_SIZE
    capacity = %CAPACITY
    data_size = %N_BAND
    ratios = %RATIOS
    loud_stride = 1
    use_noise = False

blocks.ResidualStack:
    kernel_sizes = [3]
    dilations_list = [{dilations}]

blocks.NoiseGenerator:
    ratios = [4, 4, 4]
    noise_bands = 5

# DISCRIMINATOR
discriminator.ConvNet:
    in_size = 1
    out_size = 1
    capacity = %CAPACITY
    n_layers = 4
    stride = 4

scales/discriminator.ConvNet:
    conv = @torch.nn.Conv1d
    kernel_size = 15

discriminator.MultiScaleDiscriminator:
    n_discriminators = 3
    convnet = @scales/discriminator.ConvNet

feature_matching/core.mean_difference:
    norm = 'L1'

# MODEL ASSEMBLING
rave.RAVE:
    latent_size = %LATENT_SIZE
    pqmf = @pqmf.CachedPQMF
    sampling_rate = %SAMPLING_RATE
    encoder = @blocks.VariationalEncoder
    decoder = @blocks.Generator
    discriminator = @discriminator.MultiScaleDiscriminator
    phase_1_duration = %PHASE_1_DURATION
    gan_loss = @core.hinge_gan
    valid_signal_crop = False
    feature_matching_fun = @feature_matching/core.mean_difference
    num_skipped_features = 0
    audio_distance = @core.AudioDistanceV1
    multiband_audio_distance = @core.AudioDistanceV1
    weights = {{
        'feature_matching': 10
        }}

rave.BetaWarmupCallback:
    initial_value = .1
    target_value = .1
    warmup_len = 1
"""


def export(model: BraveModel, train_state: TrainState, out_dir: str | Path, latent_clips: torch.Tensor | None = None) -> Path:
    """Write config.gin and best.ckpt into out_dir, return the checkpoint's path
    latent_clips: audio [B, 1, T] for the latent PCA (identity if None)"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # If phase 2 started during the search, keep RAVE in phase 2 when it resumes
    phase_1 = DEFAULT_PHASE_1_DURATION
    if train_state.phase_1_steps < train_state.steps:
        phase_1 = train_state.phase_1_steps
    stats = None
    if latent_clips is not None:
        device = next(model.parameters()).device
        stats = latent_statistics(model, latent_clips.to(device))
    ckpt = lightning_checkpoint(model, train_state, stats, phase_1)
    (out_dir / "config.gin").write_text(gin_config(model.cfg, phase_1))
    path = out_dir / "best.ckpt"
    torch.save(ckpt, path)
    return path
