"""Random clips from an audio dataset, read with mmap so sampling a clip only reads that clip

Two layouts:
 - Built by tools/make_dataset.py: int16 stereo .npy files plus a manifest.json
 - A folder of 16 bit PCM WAV files in root/train (e.g. BRAVE/evaluation/dataset/drumset).
   It has no validation split, so a fixed VAL_FRACTION of the files (picked by a hash of the
   file name) is held out as "val" and the rest is "train"
Mono audio is duplicated to both channels, so every clip is stereo
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch


VAL_FRACTION = 0.1  # WAV folders: share of the files held out as "val"


def wav_info(path: Path) -> tuple[int, int, int, int]:
    """(sample_rate, channels, frames, data offset) of a 16 bit PCM WAV file"""
    with path.open("rb") as f:
        riff = f.read(12)
        if riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
            raise ValueError(f"{path} is not a WAV file")
        fmt = None
        while True:
            header = f.read(8)
            if len(header) < 8:
                raise ValueError(f"{path} has no data chunk")
            cid, size = header[:4], struct.unpack("<I", header[4:])[0]
            if cid == b"fmt ":
                fmt = struct.unpack("<HHIIHH", f.read(16))
                f.seek(size - 16 + (size & 1), 1)
            elif cid == b"data":
                offset = f.tell()
                break
            else:
                f.seek(size + (size & 1), 1)
    if fmt is None:
        raise ValueError(f"{path} has no fmt chunk")
    audio_format, channels, sample_rate, _, _, bits = fmt
    if audio_format not in (1, 0xFFFE) or bits != 16:
        raise ValueError(f"{path}: only 16 bit PCM WAV is supported (format {audio_format}, {bits} bit)")
    return sample_rate, channels, size // (2 * channels), offset


def wav_memmap(path: Path) -> np.ndarray:
    """16 bit PCM WAV as a read only memmap [frames, channels]"""
    _, channels, frames, offset = wav_info(path)
    return np.memmap(path, dtype="<i2", mode="r", offset=offset, shape=(frames, channels))


def wav_manifest(root: Path) -> dict:
    """manifest.json equivalent for a folder of WAV files in root/train"""
    files = sorted((root / "train").glob("*.wav"))
    if not files:
        raise ValueError(f"{root} has neither a manifest.json nor WAV files in {root / 'train'}")
    splits: dict[str, list] = {"train": [], "val": []}
    rates = set()
    for f in files:
        sample_rate, _, frames, _ = wav_info(f)
        rates.add(sample_rate)
        # Fixed split: the same files are held out on every run and machine
        h = int(hashlib.sha1(f.name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        split = "val" if h < VAL_FRACTION else "train"
        splits[split].append({"file": str(f.relative_to(root)), "frames": frames})
    if len(rates) != 1:
        raise ValueError(f"{root}: WAV files have different sample rates {sorted(rates)}")
    return {"sample_rate": rates.pop(), "splits": splits, "format": "wav"}


class ClipDataset:
    def __init__(self, root: str | Path, split: str, clip_len: int, min_rms_db: float = -50.0) -> None:
        self.root = Path(root).expanduser()
        if (self.root / "manifest.json").exists():
            manifest = json.loads((self.root / "manifest.json").read_text())
        else:
            manifest = wav_manifest(self.root)
        self.is_wav = manifest.get("format") == "wav"
        self.sample_rate = manifest["sample_rate"]
        self.clip_len = clip_len
        self.min_rms_db = min_rms_db
        # Tracks shorter than a clip can't be sampled
        self.entries = [e for e in manifest["splits"][split] if e["frames"] >= clip_len]
        if not self.entries:
            raise ValueError(f"no tracks in split {split!r} hold a clip of {clip_len} samples")
        self._tracks: list[np.ndarray | None] = [None] * len(self.entries)
        # Pick tracks in proportion to the number of clip start positions, so every
        # position in the split is equally likely
        starts = torch.tensor([e["frames"] - clip_len + 1 for e in self.entries], dtype=torch.float64)
        self._weights = starts / starts.sum()

    @property
    def hours(self) -> float:
        return sum(e["frames"] for e in self.entries) / self.sample_rate / 3600

    def _track(self, i: int) -> np.ndarray:
        if self._tracks[i] is None:
            path = self.root / self.entries[i]["file"]
            self._tracks[i] = wav_memmap(path) if self.is_wav else np.load(path, mmap_mode="r")
        return self._tracks[i]

    def _clip(self, gen: torch.Generator) -> np.ndarray:
        i = int(torch.multinomial(self._weights, 1, generator=gen))
        start = int(torch.randint(0, self.entries[i]["frames"] - self.clip_len + 1, (1,), generator=gen))
        return np.asarray(self._track(i)[start : start + self.clip_len])

    def sample(self, n: int, gen: torch.Generator, max_tries: int = 10) -> torch.Tensor:
        """n random clips [n, 2, clip_len] in [-1, 1]
        Clips quieter than min_rms_db are redrawn (up to max_tries), to skip silent intros and outros"""
        out = np.empty((n, 2, self.clip_len), dtype=np.float32)
        for k in range(n):
            for _ in range(max_tries):
                clip = self._clip(gen).T.astype(np.float32) / 32768.0
                # Not clip**2: numpy < 2.3 on Python 3.14 squares big arrays in place (temporary elision bug)
                rms = math.sqrt(float(np.mean(np.square(clip))))
                if 20 * math.log10(max(rms, 1e-10)) >= self.min_rms_db:
                    break
            out[k] = clip  # A mono clip [1, clip_len] broadcasts to both channels
        return torch.from_numpy(out)
