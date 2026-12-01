"""Random clips from a dataset built by tools/make_dataset.py

The dataset is int16 stereo .npy files plus a manifest.json, read with mmap,
so sampling a clip only reads that clip from disk
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch


class ClipDataset:
    def __init__(self, root: str | Path, split: str, clip_len: int, min_rms_db: float = -50.0) -> None:
        self.root = Path(root).expanduser()
        manifest = json.loads((self.root / "manifest.json").read_text())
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
            self._tracks[i] = np.load(self.root / self.entries[i]["file"], mmap_mode="r")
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
                # Not clip**2: numpy < 2.3 on Python 3.14 squares large local arrays in
                # place (its temporary elision misreads 3.14's borrowed references)
                rms = math.sqrt(float(np.mean(np.square(clip))))
                if 20 * math.log10(max(rms, 1e-10)) >= self.min_rms_db:
                    break
            out[k] = clip
        return torch.from_numpy(out)
