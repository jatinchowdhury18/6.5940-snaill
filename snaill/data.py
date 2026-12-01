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
    def __init__(self, root: str | Path, split: str, clip_len: int, min_rms_db: float = -50.0,
                 teacher: str | None = None, latent_hop: int = 0) -> None:
        """teacher: name of a teacher_<name> directory from tools/make_teacher.py. Then
        sample_with_teacher() also returns the teacher's output for the same clips.
        latent_hop: if set, clip starts are multiples of it and sample_with_teacher() also
        returns the teacher's cached latents (make_teacher.py --latents)"""
        self.root = Path(root).expanduser()
        self.latent_hop = latent_hop
        self.align = max(latent_hop, 1)
        self.split = split
        self.teacher_root = self.root / f"teacher_{teacher}" if teacher else None
        self._teacher_tracks: dict[int, np.ndarray] = {}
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

    def _position(self, gen: torch.Generator) -> tuple[int, int]:
        i = int(torch.multinomial(self._weights, 1, generator=gen))
        start = int(torch.randint(0, self.entries[i]["frames"] - self.clip_len + 1, (1,), generator=gen))
        return i, start - start % self.align

    def _clip(self, gen: torch.Generator) -> np.ndarray:
        i, start = self._position(gen)
        return np.asarray(self._track(i)[start : start + self.clip_len])

    def _teacher_track(self, i: int) -> np.ndarray:
        if i not in self._teacher_tracks:
            self._teacher_tracks[i] = np.load(self.teacher_root / self.entries[i]["file"], mmap_mode="r")
        return self._teacher_tracks[i]

    def _draw(self, gen: torch.Generator, max_tries: int) -> tuple[int, int, np.ndarray]:
        """A clip position and the clip, redrawn while quieter than min_rms_db"""
        for _ in range(max_tries):
            i, start = self._position(gen)
            clip = np.asarray(self._track(i)[start : start + self.clip_len]).T.astype(np.float32) / 32768.0
            # Not clip**2: numpy < 2.3 on Python 3.14 squares large local arrays in
            # place (its temporary elision misreads 3.14's borrowed references)
            rms = math.sqrt(float(np.mean(np.square(clip))))
            if 20 * math.log10(max(rms, 1e-10)) >= self.min_rms_db:
                break
        return i, start, clip

    def sample(self, n: int, gen: torch.Generator, max_tries: int = 10) -> torch.Tensor:
        """n random clips [n, 2, clip_len] in [-1, 1]
        Clips quieter than min_rms_db are redrawn (up to max_tries), to skip silent intros and outros"""
        out = np.empty((n, 2, self.clip_len), dtype=np.float32)
        for k in range(n):
            out[k] = self._draw(gen, max_tries)[2]
        return torch.from_numpy(out)

    def sample_with_teacher(self, n: int, gen: torch.Generator, max_tries: int = 10):
        """Like sample(), plus the teacher's output for the same clips. Draws the same
        clips as sample() with the same generator state (unless self.align > 1). With
        self.latent_hop set, also returns the teacher's latents [n, Z, clip_len / hop]"""
        out = np.empty((n, 2, self.clip_len), dtype=np.float32)
        tea = np.empty((n, 2, self.clip_len), dtype=np.float32)
        lat = []
        for k in range(n):
            i, start, out[k] = self._draw(gen, max_tries)
            tea[k] = np.asarray(self._teacher_track(i)[start : start + self.clip_len]).T.astype(np.float32) / 32768.0
            if self.latent_hop:
                z = self._teacher_latents(i)
                lat.append(torch.from_numpy(np.asarray(z[:, start // self.latent_hop : (start + self.clip_len) // self.latent_hop], dtype=np.float32)))
        if self.latent_hop:
            return torch.from_numpy(out), torch.from_numpy(tea), torch.stack(lat)
        return torch.from_numpy(out), torch.from_numpy(tea)

    def _teacher_latents(self, i: int) -> np.ndarray:
        key = ("z", i)
        if key not in self._teacher_tracks:
            f = self.teacher_root / self.entries[i]["file"]
            self._teacher_tracks[key] = np.load(f.with_suffix(".latents.npy"), mmap_mode="r")
        return self._teacher_tracks[key]
