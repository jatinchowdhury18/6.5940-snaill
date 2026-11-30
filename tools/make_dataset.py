"""Build a small music dataset from a folder of albums (SRC/<album>/<track>)

Splits by album, so tracks from one album never end up in two splits.
Validation and test each hold out --holdout-albums albums. Every split takes one random
track per album in turn until it reaches its share of the hours, to cover as many albums
as possible.

Each track is decoded once (ffmpeg) to int16 stereo at 44.1 kHz, saved as <split>/<id>.npy,
and listed in manifest.json. Load with np.load(path, mmap_mode="r"), shape [frames, 2].

python tools/make_dataset.py --src ~/test_music --out ~/snaill_data/test_music_2h --hours 2
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXTS = {".mp3", ".flac", ".wav", ".aiff", ".aif", ".m4a", ".ogg"}
SAMPLE_RATE = 44100


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def decode(path: Path) -> np.ndarray:
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "2", "-ar", str(SAMPLE_RATE), "-"],
        capture_output=True, check=True,
    )
    return np.frombuffer(out.stdout, dtype=np.int16).reshape(-1, 2)


def take_round_robin(albums: list[str], tracks: dict, hours: float, rng: random.Random) -> list[Path]:
    """One random track per album in turn, until hours is reached"""
    pools = {a: rng.sample(tracks[a], len(tracks[a])) for a in albums}
    picked, total = [], 0.0
    while total < hours * 3600 and any(pools.values()):
        for album in albums:
            if pools[album] and total < hours * 3600:
                path, dur = pools[album].pop()
                picked.append(path)
                total += dur
    return picked


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hours", type=float, default=2.0)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--holdout-albums", type=int, default=4, help="albums held out for each of val and test")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()

    src = args.src.expanduser()
    out = args.out.expanduser()
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already has a manifest.json, pick another --out")

    files = sorted(f for f in src.glob("*/*") if f.suffix.lower() in EXTS)
    with ThreadPoolExecutor(args.jobs) as ex:
        durations = list(ex.map(probe_duration, files))
    tracks: dict[str, list] = {}
    for f, d in zip(files, durations):
        tracks.setdefault(f.parent.name, []).append((f, d))

    rng = random.Random(args.seed)
    albums = sorted(tracks)
    rng.shuffle(albums)
    # Hold out --holdout-albums albums each for test and val, from the front of the shuffled list
    k = args.holdout_albums
    if 2 * k >= len(albums):
        raise SystemExit(f"only {len(albums)} albums, can't hold out {k} each for val and test")
    test = take_round_robin(albums[:k], tracks, args.hours * args.test_frac, rng)
    val = take_round_robin(albums[k : 2 * k], tracks, args.hours * args.val_frac, rng)
    train_hours = args.hours * (1 - args.val_frac - args.test_frac)
    train = take_round_robin(albums[2 * k :], tracks, train_hours, rng)
    splits = {"train": train, "val": val, "test": test}

    manifest ={"source": str(src), "sample_rate": SAMPLE_RATE, "channels": 2, "dtype": "int16",
                "seed": args.seed, "splits": {}}
    for split, paths in splits.items():
        (out / split).mkdir(parents=True, exist_ok=True)

        def work(item):
            i, path = item
            audio = decode(path)
            rel = f"{split}/{i:04d}.npy"
            np.save(out / rel, audio)
            return {"file": rel, "source": str(path.relative_to(src)), "album": path.parent.name,
                    "frames": int(audio.shape[0])}

        with ThreadPoolExecutor(args.jobs) as ex:
            entries = list(ex.map(work, enumerate(paths)))
        manifest["splits"][split] = entries
        hours = sum(e["frames"] for e in entries) / SAMPLE_RATE / 3600
        n_albums = len({e["album"] for e in entries})
        print(f"{split:5s}: {len(entries):3d} tracks, {n_albums:2d} albums, {hours:.2f} h")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
