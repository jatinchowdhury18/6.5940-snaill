"""Append only JSONL store, one line per evaluated candidate

Searches reload this on startup, so they can resume
@TODO: one file per job array task, then merge
"""

from __future__ import annotations

from pathlib import Path
import json

from .evaluate import Result


class ResultStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, result: Result) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(result.to_dict()) + "\n")
            f.flush()

    def load(self) -> list[Result]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(Result.from_dict(json.loads(line)))
        return out
