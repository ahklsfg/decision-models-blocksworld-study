"""Resumable JSONL storage. One record per key; errors are logged separately
and are never treated as completed work."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


def make_key(*parts) -> str:
    """Deterministic id for (task, model, prompt version, pool, condition, ...)."""
    text = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, dict] = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        self._records[rec["key"]] = rec  # last write wins (reruns)

    def has(self, key: str) -> bool:
        return key in self._records

    def get(self, key: str):
        return self._records.get(key)

    def put(self, key: str, record: dict) -> dict:
        record = {"key": key, **record}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        self._records[key] = record
        return record

    def all(self) -> list[dict]:
        return list(self._records.values())


class ErrorLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.count = 0

    def add(self, **info) -> None:
        self.count += 1
        info = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **info}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(info, sort_keys=True, default=str) + "\n")
