"""Load config.yaml once. All modules read settings from here, so nothing is hard-coded twice."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # API keys only


@lru_cache(maxsize=1)
def load() -> dict:
    """The parsed config.yaml as a nested dict."""
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def path(name: str) -> Path:
    """Absolute path of `paths.<name>` (config paths are relative to the project root)."""
    return ROOT / load()["paths"][name]


def read_jsonl(file: Path) -> list[dict]:
    """Read a JSON-lines file (one JSON object per line)."""
    with open(file, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(file: Path, rows: list[dict]) -> None:
    """Write rows as JSON lines, creating the parent folder."""
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(file: Path, data: object) -> None:
    """Write pretty JSON (UTF-8, Arabic kept readable)."""
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
