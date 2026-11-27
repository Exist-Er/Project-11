"""Shared project paths and atomic experiment output helpers."""

from datetime import datetime, timezone
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "Data" / "S2Looking"


def create_run(model, run_type):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = ROOT / "Runs" / f"{timestamp}_{model}_{run_type}"
    directory.mkdir(parents=True)
    return directory


def write_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)
