"""Verify the local checkpoint bundle and relocate its runtime metadata."""
import hashlib
import json
from pathlib import Path

from run_utils import ROOT, write_json


def relocate(value, previous, current):
    if isinstance(value, str):
        return value.replace(previous, current)
    if isinstance(value, dict):
        return {key: relocate(item, previous, current) for key, item in value.items()}
    if isinstance(value, list):
        return [relocate(item, previous, current) for item in value]
    return value


def main():
    manifest_path = ROOT / "Models/checkpoint_bundle.json"
    manifest = json.loads(manifest_path.read_text())
    for relative, expected in manifest["files_sha256"].items():
        with (ROOT / relative).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Checkpoint bundle checksum mismatch: {relative}")
    previous = manifest["project_root"]
    current = str(ROOT)
    for relative in manifest["runtime_records"]:
        path = ROOT / relative
        original = json.loads(path.read_text())
        write_json(path, relocate(original, previous, current))
    manifest["project_root"] = current
    write_json(manifest_path, manifest)
    print(f"Verified {len(manifest['files_sha256'])} model/config files and relocated runtime metadata.")


if __name__ == "__main__":
    main()
