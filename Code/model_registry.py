"""Discover pinned, compatible checkpoints without serving HTTP requests."""

import json
from pathlib import Path
import sys

from baseline import MODEL_VERSION
from dataset import DATE_FOLDERS
from entropy_inference import FEATURE_STAGE, PATCH, PENALTY
from evaluation import calibration_threshold, checkpoint_digest
from run_utils import ROOT

MODEL_MANIFEST = Path(__file__).with_name("reviewer_models.json")
SAM_PYTHON = ROOT / ".venv-anychange/bin/python"
SAM_CHECKPOINT = ROOT / "Models/AnyChange/sam_vit_b_01ec64.pth"
BUILDING_MODEL = ROOT / "Models/BuildingInstances"


def has_building_model():
    return all((BUILDING_MODEL / name).is_file()
               for name in ("config.json", "model.safetensors", "preprocessor_config.json"))


def resnet_choices(runs, dataset, selection):
    choices = {}
    for run_id, calibration_run in selection.items():
        path = runs / run_id / "summary.json"
        try:
            summary = json.loads(path.read_text())
            config = json.loads(path.with_name("config.json").read_text())
            checkpoint = path.parent / "checkpoints" / "best.pt"
            if (summary["status"] != "completed" or summary.get("superseded_by")
                    or config["model_version"] != MODEL_VERSION or config["dataset"] != str(dataset.resolve())
                    or config["scoring_split"] != "val" or config["preprocessing"]["date_folders"] != DATE_FOLDERS
                    or not checkpoint.is_file()):
                continue
            digest = checkpoint_digest(checkpoint)
            threshold = (calibration_threshold(runs / calibration_run / "summary.json", dataset, digest)
                         if calibration_run else config["threshold"])
            choices[path.parent.name] = {
                "checkpoint": checkpoint.resolve(), "digest": digest, "kind": config["run_type"],
                "threshold": threshold,
            }
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return choices


def entropy_choice(runs, dataset, selection, resnet_runs):
    if selection is None:
        return None
    checkpoint_run = selection["checkpoint_run"]
    pilot_run = selection["pilot_run"]
    directory = runs / pilot_run
    try:
        entry = resnet_runs[checkpoint_run]
        config = json.loads((directory / "config.json").read_text())
        summary = json.loads((directory / "summary.json").read_text())
        threshold = float(summary["filter_threshold"])
        if (summary["status"] != "completed" or config["split"] != "val"
                or config["dataset"] != str(dataset.resolve())
                or config["checkpoint_sha256"] != entry["digest"]
                or (config["feature_stage"], config["patch_side"], config["penalty"]) != (FEATURE_STAGE, PATCH, PENALTY)
                or not 0 < threshold < 1):
            raise ValueError("Entropy pilot settings do not match the pinned checkpoint or inference")
    except (OSError, KeyError, ValueError, TypeError) as error:
        print(f"ResNet-18 + entropy unavailable in Reviewer. {error}", file=sys.stderr)
        return None
    return {"checkpoint_run": checkpoint_run, "pilot_run": pilot_run, "threshold": threshold}
