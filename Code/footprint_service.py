"""Bridge Reviewer requests to independent footprint inference environments."""

from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
from model_registry import BUILDING_MODEL, SAM_PYTHON, SAM_CHECKPOINT, has_building_model
from reviewer_images import uploaded_image
from footprint_voting import INSTANCE_COVERAGE_PERCENT, validate_coverage

WEB = Path(__file__).with_name("reviewer_web")


def review_footprints(before, after, masks, device, supplied, coverage=INSTANCE_COVERAGE_PERCENT):
    coverage = validate_coverage(coverage)
    with TemporaryDirectory(prefix="project50-footprint-review-") as temporary:
        directory = Path(temporary)
        before.save(directory / "before.png")
        after.save(directory / "after.png")
        for date, encoded in supplied.items():
            if encoded is None:
                continue
            labels = uploaded_image(encoded)
            if labels.mode not in {"L", "I", "I;16"} or labels.size != after.size:
                raise ValueError("Instance IDs must be a grayscale PNG aligned with the input images")
            if len(np.unique(np.asarray(labels))) > 4097:
                raise ValueError("Each instance map can contain up to 4,096 building IDs")
            labels.save(directory / f"{date}_instances.png")
        np.save(directory / "masks.npy", masks, allow_pickle=False)
        args = [str(WEB.with_name("footprint_refinement.py")), "--review-pair", str(directory),
                "--device", device, "--coverage", str(coverage)]
        warning = None
        commands = []
        if all(supplied.get(date) for date in ("before", "after")):
            commands.append(("Supplied instances", [sys.executable, *args]))
        elif has_building_model():
            if find_spec("transformers") is not None:
                commands.append(("RF-DETR", [sys.executable, *args, "--building-model", str(BUILDING_MODEL)]))
            else:
                warning = "RF-DETR needs Transformers in the Reviewer environment."
        if SAM_PYTHON.is_file() and SAM_CHECKPOINT.is_file():
            commands.append(("SAM", [str(SAM_PYTHON), *args]))
        for name, command in commands:
            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
            except subprocess.TimeoutExpired:
                warning = f"{name} footprint inference timed out."
                continue
            if result.returncode == 0:
                break
            lines = (result.stderr or result.stdout).strip().splitlines()
            warning = f"{name} footprint inference failed" + (f". {lines[-1]}" if lines else ".")
        else:
            raise ValueError(warning or "No footprint inference runtime is available")
        layers = {"proposed": [], "refined": []}
        decisions = []
        for index, direction in enumerate(("construction", "demolition")):
            with np.load(directory / f"{direction}.npz", allow_pickle=False) as data:
                for layer in layers:
                    mask = data[layer]
                    if mask.dtype != np.bool_ or mask.shape != masks[index].shape:
                        raise ValueError("Footprint is not on the original image grid")
                    layers[layer].append(mask)
            decisions.append({"direction": direction, **json.loads((directory / f"{direction}.json").read_text())})
    return {name: np.stack(items) for name, items in layers.items()}, decisions, warning
