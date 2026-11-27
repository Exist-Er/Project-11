"""Directional prediction contract and adapters for the Reviewer."""

import json
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import Protocol
from time import monotonic, sleep

import numpy as np

from dataset import SPLIT_COUNTS
from evaluation import checkpoint_digest
from run_utils import write_json


class DirectionalPredictor(Protocol):
    def predict_masks(self, before, after) -> np.ndarray:
        """Return native-grid boolean masks ordered as construction, demolition."""


def checked_masks(masks, image):
    if masks.dtype != np.bool_ or masks.shape != (2, image.height, image.width):
        raise ValueError("Expected construction and demolition masks on the original image grid")
    return masks


class ResNetMasks:
    def __init__(self, predictor, threshold):
        self.predictor = predictor
        self.threshold = threshold

    def predict_masks(self, before, after):
        masks, _ = self.predictor.predict(before, after, self.threshold)
        return checked_masks(masks, after)


def directional_runs(runs, dataset, pinned_runs=None):
    """Select completed training runs by held-out validation F1 for each direction."""
    fields = {"construction": ("label1", "new_construction_f1"),
              "demolition": ("label2", "demolition_f1")}
    candidates = {}
    for path in sorted(runs.glob("*_changeformer-mit-b0-*_finetune/summary.json"), reverse=True):
        try:
            summary = json.loads(path.read_text())
            config = json.loads(path.with_name("config.json").read_text())
            direction = config["direction"]
            label, metric = fields[direction]
            if pinned_runs is not None and pinned_runs.get(direction) != path.parent.name:
                continue
            checkpoint = path.parent / "best.pth"
            model_config = Path(config["model_config"])
            if (summary["status"] != "completed" or summary.get("superseded_by")
                    or config.get("smoke") or config["dataset"] != str(dataset.resolve())
                    or config["target"] != label or config.get("scoring_split") != "val"
                    or summary["metrics"]["pairs"] != SPLIT_COUNTS["val"]
                    or not checkpoint.is_file() or not model_config.is_file()):
                continue
            f1 = float(summary["metrics"][metric])
            if direction in candidates and f1 <= candidates[direction][0]:
                continue
            if checkpoint_digest(model_config) != config["model_config_sha256"]:
                continue
            candidates[direction] = (f1, {
                "direction": direction, "run": path.parent.name,
                "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": checkpoint_digest(checkpoint),
                "model_config": str(model_config), "model_config_sha256": config["model_config_sha256"],
                "size": config["size"], "target": label, "validation_f1": f1,
                "initial_checkpoint": config["initial_checkpoint"],
                "initial_checkpoint_sha256": config["initial_checkpoint_sha256"],
                "preprocessing": config["preprocessing"],
                "threshold": 0.5, "threshold_source": "Two-class argmax",
            })
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return [candidates[direction][1] for direction in fields if direction in candidates]


class ChangeFormerMasks:
    def __init__(self, runs, dataset, device, *, selection=None):
        self.checkpoints = directional_runs(runs, dataset, None if selection is None else selection["training_runs"])
        if len(self.checkpoints) != 2:
            raise ValueError("ChangeFormer needs completed construction and demolition checkpoints")
        self.dataset = dataset.resolve()
        self.device = device
        code = Path(__file__).resolve().parent
        self.command = [str(code.parent / ".venv-opencd" / "bin" / "python"), str(code / "changeformer_pair.py")]
        if selection is not None:
            if calibration_run := selection["calibration_run"]:
                self.use_calibration(runs / calibration_run / "summary.json")
            return
        for path in sorted(runs.glob("*_changeformer-directional_evaluate-val/summary.json"), reverse=True):
            try:
                self.use_calibration(path)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            break

    def use_calibration(self, path):
        result = json.loads(path.read_text())
        thresholds = [result["thresholds"][entry["direction"]] for entry in self.checkpoints]
        if (result["status"] != "completed" or result["split"] != "val"
                or result["dataset"] != str(self.dataset)
                or result["metrics"]["pairs"] != SPLIT_COUNTS["val"]
                or result["checkpoint_sha256"] != [entry["checkpoint_sha256"] for entry in self.checkpoints]
                or not all(np.isfinite(value) and 0 < value < 1 for value in thresholds)):
            raise ValueError("ChangeFormer calibration does not match this dataset and checkpoint pair")
        for entry, threshold in zip(self.checkpoints, thresholds):
            entry.update(threshold=threshold, threshold_source=str(path.resolve()))

    def _invoke(self, workspace, *arguments, timeout):
        manifest = workspace / "checkpoints.json"
        manifest.write_text(json.dumps(self.checkpoints))
        env = {**os.environ, "MPLCONFIGDIR": str(workspace / "mpl"), "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            process = subprocess.run(
                [*self.command, "--checkpoints", str(manifest), "--device", self.device, *arguments],
                env=env, capture_output=True, text=True, timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise ValueError("ChangeFormer did not finish within the allowed time") from error
        if process.returncode:
            lines = (process.stderr or process.stdout).strip().splitlines()
            raise ValueError("ChangeFormer inference failed" + (f". {lines[-1]}" if lines else ""))
        return process.stdout

    def predict_masks(self, before, after):
        if before.size != after.size:
            raise ValueError("Before and after images must share a pixel grid")
        with TemporaryDirectory(prefix="project50-changeformer-") as directory:
            workspace = Path(directory)
            for name, image in (("before", before), ("after", after)):
                image.convert("RGB").save(workspace / f"{name}.png")
            self._invoke(workspace, "--pair", str(workspace), timeout=90)
            masks = np.load(workspace / "masks.npy", allow_pickle=False)
            return checked_masks(masks, after)

    @contextmanager
    def session(self):
        """Keep both checkpoints loaded for a sequence of pair predictions."""
        with TemporaryDirectory(prefix="project50-changeformer-worker-") as temporary:
            workspace = Path(temporary)
            write_json(workspace / "checkpoints.json", self.checkpoints)
            env = {**os.environ, "MPLCONFIGDIR": str(workspace / "mpl"), "PYTHONDONTWRITEBYTECODE": "1"}
            with (workspace / "worker.log").open("w+") as log:
                process = subprocess.Popen(
                    [*self.command, "--checkpoints", str(workspace / "checkpoints.json"),
                     "--device", self.device, "--worker", str(workspace)],
                    env=env, stdout=log, stderr=log,
                )
                worker = ChangeFormerWorker(process, workspace, log)
                try:
                    worker.wait_for("ready.json", timeout=120)
                    yield worker
                finally:
                    if process.poll() is None:
                        process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()

    def evaluate(self, split):
        with TemporaryDirectory(prefix="project50-changeformer-") as directory:
            return self._invoke(Path(directory), "--split", split, "--dataset", str(self.dataset), timeout=3600)


class ChangeFormerWorker:
    """Synchronous, file-based requests across the two Python environments."""

    def __init__(self, process, workspace, log):
        self.process, self.workspace, self.log = process, workspace, log

    def wait_for(self, name, timeout):
        path = self.workspace / name
        deadline = monotonic() + timeout
        while not path.is_file():
            if self.process.poll() is not None:
                self.log.seek(0)
                details = self.log.read().strip().splitlines()
                raise ValueError("ChangeFormer worker exited" + (f": {details[-1]}" if details else ""))
            if monotonic() >= deadline:
                raise ValueError(f"ChangeFormer worker timed out waiting for {name}")
            sleep(0.02)
        result = json.loads(path.read_text())
        if result.get("error"):
            raise ValueError(f"ChangeFormer inference failed: {result['error']}")
        return result

    @property
    def device(self):
        return self.wait_for("ready.json", 1)["device"]

    def predict_masks(self, before, after):
        masks = self._predict(before, after, "predict", "masks.npy")
        return checked_masks(masks, after)

    def predict_probabilities(self, before, after):
        probabilities = self._predict(before, after, "probabilities", "probabilities.npy")
        if (probabilities.shape != (2, after.height, after.width)
                or not np.isfinite(probabilities).all()
                or np.any((probabilities < 0) | (probabilities > 1))):
            raise ValueError("Expected native-grid directional probability maps in [0, 1]")
        return probabilities

    def _predict(self, before, after, action, filename):
        if before.size != after.size:
            raise ValueError("Before and after images must share a pixel grid")
        (self.workspace / "response.json").unlink(missing_ok=True)
        for name, image in (("before", before), ("after", after)):
            image.convert("RGB").save(self.workspace / f"{name}.png")
        write_json(self.workspace / "request.json", {"action": action})
        self.wait_for("response.json", timeout=120)
        return np.load(self.workspace / filename, allow_pickle=False)
