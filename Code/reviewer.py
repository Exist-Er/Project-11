"""Local HTTP app for change review and replay of recorded experiments."""

from collections import OrderedDict
import json
import experiment_store
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

from baseline import MODEL_VERSION
from dataset import index_split, read_mask, read_rgb
from directional import ChangeFormerMasks, ResNetMasks, checked_masks
from entropy_inference import EntropyResNetMasks
from evaluation import calibration_threshold, checkpoint_digest
from inference import Predictor
from learning_rule_review import (MODELS as LEARNING_RULE_MODELS, LearningRuleChangeFormer,
                                  LearningRuleResNet, learning_rule_runs)
from screening import polygon_mask, screen_construction
from model_registry import (MODEL_MANIFEST, SAM_PYTHON, SAM_CHECKPOINT, has_building_model,
                            resnet_choices, entropy_choice)
from reviewer_images import (png_data, uploaded_image, annotation, direction_overlay, outside_overlay, binary_overlay)
from footprint_service import review_footprints
from footprint_voting import INSTANCE_COVERAGE_PERCENT, validate_coverage
from reviewer_http import serve


class Reviewer:
    def __init__(self, checkpoint, dataset, runs, device, calibration=None):
        self.runs = runs
        self.device = device
        manifest = json.loads(MODEL_MANIFEST.read_text())
        self.resnet_runs = resnet_choices(runs, dataset, manifest["resnet18"])
        self.entropy = entropy_choice(runs, dataset, manifest.get("resnet18_entropy"), self.resnet_runs)
        self.learning_runs = learning_rule_runs(runs)
        self.loaded_learning = None
        self.default_run = None
        self.loaded_resnet = None
        if calibration and checkpoint is None:
            digest = json.loads(calibration.read_text()).get("checkpoint_sha256")
            checkpoint = next((path for path in sorted(runs.glob("*_resnet18_*/checkpoints/best.pt"))
                               if checkpoint_digest(path) == digest), None)
            if checkpoint is None:
                raise ValueError("The calibration does not match a ResNet-18 checkpoint in Runs/")
        if checkpoint is not None:
            checkpoint = checkpoint.resolve()
            predictor = Predictor(checkpoint, device)
            digest = checkpoint_digest(checkpoint)
            threshold = (calibration_threshold(calibration, dataset, digest) if calibration
                         else predictor.config["threshold"])
            self.default_run = next((run_id for run_id, entry in self.resnet_runs.items()
                                     if entry["checkpoint"] == checkpoint), "configured-resnet18")
            self.resnet_runs[self.default_run] = {
                "checkpoint": checkpoint, "digest": digest, "threshold": threshold,
                "kind": predictor.config["run_type"],
            }
            self.loaded_resnet = (self.default_run, ResNetMasks(predictor, threshold))
        self.cache = OrderedDict()
        self.samples = {}
        try:
            samples, _, _ = index_split(dataset, "val")
            self.samples.update((sample.sample_id, sample) for sample in samples)
        except ValueError:
            pass
        self.changeformer = None
        self.footprints_available = has_building_model() or (SAM_PYTHON.is_file() and SAM_CHECKPOINT.is_file())
        if self.samples:
            try:
                adapter = ChangeFormerMasks(runs, dataset, device, selection=manifest["changeformer"])
                sample = self.samples.get("3431") or next(iter(self.samples.values()))
                adapter.predict_masks(read_rgb(sample.before), read_rgb(sample.after))
                self.changeformer = adapter
            except (OSError, ValueError) as error:
                print(f"ChangeFormer unavailable in Reviewer. {error}", file=sys.stderr)

    def model_choices(self):
        choices = []
        if self.resnet_runs:
            choices.append({
                "id": "resnet18", "label": "ResNet-18 baseline",
                "runs": [
                    {"id": run_id, "label": entry["checkpoint"].parent.parent.name,
                     "detail": f"{entry['kind']} checkpoint · threshold {entry['threshold']:g}"}
                    for run_id, entry in self.resnet_runs.items()
                ],
            })
        if entry := self.entropy:
            choices.append({
                "id": "resnet18_entropy", "label": "ResNet-18 + entropy baseline",
                "runs": [{
                    "id": entry["pilot_run"],
                    "label": "PhyUnfold-inspired entropy pilot",
                    "detail": f"Frozen baseline · entropy-weighted threshold {entry['threshold']:.3f}",
                    "checkpoints": [entry["checkpoint_run"]],
                }],
            })
        if adapter := self.changeformer:
            thresholds = [entry["threshold"] for entry in adapter.checkpoints]
            choices.append({
                "id": "changeformer", "label": "ChangeFormer",
                "runs": [{
                    "id": "directional-pair",
                    "label": "Construction and demolition checkpoint pair",
                    "detail": f"Construction threshold {thresholds[0]:g} · demolition threshold {thresholds[1]:g}",
                    "checkpoints": [entry["run"] for entry in adapter.checkpoints],
                }],
            })
            if self.footprints_available:
                choices.append({
                    "id": "changeformer_footprints", "label": "ChangeFormer + instance footprints",
                    "runs": [{"id": "directional-pair", "label": "Independent instances with change voting",
                              "detail": "Full instances at the selected change coverage · original mask for screening",
                              "checkpoints": [entry["run"] for entry in adapter.checkpoints]}],
                })
        for model, label in LEARNING_RULE_MODELS.items():
            if self.learning_runs[model]:
                choices.append({"id": f"{model}_learning_rules", "label": label, "runs": [
                    {"id": run, "label": entry["label"], "detail": entry["detail"], "checkpoints": [run]}
                    for run, entry in self.learning_runs[model].items()
                ]})
        return choices

    def resnet_adapter(self, run_id):
        if self.loaded_resnet is None or self.loaded_resnet[0] != run_id:
            entry = self.resnet_runs[run_id]
            predictor = Predictor(entry["checkpoint"], self.device)
            self.loaded_resnet = (run_id, ResNetMasks(predictor, entry["threshold"]))
        return self.loaded_resnet[1]

    def select_run(self, model_id, run_id):
        if model_id == "resnet18" and isinstance(run_id, str) and run_id in self.resnet_runs:
            return self.resnet_adapter(run_id)
        if model_id == "resnet18_entropy" and self.entropy and run_id == self.entropy["pilot_run"]:
            baseline = self.resnet_adapter(self.entropy["checkpoint_run"])
            return EntropyResNetMasks(baseline.predictor, self.entropy["threshold"])
        if model_id == "changeformer" and run_id == "directional-pair" and self.changeformer:
            return self.changeformer
        if model_id == "changeformer_footprints" and run_id == "directional-pair" and self.footprints_available and self.changeformer:
            return self.changeformer
        if isinstance(run_id, str):
            for model, loader in (("resnet18", LearningRuleResNet), ("changeformer", LearningRuleChangeFormer)):
                if model_id == f"{model}_learning_rules" and run_id in self.learning_runs[model]:
                    key = (model, run_id)
                    if self.loaded_learning is None or self.loaded_learning[0] != key:
                        try:
                            self.loaded_learning = (key, loader(self.learning_runs[model][run_id], self.device))
                        except (RuntimeError, KeyError) as error:
                            raise ValueError(f"Could not load learning-rule checkpoint. {error}") from error
                    return self.loaded_learning[1]
        raise ValueError("Choose an available model and inference run")

    def info(self):
        default = self.resnet_runs.get(self.default_run)
        return {
            "sample_ids": list(self.samples),
            "models": self.model_choices(),
            "default_model": "resnet18" if default else None,
            "default_run": self.default_run,
            "model": MODEL_VERSION if default else None,
            "run_type": default["kind"] if default else None,
            "checkpoint": default["checkpoint"].parent.parent.name if default else None,
            "threshold": default["threshold"] if default else None,
        }

    def analyze(self, payload):
        model_id = payload.get("model_id") or ("resnet18" if self.default_run else None)
        coverage = (validate_coverage(payload.get("footprint_coverage_percent", INSTANCE_COVERAGE_PERCENT))
                    if model_id == "changeformer_footprints" else None)
        run_id = payload.get("run_id")
        if run_id is None:
            if model_id == "resnet18":
                run_id = self.default_run
            elif model_id == "resnet18_entropy" and self.entropy:
                run_id = self.entropy["pilot_run"]
            elif model_id in ("changeformer", "changeformer_footprints"):
                run_id = "directional-pair"
        predictor = self.select_run(model_id, run_id)
        binary = model_id == "changeformer_learning_rules"
        sample_id = payload.get("sample_id")
        if sample_id:
            if sample_id not in self.samples:
                raise ValueError("Unknown validation sample")
            sample = self.samples[sample_id]
            before, after = read_rgb(sample.before), read_rgb(sample.after)
            reference = read_mask(sample.binary) if binary else np.stack((
                read_mask(sample.new, "label1"), read_mask(sample.demolished, "label2")
            ))
        else:
            before = uploaded_image(payload.get("before")).convert("RGB")
            after = uploaded_image(payload.get("after")).convert("RGB")
            supplied = payload.get("reference_new"), payload.get("reference_demolition")
            if any(supplied) and not all(supplied):
                raise ValueError("Upload both directional annotation masks for comparison")
            reference = np.stack((annotation(supplied[0], "new"), annotation(supplied[1], "demolition"))) if all(supplied) else None
            if binary and reference is not None:
                reference = reference.any(axis=0)

        if before.size != after.size:
            raise ValueError("Before and after images must share a pixel grid")
        if reference is not None and reference.shape[-2:] != (after.height, after.width):
            raise ValueError("Annotation masks must share the after image's grid")
        masks = predictor.predict_masks(before, after)
        if binary:
            if masks.dtype != np.bool_ or masks.shape != (after.height, after.width):
                raise ValueError("Expected one binary change mask on the original image grid")
            overlay = binary_overlay
        else:
            masks = checked_masks(masks, after)
            overlay = direction_overlay
        footprints = {}
        footprint_preview = None
        if model_id == "changeformer_footprints":
            supplied = {date: payload.get(f"{date}_instances") for date in ("before", "after")}
            footprints, decisions, warning = review_footprints(before, after, masks, self.device, supplied, coverage)
            footprint_preview = {
                "threshold_percent": coverage,
                "decisions": decisions,
                "warning": warning,
                "layers": {name: {"before": direction_overlay(np.stack((np.zeros_like(pair[1]), pair[1]))),
                                  "after": direction_overlay(np.stack((pair[0], np.zeros_like(pair[0]))))}
                           for name, pair in footprints.items()},
            }
        token = uuid4().hex
        self.cache[token] = (masks, reference, not binary, footprints)
        if len(self.cache) > 4:
            self.cache.popitem(last=False)
        return {
            "token": token, "model_id": model_id, "run_id": run_id, "width": after.width, "height": after.height,
            "before": png_data(before), "after": png_data(after),
            "predicted": overlay(masks), "screening_available": not binary,
            "annotated": overlay(reference) if reference is not None else None,
            "footprints": footprint_preview,
        }

    def screen(self, payload):
        try:
            directions, reference, screening_available, footprints = self.cache[payload.get("token")]
        except KeyError:
            raise ValueError("Analyze the image pair again to restore its masks") from None
        if not screening_available:
            raise ValueError("Polygon screening requires a directional construction mask")
        permitted = polygon_mask(directions.shape[1:], payload.get("vertices"))
        result = {}
        for name, masks in (("predicted", directions), ("annotated", reference)):
            if masks is None:
                continue
            regions, outside = screen_construction(masks[0], permitted)
            result[name] = {"regions": regions, "outside": outside_overlay(outside)}
        if footprints:
            baseline_count = int(np.count_nonzero(directions[0] & ~permitted))
            result["footprint_comparison"] = {
                "original": baseline_count,
                "proposed": int(np.count_nonzero((directions[0] | footprints["proposed"][0]) & ~permitted)),
                "refined": int(np.count_nonzero(footprints["refined"][0] & ~permitted)),
            }
        return result

    def experiments(self):
        return experiment_store.experiments(self.runs)

    def experiment_report(self, run_id):
        return experiment_store.experiment_report(self.runs, run_id)
