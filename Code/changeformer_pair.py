"""Run the two-checkpoint adapter inside the Open-CD environment."""

import argparse
import json
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import torch

from baseline import resize_logits
from dataset import read_mask, read_rgb
from evaluation import checkpoint_digest
from run_utils import create_run, write_json
from metrics import ChangeMetrics, PixelMetrics
from train_changeformer import DIRECTIONS, build_model, image_pair, normalized_logits, target_mask
from training import get_samples


THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


class ChangeFormerPair:
    def __init__(self, checkpoints, device):
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        self.thresholds = [entry["threshold"] for entry in checkpoints]
        self.models = []
        for entry in checkpoints:
            checkpoint = Path(entry["checkpoint"])
            config = Path(entry["model_config"])
            if (checkpoint_digest(checkpoint) != entry["checkpoint_sha256"]
                    or checkpoint_digest(config) != entry["model_config_sha256"]):
                raise ValueError("ChangeFormer checkpoint or model configuration changed")
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved.get("direction") != entry["direction"]:
                raise ValueError(f"Expected a {entry['direction']} checkpoint")
            model = build_model(config)
            model.load_state_dict(saved["state_dict"], strict=True)
            self.models.append((model.to(self.device).eval(), entry["size"]))

    @torch.inference_mode()
    def probabilities(self, before, after):
        if before.size != after.size:
            raise ValueError("Before and after images must share a pixel grid")
        for model, size in self.models:
            images = image_pair(before, after, size).unsqueeze(0)
            logits = normalized_logits(model, images, self.device)
            yield resize_logits(logits, (after.height, after.width)).softmax(dim=1)[0, 1].cpu().numpy()

    def predict_masks(self, before, after):
        return np.stack([probability > threshold for probability, threshold in
                         zip(self.probabilities(before, after), self.thresholds)])


def evaluate(adapter, checkpoints, dataset, split):
    samples = get_samples(dataset, split)
    directory = create_run("changeformer-directional", f"evaluate-{split}")
    config = {
        "dataset": str(dataset.resolve()), "split": split, "device": str(adapter.device),
        "checkpoint_sha256": [entry["checkpoint_sha256"] for entry in checkpoints],
        "provenance": checkpoints, "scoring_grid": "original dataset pixels",
        "targets": ["label1", "label2"],
    }
    write_json(directory / "config.json", config)
    summary = {**config, "status": "running", "checkpoint_source": "Two locally fine-tuned ChangeFormer checkpoints"}
    write_json(directory / "summary.json", summary)
    calibrating = split == "val"
    choices = [THRESHOLDS] * 2 if calibrating else [(threshold,) for threshold in adapter.thresholds]
    meters = [{threshold: PixelMetrics() for threshold in grid} for grid in choices]
    combined = ChangeMetrics(directional=True)
    started = perf_counter()
    try:
        for sample in samples:
            before, after = read_rgb(sample.before), read_rgb(sample.after)
            references = np.stack([target_mask(sample, name) for name in DIRECTIONS])
            if calibrating:
                for probability, target, options in zip(adapter.probabilities(before, after), references, meters):
                    for threshold, meter in options.items():
                        meter.update(probability > threshold, target)
            else:
                masks = adapter.predict_masks(before, after)
                combined.update(masks.any(axis=0), read_mask(sample.binary), masks, references)
                for mask, target, options in zip(masks, references, meters):
                    next(iter(options.values())).update(mask, target)
        metrics = {"pairs": len(samples)} if calibrating else combined.compute()
        thresholds = {}
        for direction, options in zip(DIRECTIONS, meters):
            scores = {threshold: meter.compute() for threshold, meter in options.items()}
            threshold = max(scores, key=lambda value: (scores[value]["changed_f1"], -abs(value - 0.5)))
            thresholds[direction] = threshold
            prefix = DIRECTIONS[direction][2]
            for name in ("changed_f1", "iou", "precision", "recall"):
                metrics[f"{prefix}_{name.removeprefix('changed_')}"] = scores[threshold][name]
        summary.update(status="completed", metrics=metrics, thresholds=thresholds)
    except BaseException as error:
        summary.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise
    finally:
        summary["seconds"] = perf_counter() - started
        write_json(directory / "summary.json", summary)
    print(directory / "summary.json")


def worker(adapter, directory):
    """Serve sequential native-grid predictions without reloading checkpoints."""
    write_json(directory / "ready.json", {"device": str(adapter.device)})
    request = directory / "request.json"
    while True:
        if not request.is_file():
            sleep(0.02)
            continue
        action = json.loads(request.read_text()).get("action", "predict")
        request.unlink()
        try:
            before, after = [read_rgb(directory / f"{name}.png") for name in ("before", "after")]
            if action == "probabilities":
                np.save(directory / "probabilities.npy", np.stack(list(adapter.probabilities(before, after))),
                        allow_pickle=False)
            elif action == "predict":
                np.save(directory / "masks.npy", adapter.predict_masks(before, after), allow_pickle=False)
            else:
                raise ValueError(f"Unknown prediction action: {action}")
            write_json(directory / "response.json", {"status": "completed"})
        except Exception as error:
            write_json(directory / "response.json", {"error": str(error)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--device", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--pair", type=Path)
    action.add_argument("--split", choices=("val", "test"))
    action.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoints = json.loads(args.checkpoints.read_text())
    if [entry["direction"] for entry in checkpoints] != list(DIRECTIONS):
        raise ValueError("Expected construction and demolition checkpoints in that order")
    adapter = ChangeFormerPair(checkpoints, args.device)
    if args.worker:
        worker(adapter, args.worker)
    elif args.pair:
        before, after = [read_rgb(args.pair / f"{name}.png") for name in ("before", "after")]
        np.save(args.pair / "masks.npy", adapter.predict_masks(before, after), allow_pickle=False)
    else:
        evaluate(adapter, checkpoints, args.dataset, args.split)


if __name__ == "__main__":
    main()
