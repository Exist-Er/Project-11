"""Discover completed learning-rule runs and load their inference checkpoints."""

import json
from math import isfinite
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from dataset import read_rgb


MODELS = {"resnet18": "ResNet-18 · learning rules", "changeformer": "ChangeFormer · learning rules"}
INITIALIZERS = {"he": "He", "xavier": "Xavier"}
LEARNING = {"backprop": "Backprop", "hebbian": "Hebbian", "competitive": "Competitive"}


def learning_rule_runs(runs):
    available = {model: {} for model in MODELS}
    for model, choices in available.items():
        for directory in sorted(runs.glob(f"*_{model}-learning-rules_pilot-val"), reverse=True):
            try:
                config = json.loads((directory / "config.json").read_text())
                summary = json.loads((directory / "summary.json").read_text())
                if summary["status"] != "completed" or config["model"] != model or config["split"] != "val":
                    continue
                for initializer in INITIALIZERS:
                    for rule in LEARNING:
                        variant = f"{initializer}-{rule}"
                        checkpoint = directory / variant / "final.pth"
                        metrics = summary["methods"].get(variant)
                        if not checkpoint.is_file() or not metrics:
                            continue
                        threshold, f1 = metrics["threshold"], metrics["changed_f1"]
                        size, epochs, pairs = config["size"], config["epochs"], config["train_pairs"]
                        if not (0 < threshold < 1 and isfinite(f1)
                                and type(size) is int and size >= 32 and size % 32 == 0):
                            continue
                        run_id = f"{directory.name}/{variant}"
                        local_rate = f" · local LR {config['local_rate']:g}" if rule != "backprop" else ""
                        choices[run_id] = {
                            "checkpoint": checkpoint.resolve(), "size": size, "threshold": threshold,
                            "initialization": initializer, "learning_rule": rule,
                            "label": f"{INITIALIZERS[initializer]} + {LEARNING[rule]} · {directory.name.split('_')[0]}",
                            "detail": (f"{size} px · {epochs} epochs · {pairs} train pairs · batch {config['batch_size']} "
                                       f"· AdamW LR {config['learning_rate']:g}{local_rate} "
                                       f"· seed {config['seed']} · threshold {threshold:g} · validation F1 {f1:.2%}"),
                        }
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
    return available


def load_state(entry):
    import torch

    checkpoint = torch.load(entry["checkpoint"], weights_only=True, map_location="cpu")
    for key in ("size", "threshold", "initialization", "learning_rule"):
        if checkpoint.get(key) != entry[key]:
            raise ValueError(f"Learning-rule checkpoint disagrees with the run's {key}")
    return checkpoint["state_dict"]


def torch_device(device):
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


class LearningRuleResNet:
    def __init__(self, entry, device):
        from baseline import DirectionalResNet

        self.device = torch_device(device)
        self.entry = entry
        self.model = DirectionalResNet()
        self.model.load_state_dict(load_state(entry), strict=True)
        self.model.to(self.device).eval()

    def predict_masks(self, before, after):
        import torch
        from baseline import decode_masks, image_tensor

        with torch.inference_mode():
            images = [image_tensor(im, self.entry["size"]).unsqueeze(0).to(self.device) for im in (before, after)]
            logits = self.model(*images)
            masks, _ = decode_masks(logits, (after.height, after.width), self.entry["threshold"])
            return masks[0].cpu().numpy()


class LearningRuleChangeFormer:
    def __init__(self, entry, device):
        self.entry = entry
        self.device = device

    def predict_masks(self, before, after):
        code = Path(__file__).resolve().parent
        python = code.parent / ".venv-opencd" / "bin" / "python"
        with TemporaryDirectory(prefix="project50-learning-rule-") as temporary:
            work = Path(temporary)
            before.save(work / "before.png")
            after.save(work / "after.png")
            (work / "checkpoint.json").write_text(json.dumps({**self.entry, "checkpoint": str(self.entry["checkpoint"])}))
            try:
                result = subprocess.run([str(python), str(code / "learning_rule_review.py"), str(work), self.device],
                                        capture_output=True, text=True, timeout=90, check=False,
                                        env={**os.environ, "MPLCONFIGDIR": str(work / "mpl")})
            except subprocess.TimeoutExpired as error:
                raise ValueError("ChangeFormer learning-rule inference timed out") from error
            if result.returncode:
                lines = (result.stderr or result.stdout).strip().splitlines()
                raise ValueError("ChangeFormer learning-rule inference failed" + (f". {lines[-1]}" if lines else ""))
            return np.load(work / "mask.npy", allow_pickle=False)


def run_changeformer(work, device):
    import torch
    from baseline import resize_logits
    from train_changeformer import MODEL_CONFIG, build_model, image_pair, normalized_logits

    torch.set_num_threads(4)
    device = torch_device(device)
    entry = json.loads((work / "checkpoint.json").read_text())
    before, after = (read_rgb(work / f"{name}.png") for name in ("before", "after"))
    model = build_model(MODEL_CONFIG)
    model.load_state_dict(load_state(entry), strict=True)
    model.to(device).eval()
    with torch.inference_mode():
        inputs = image_pair(before, after, entry["size"]).unsqueeze(0)
        logits = resize_logits(normalized_logits(model, inputs, device), (after.height, after.width))
        mask = logits.softmax(dim=1)[0, 1] >= entry["threshold"]
    np.save(work / "mask.npy", mask.cpu().numpy(), allow_pickle=False)


if __name__ == "__main__":
    import sys

    run_changeformer(Path(sys.argv[1]), sys.argv[2])
