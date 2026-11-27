"""Compare initialization and local feature learning on S2Looking."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from baseline import DirectionalResNet, resize_logits, segmentation_loss
from dataset import read_mask
from run_utils import DATASET, create_run, write_json
from metrics import PixelMetrics
from training import TrainingPairs, get_samples


INITIALIZATIONS = ("he", "xavier")
RULES = ("backprop", "hebbian", "competitive")
LOCAL_VECTORS = 2048


def initialize(model, scheme):
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            weight, bias = layer.weight, layer.bias
        elif isinstance(layer, nn.MultiheadAttention) and layer.in_proj_weight is not None:
            weight, bias = layer.in_proj_weight, layer.in_proj_bias
        else:
            continue
        if scheme == "he":
            nn.init.kaiming_normal_(weight, mode="fan_in", nonlinearity="relu")
        else:
            nn.init.xavier_normal_(weight, gain=1)
        if bias is not None:
            nn.init.zeros_(bias)


class LocalProjection:
    """Update one pointwise projection from its inputs without label gradients."""

    def __init__(self, projection, rule, rate):
        if projection.kernel_size != (1, 1) or projection.groups != 1:
            raise ValueError("Local learning requires an ungrouped pointwise projection")
        self.layer = projection
        self.rule = rule
        self.rate = rate
        self.inputs = None
        projection.requires_grad_(False)
        self.hook = projection.register_forward_pre_hook(self.capture)

    def capture(self, module, inputs):
        if not module.training:
            return
        grid = inputs[0].detach()
        batch, channels, height, width = grid.shape
        count = batch * height * width
        indices = torch.arange(0, count, max(1, (count + LOCAL_VECTORS - 1) // LOCAL_VECTORS),
                               device=grid.device)
        image, offset = indices.div(height * width, rounding_mode="floor"), indices % (height * width)
        self.inputs = grid[image, :, offset // width, offset % width].float()

    @torch.no_grad()
    def step(self):
        if self.inputs is None:
            raise RuntimeError("Local projection did not receive training features")
        samples = F.normalize(self.inputs, dim=1)
        self.inputs = None
        weights = self.layer.weight[:, :, 0, 0]
        if self.rule == "hebbian":
            # Oja's normalized Hebbian rule using the linear unit response.
            activation = samples @ weights.T
            update = (activation.T @ samples) / len(samples) - activation.square().mean(0)[:, None] * weights
        else:
            # Each feature vector updates its closest prototype by cosine similarity.
            valid = samples.norm(dim=1) > 0
            samples = samples[valid]
            if not len(samples):
                return 0.0
            winners = (samples @ F.normalize(weights, dim=1).T).argmax(dim=1)
            count = torch.bincount(winners, minlength=len(weights)).to(weights.dtype)
            sums = torch.zeros_like(weights).index_add_(0, winners, samples)
            unit_weights = F.normalize(weights, dim=1)
            # Update the direction of a winner while retaining its initial scale.
            update = (sums - count[:, None] * unit_weights) / len(samples)
            next_weights = F.normalize(unit_weights + self.rate * update, dim=1) * weights.norm(dim=1, keepdim=True)
            delta = next_weights - weights
            weights.copy_(next_weights)
            return delta.norm().item()
        delta = self.rate * update
        weights.add_(delta)
        return delta.norm().item()


@torch.inference_mode()
def evaluate(model, model_name, data, references, forward, device):
    model.eval()
    threshold_grid = np.arange(1, 20, dtype=np.float32) / 20
    meters = [PixelMetrics() for _ in threshold_grid]
    for sample, batch in zip(data.samples, DataLoader(data, batch_size=1)):
        inputs, _ = batch
        reference = references[sample.sample_id]
        logits = resize_logits(forward(model, inputs, device), reference.shape)
        if model_name == "resnet18":
            scores = logits.sigmoid().amax(dim=1)[0].cpu().numpy()
        else:
            scores = logits.softmax(dim=1)[0, 1].cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError(f"{sample.sample_id}: non-finite scores")
        for threshold, meter in zip(threshold_grid, meters):
            meter.update(scores >= threshold, reference)
    metrics = [meter.compute() for meter in meters]
    best = max(range(len(metrics)), key=lambda i: (metrics[i]["changed_f1"], metrics[i]["precision"]))
    return dict(metrics[best], threshold=float(threshold_grid[best]), false_positive_pixels=meters[best].fp)


class ResNetPairs(TrainingPairs):
    def __getitem__(self, index):
        before, after, label = super().__getitem__(index)
        return (before, after), label


def run(args):
    if args.model == "resnet18":
        build = DirectionalResNet
        pairs = lambda samples: ResNetPairs(samples, args.size, training=True)
        forward = lambda model, inputs, device: model(*(image.to(device) for image in inputs))
        loss_fn = segmentation_loss
        projection_name = "projections.0.0"
        preprocessing = "Before then after; bilinear square resize, RGB scaled to [-1, 1]"
    else:
        from changeformer_feature_entropy import BinaryPairs, loss_for
        from train_changeformer import MODEL_CONFIG, build_model, normalized_logits
        build = lambda: build_model(MODEL_CONFIG)
        pairs = lambda samples: BinaryPairs(samples, args.size, training=True)
        forward = normalized_logits
        loss_fn = loss_for
        projection_name = "decode_head.convs.0.conv"
        preprocessing = "Image1 then Image2; bilinear square RGB resize and Open-CD normalization"

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    torch.set_num_threads(4)
    train, validation = (get_samples(args.dataset, split) for split in ("train", "val"))
    if not 1 <= args.train_pairs <= len(train) or not 1 <= args.validation_pairs <= len(validation):
        raise ValueError("Pair counts must fit their dataset splits")
    rng = np.random.default_rng(args.seed)
    train = [train[i] for i in rng.choice(len(train), args.train_pairs, replace=False)]
    validation = [validation[i] for i in rng.choice(len(validation), args.validation_pairs, replace=False)]
    train_data, val_data = pairs(train), pairs(validation)
    references = {sample.sample_id: read_mask(sample.binary) for sample in validation}
    if not any(mask.any() for mask in references.values()):
        raise ValueError("The validation sample has no labelled change pixels")
    directory = create_run(f"{args.model}-learning-rules", "pilot-val")
    print(f"Run: {directory}", flush=True)
    write_json(directory / "config.json", {
        **vars(args), "dataset": str(args.dataset.resolve()), "device": str(device), "split": "val",
        "torch_version": torch.__version__, "preprocessing": preprocessing,
        "training_ids": [s.sample_id for s in train], "validation_ids": [s.sample_id for s in validation],
        "checkpoint_source": "Random initialization (no pretrained weights)",
        "initializers": {"he": "Kaiming normal fan_in, ReLU gain", "xavier": "Xavier normal, gain 1"},
        "initialized_layers": "Convolutions and linear layers, including packed attention projections",
        "optimizer": "AdamW", "weight_decay": 0.01,
        "supervised_loss": "BCE plus Dice on two directions" if args.model == "resnet18" else "CE plus Dice on binary change",
        "local_projection": projection_name, "local_vectors_per_batch": LOCAL_VECTORS,
        "threshold_protocol": "Best native-grid binary pixel F1 on this validation subset",
    })
    began = perf_counter()
    results = {}
    for scheme in args.initialization:
        for rule in args.rule:
            name = f"{scheme}-{rule}"
            target = directory / name
            target.mkdir()
            torch.manual_seed(args.seed)
            model = build()
            initialize(model, scheme)
            model.to(device)
            projection = model.get_submodule(projection_name)
            local = LocalProjection(projection, rule, args.local_rate) if rule != "backprop" else None
            before_training = projection.weight.detach().clone()
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                          lr=args.learning_rate, weight_decay=0.01)
            torch.manual_seed(args.seed)
            loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                                generator=torch.Generator().manual_seed(args.seed))
            updates = 0
            with (target / "history.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["epoch", "train_loss"])
                for epoch in range(1, args.epochs + 1):
                    total = 0.0
                    model.train()
                    for inputs, labels in loader:
                        optimizer.zero_grad(set_to_none=True)
                        labels = labels.to(device)
                        logits = resize_logits(forward(model, inputs, device), labels.shape[-2:])
                        loss = loss_fn(logits, labels)
                        if not torch.isfinite(loss):
                            raise ValueError(f"{name}: non-finite training loss")
                        loss.backward()
                        optimizer.step()
                        if local:
                            delta = local.step()
                            if not np.isfinite(delta):
                                raise ValueError(f"{name}: non-finite local update")
                            updates += int(delta > 0)
                        total += loss.item() * len(labels)
                    train_loss = total / len(train)
                    writer.writerow([epoch, train_loss])
            weight_delta = (projection.weight.detach() - before_training).norm().item()
            if local:
                local.hook.remove()
                if not updates or weight_delta == 0 or projection.weight.grad is not None:
                    raise RuntimeError(f"{name}: local projection update verification failed")
            metrics = evaluate(model, args.model, val_data, references, forward, device)
            results[name] = dict(metrics, train_loss=train_loss, local_updates=updates, projection_weight_delta=weight_delta)
            torch.save({"state_dict": model.state_dict(), "initialization": scheme, "learning_rule": rule,
                        "size": args.size, "threshold": metrics["threshold"]}, target / "final.pth")
            print(f"{name} | loss {train_loss:.4f} | validation F1 {metrics['changed_f1']:.4f}", flush=True)
    write_report(directory / "report.md", args, results)
    write_json(directory / "summary.json", {"status": "completed", "seconds": perf_counter() - began,
                                           "methods": results})
    return 0


def write_report(path, args, results):
    lines = [
        f"# {args.model} initialization and learning-rule pilot", "",
        f"Started each setup from random weights and trained for {args.epochs} epoch(s) on "
        f"{args.train_pairs} S2Looking train pairs. Scored {args.validation_pairs} validation pairs.", "",
        "Backprop uses AdamW for all parameters. Hebbian uses Oja updates on the first feature projection. "
        "Competitive uses cosine winner-take-all updates on that same projection. Both local variants "
        "use AdamW on the remaining parameters with the same supervised segmentation loss.", "",
        "Each threshold maximizes binary F1 on the displayed validation subset. "
        "This is a pilot comparison on the tuning subset. The test split was unused.", "",
        "| Setup | Loss | Threshold | Pixel precision | Recall | F1 | IoU | Local updates |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in results.items():
        lines.append(f"| {name} | {metrics['train_loss']:.4f} | {metrics['threshold']:.2f} | "
                     f"{metrics['precision']:.2%} | {metrics['recall']:.2%} | {metrics['changed_f1']:.2%} | "
                     f"{metrics['iou']:.2%} | {metrics['local_updates']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("resnet18", "changeformer"), required=True)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--initialization", choices=INITIALIZATIONS, nargs="+", default=INITIALIZATIONS)
    parser.add_argument("--rule", choices=RULES, nargs="+", default=RULES)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-pairs", type=int, default=16)
    parser.add_argument("--validation-pairs", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--local-rate", type=float, default=0.1)
    args = parser.parse_args()
    if (args.size < 32 or args.size % 32 or min(args.batch_size, args.epochs) < 1
            or not all(np.isfinite(rate) and rate > 0 for rate in (args.learning_rate, args.local_rate))
            or len(set(args.rule)) != len(args.rule) or len(set(args.initialization)) != len(args.initialization)):
        parser.error("Use valid image size, positive training settings and distinct rules and initializers")
    try:
        return run(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
