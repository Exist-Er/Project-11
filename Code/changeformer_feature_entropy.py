"""Binary ChangeFormer comparison of plain, constant-gated and entropy-gated features."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from baseline import resize_logits
from changeformer_entropy_pilot import alert_counts
from dataset import read_mask, read_rgb
from entropy_inference import PATCH, patch_entropy
from evaluation import checkpoint_digest
from run_utils import DATASET, create_run, write_json
from metrics import PixelMetrics
from train_changeformer import ASSETS, MODEL_CONFIG, build_model, image_pair, normalized_logits
from training import get_samples


VARIANTS = ("plain", "constant", "entropy")
CHANNELS = (32, 64, 160, 256)
THRESHOLDS = np.arange(1, 200, dtype=np.float32) / 200
RECALL_TOLERANCE = 0.02
PUBLISHED_SHA256 = "94b80c2f367bd0dfaa8464d4e02706a39b3fc57fe8e93cf158abd5def68f8848"


class ResidualCorrection(nn.Module):
    def __init__(self, channels, use_entropy):
        super().__init__()
        self.use_entropy = use_entropy
        self.correction = nn.Sequential(nn.Conv2d(channels, 16, 3, padding=1),
                                        nn.GELU(), nn.Conv2d(16, channels * 2, 1))
        nn.init.normal_(self.correction[-1].weight, std=0.001)
        nn.init.zeros_(self.correction[-1].bias)
        self.gate = nn.Conv2d(1, 1, 1)
        nn.init.ones_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -0.5)

    def context(self, difference):
        if self.use_entropy:
            # SVD supplies a fixed cue. The residual and gate still learn from segmentation loss.
            tiles = torch.cat([patch_entropy(delta) for delta in difference.detach()])
            return resize_logits(tiles.to(device=difference.device), difference.shape[-2:])
        return torch.full_like(difference[:, :1], 0.5, dtype=torch.float32)

    def forward(self, fused, difference):
        correction = self.correction(difference)
        gate = self.gate(self.context(difference)).sigmoid().to(correction.dtype)
        return fused + gate * correction


class CorrectedNeck(nn.Module):
    def __init__(self, original, variant, stages):
        super().__init__()
        if original.policy != "concat":
            raise ValueError("The correction expects the published concatenation neck")
        self.original = original
        self.stages = stages
        self.blocks = nn.ModuleList(ResidualCorrection(CHANNELS[stage - 1], variant == "entropy")
                                    for stage in stages)

    def forward(self, first, second):
        features = list(self.original(first, second))
        for stage, block in zip(self.stages, self.blocks):
            index = stage - 1
            output_index = self.original.out_indices.index(index)
            # Checkpoint order is after then before (Image1, Image2).
            features[output_index] = block(features[output_index], first[index] - second[index])
        return tuple(features)


class BinaryPairs(Dataset):
    def __init__(self, samples, size, training=False):
        self.samples = samples
        self.size = size
        self.training = training

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        pair = image_pair(read_rgb(sample.before), read_rgb(sample.after), self.size)
        label = read_mask(sample.binary)
        if self.training:
            label = np.asarray(Image.fromarray(label).resize((self.size, self.size), Image.Resampling.NEAREST))
        return pair, torch.from_numpy(label.copy())


def setup(variant, stages, weights, device, seed):
    torch.manual_seed(seed)
    model = build_model(MODEL_CONFIG)
    model.load_state_dict(weights, strict=True)
    if variant != "plain":
        model.neck = CorrectedNeck(model.neck, variant, stages)
    torch.manual_seed(seed)
    return model.to(device)


def logits_for(model, images, labels, device):
    return resize_logits(normalized_logits(model, images, device), labels.shape[-2:]).float()


def loss_for(logits, labels):
    foreground = logits.softmax(dim=1)[:, 1]
    dice = (2 * (foreground * labels).sum() + 1) / (foreground.sum() + labels.sum() + 1)
    return F.cross_entropy(logits, labels.long()) + 1 - dice


def training_step(model, optimizer, images, labels, device):
    optimizer.zero_grad(set_to_none=True)
    labels = labels.to(device)
    loss = loss_for(logits_for(model, images, labels, device), labels)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss")
    loss.backward()
    optimizer.step()
    return loss.item()


def smoke(args, weights, samples, device, directory):
    examples = []
    for sample in samples:
        if read_mask(sample.binary).sum() >= 4000:
            examples.append(sample)
            if len(examples) == 2:
                break
    if len(examples) != 2:
        raise ValueError("Smoke test requires two positive training pairs")
    images, labels = next(iter(DataLoader(BinaryPairs(examples, args.size, training=True), batch_size=2)))
    labels = labels.to(device)
    if not all(mask.any() for mask in labels):
        raise ValueError("Smoke pair labels vanished during resizing")
    model = setup("plain", args.stages, weights, device, args.seed).eval()
    with torch.no_grad():
        original = logits_for(model, images, labels, device)
    torch.manual_seed(args.seed)
    model.neck = CorrectedNeck(model.neck, "entropy", args.stages).to(device)
    probes = []
    def check_block(block, inputs, output):
        fused, delta = inputs
        with torch.no_grad():
            entropy = block.context(delta)
        assert output.shape == fused.shape
        assert entropy.shape == (len(images), 1, *delta.shape[-2:])
        assert torch.isfinite(entropy).all() and ((entropy >= 0) & (entropy <= 1)).all()
        probes.append({"difference": list(delta.shape), "concatenated": list(fused.shape),
                       "corrected": list(output.shape), "entropy": list(entropy.shape),
                       "entropy_range": [entropy.min().item(), entropy.max().item()]})

    handles = [block.register_forward_hook(check_block) for block in model.neck.blocks]
    try:
        first = logits_for(model, images, labels, device)
        assert first.shape == (len(images), 2, *labels.shape[-2:]) and torch.isfinite(first).all()
        assert len(probes) == len(handles)
    finally:
        for handle in handles:
            handle.remove()
    first_loss = loss_for(first, labels)
    assert torch.isfinite(first_loss)
    first_loss.backward()
    norms = {}
    for name, parameter in model.neck.blocks.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all() or not parameter.grad.any():
            raise ValueError(f"Smoke test received no finite nonzero gradient for {name}")
        norms[name] = parameter.grad.norm().item()
    initial_delta = (original - first.detach()).abs().mean().item()
    assert initial_delta < 0.05
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()
    history = [training_step(model, optimizer, images, labels, device) for _ in range(args.smoke_steps)]
    model.eval()
    with torch.no_grad():
        last = logits_for(model, images, labels, device)
        last_loss = loss_for(last, labels).item()
    before, after = first.detach().argmax(1), last.argmax(1)
    changed = int((before != after).sum())
    assert last_loss < first_loss.item() and changed and after.any()
    for index, sample in enumerate(examples):
        for name, masks in (("initial", before), ("overfit", after), ("label", labels)):
            Image.fromarray(masks[index].byte().cpu().numpy() * 255).save(directory / f"{sample.sample_id}_{name}.png")
    return {"sample_ids": [sample.sample_id for sample in examples], "feature_shapes": probes,
            "logit_shape": list(first.shape), "initial_logit_mae_vs_plain": initial_delta,
            "gradient_norms": norms, "initial_loss": first_loss.item(), "final_loss": last_loss,
            "training_loss": history, "changed_mask_pixels": changed}


@torch.inference_mode()
def score_pairs(model, samples, args, device):
    model.eval()
    for sample, (images, labels) in zip(samples, DataLoader(BinaryPairs(samples, args.size), batch_size=1)):
        logits = logits_for(model, images, labels, device)
        scores = logits.softmax(dim=1)[0, 1].cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite validation scores for {sample.sample_id}")
        yield sample, scores, labels[0].numpy()


def threshold_counts(model, samples, args, device):
    histogram = np.zeros((2, len(THRESHOLDS) + 1), dtype=np.int64)
    for _, scores, target in score_pairs(model, samples, args, device):
        bins = np.searchsorted(THRESHOLDS, scores, side="right")
        for index, area in enumerate((target, ~target)):
            histogram[index] += np.bincount(bins[area], minlength=histogram.shape[1])
    total = int(histogram[0].sum())
    if not total:
        raise ValueError("Calibration subset has no positive pixels")
    tp, fp = histogram[:, ::-1].cumsum(axis=1)[:, -2::-1]
    return tp / total, fp, 2 * tp / (tp + fp + total)


def compare_variants(args, weights, train, cal, evaluation, device, directory):
    results = {}
    recall_target = None
    for variant in VARIANTS:
        print(f"Training {variant}", flush=True)
        target_dir = directory / variant
        target_dir.mkdir()
        model = setup(variant, args.stages, weights, device, args.seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        loader = DataLoader(BinaryPairs(train, args.size, training=True), batch_size=args.batch_size,
                            shuffle=True, generator=torch.Generator().manual_seed(args.seed))
        with (target_dir / "history.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["epoch", "train_loss"])
            for epoch in range(1, args.epochs + 1):
                model.train()
                total = sum(len(images) * training_step(model, optimizer, images, labels, device)
                            for images, labels in loader)
                writer.writerow([epoch, total / len(train)])
                print(f"{variant} epoch {epoch}: loss {total / len(train):.4f}", flush=True)
        recall, fp, f1 = threshold_counts(model, cal, args, device)
        if variant == "plain":
            index = int(f1.argmax())
            recall_target = float(recall[index])
        else:
            index = min(range(len(THRESHOLDS)), key=lambda i: (abs(recall[i] - recall_target), fp[i], -f1[i]))
        threshold = float(THRESHOLDS[index])
        meter = PixelMetrics()
        false_regions = 0
        per_pair = {}
        for pair_index, (sample, scores, label) in enumerate(score_pairs(model, evaluation, args, device)):
            mask = scores >= threshold
            meter.update(mask, label)
            regions = alert_counts(mask, label)
            false_regions += regions
            per_pair[sample.sample_id] = {"false_positive_pixels": int(np.count_nonzero(mask & ~label)),
                                         "false_positive_regions": regions}
            if pair_index < 4:
                for name, pixels in (("prediction", mask), ("false-positive", mask & ~label), ("label", label)):
                    Image.fromarray(pixels.astype(np.uint8) * 255).save(target_dir / f"{sample.sample_id}_{name}.png")
        if not meter.true_area:
            raise ValueError("Evaluation subset has no positive pixels")
        torch.save({"state_dict": model.state_dict(), "variant": variant, "stages": args.stages,
                    "threshold": threshold, "input_size": args.size}, target_dir / "final.pth")
        write_json(target_dir / "per-pair.json", per_pair)
        results[variant] = dict(meter.compute(), threshold=threshold, calibration_recall=float(recall[index]),
                                calibration_f1=float(f1[index]), false_positive_pixels=meter.fp,
                                false_positive_regions=false_regions)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--mode", choices=("smoke", "compare"), required=True)
    parser.add_argument("--stages", nargs="+", type=int, choices=range(1, 5), default=[1])
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-pairs", type=int, default=64)
    parser.add_argument("--validation-pairs", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=6e-5)
    parser.add_argument("--smoke-steps", type=int, default=16)
    args = parser.parse_args()
    if (args.size < 32 or args.size % max(32, PATCH * 2 ** (max(args.stages) + 1))
            or len(set(args.stages)) != len(args.stages) or min(args.batch_size, args.epochs, args.train_pairs, args.smoke_steps) < 1
            or args.validation_pairs < 2 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("Check unique stages, compatible size, positive training budget and at least two validation pairs")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(4)
    train = get_samples(args.dataset, "train")
    cal, evaluation = [], []
    if args.mode == "compare":
        validation = get_samples(args.dataset, "val")
        if args.train_pairs > len(train) or args.validation_pairs > len(validation):
            parser.error("Requested more pairs than the available split")
        rng = np.random.default_rng(args.seed)
        train = [train[i] for i in rng.choice(len(train), args.train_pairs, replace=False)]
        selected = [validation[i] for i in rng.choice(len(validation), args.validation_pairs, replace=False)]
        cut = len(selected) // 2
        cal, evaluation = selected[:cut], selected[cut:]
    source = ASSETS / "changeformer.pth"
    digest = checkpoint_digest(source)
    if digest != PUBLISHED_SHA256:
        parser.error("The checkpoint does not match the published weights pinned for this experiment")
    # The pinned publisher file includes an MMEngine HistoryBuffer.
    weights = torch.load(source, map_location="cpu", weights_only=False)["state_dict"]
    directory = create_run("changeformer-feature-entropy", args.mode)
    print(f"Run: {directory}", flush=True)
    write_json(directory / "config.json", {
        **vars(args), "dataset": str(args.dataset.resolve()), "device": str(device),
        "split": "val" if args.mode == "compare" else "train",
        "checkpoint": str(source), "checkpoint_sha256": digest,
        "model_config_sha256": checkpoint_digest(MODEL_CONFIG), "patch_side": PATCH,
        "target": "binary label", "preprocessing": "Image1 then Image2, square bilinear RGB resize and Open-CD normalization",
        "entropy_gradient": "detached SVD cue", "gate_control": 0.5, "hidden_channels": 16,
        "loss": "cross-entropy plus foreground Dice", "optimizer": "AdamW",
        "smoke_learning_rate": 3e-4, "threshold_grid": THRESHOLDS.tolist(),
        "recall_tolerance": RECALL_TOLERANCE,
        "training_ids": [sample.sample_id for sample in train] if cal else [],
        "calibration_ids": [sample.sample_id for sample in cal],
        "evaluation_ids": [sample.sample_id for sample in evaluation],
    })
    start = perf_counter()
    if args.mode == "smoke":
        result = {"smoke": smoke(args, weights, train, device, directory)}
        details = result["smoke"]
        print(f"Smoke passed: loss {details['initial_loss']:.4f} to {details['final_loss']:.4f}; "
              f"{details['changed_mask_pixels']} mask pixels changed", flush=True)
    else:
        methods = compare_variants(args, weights, train, cal, evaluation, device, directory)
        constant, entropy = (methods[key] for key in ("constant", "entropy"))
        recall_gap = entropy["recall"] - constant["recall"]
        comparable = abs(recall_gap) <= RECALL_TOLERANCE
        improved = (comparable and entropy["false_positive_regions"] < constant["false_positive_regions"]
                    and entropy["false_positive_pixels"] < constant["false_positive_pixels"]
                    and entropy["recall"] >= constant["recall"])
        result = {"methods": methods, "metrics": entropy, "recall_gap_vs_constant": recall_gap,
                  "comparable_recall_vs_constant": comparable, "entropy_beats_constant": improved}
        write_report(directory / "report.md", args, methods, recall_gap, comparable, improved)
    write_json(directory / "summary.json", {"status": "completed", "seconds": perf_counter() - start, **result})


def write_report(path, args, methods, recall_gap, comparable, improved):
    lines = [
        "# ChangeFormer feature correction comparison", "",
        f"Corrected MiT stages {', '.join(map(str, args.stages))}. All variants started from the published "
        f"checkpoint and used {args.train_pairs} S2Looking training pairs for {args.epochs} epoch(s).",
        "The corrections use the same architecture and initialization. The gate receives either 0.5 everywhere "
        "or normalized patch entropy. SVD is detached from backpropagation.", "",
        "Plain ChangeFormer selected its threshold by calibration F1. The other two thresholds matched "
        "its calibration recall as closely as possible. Metrics below use separate validation pairs "
        "and the original label grid. The test split was unused.", "",
        "| Variant | Threshold | Calibration recall | Precision | Recall | F1 | IoU | False-positive pixels | False-positive regions |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in methods.items():
        lines.append(f"| {name} | {m['threshold']:.3f} | {m['calibration_recall']:.2%} | {m['precision']:.2%} | "
                     f"{m['recall']:.2%} | {m['changed_f1']:.2%} | {m['iou']:.2%} | "
                     f"{m['false_positive_pixels']:,} | {m['false_positive_regions']} |")
    lines.extend(["", "False-positive regions are 8-connected predictions with zero overlap with the binary label.",
                  f"Entropy recall differs from the constant gate by {recall_gap * 100:+.2f} percentage points. "
                  f"Comparable within ±{RECALL_TOLERANCE * 100:g} points: {'yes' if comparable else 'no'}.",
                  f"Entropy reduced both false-positive measures while retaining at least the constant gate's recall: "
                  f"{'yes' if improved else 'no'}.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
