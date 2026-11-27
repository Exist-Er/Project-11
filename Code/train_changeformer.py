"""Fine-tune the published ChangeFormer on one S2Looking change direction."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

from mmengine.config import Config
from mmengine.registry import DefaultScope
import numpy as np
from opencd.registry import MODELS
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from baseline import resize_logits
from dataset import read_mask, read_rgb
from evaluation import checkpoint_digest
from run_utils import DATASET, ROOT, create_run, write_json
from metrics import PixelMetrics
from training import get_samples


ASSETS = ROOT / "Models" / "ChangeFormer"
MODEL_CONFIG = ASSETS / "changeformer_mit-b0_512x512_1M_s2looking.py"
DIRECTIONS = {
    "construction": ("new", "label1", "new_construction"),
    "demolition": ("demolished", "label2", "demolition"),
}


def target_mask(sample, direction):
    attribute, folder, _ = DIRECTIONS[direction]
    return read_mask(getattr(sample, attribute), folder)


def image_pair(before, after, size):
    images = [
        np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR))
        for image in (after, before)
    ]
    # Preserve the published checkpoint's Image1 / Image2 input order.
    return torch.from_numpy(np.concatenate(images, axis=2).transpose(2, 0, 1))


def build_model(config_path):
    model_config = Config.fromfile(str(config_path)).model
    model_config.pretrained = None
    with DefaultScope.overwrite_default_scope("opencd"):
        return MODELS.build(model_config)


class DirectionPairs(Dataset):
    def __init__(self, samples, direction, size, training):
        self.samples = samples
        self.direction = direction
        self.size = size
        self.training = training

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        pair = image_pair(read_rgb(sample.before), read_rgb(sample.after), self.size)
        target = target_mask(sample, self.direction)
        if self.training:
            target = np.asarray(Image.fromarray(target).resize((self.size, self.size), Image.Resampling.NEAREST))
        return pair, torch.from_numpy(target.copy())


def smoke_samples(samples, direction):
    selected = []
    for sample in samples:
        if target_mask(sample, direction).sum() >= 1024:
            selected.append(sample)
            if len(selected) == 2:
                return selected
    raise ValueError(f"Could not find two positive {direction} samples")


def normalized_logits(model, images, device):
    images = images.to(device, dtype=torch.float32)
    preprocessor = model.data_preprocessor
    images = (images - preprocessor.mean) / preprocessor.std
    return model(images, mode="tensor")


@torch.inference_mode()
def score(model, batches, device, direction):
    model.eval()
    meter = PixelMetrics()
    for images, target in batches:
        logits = normalized_logits(model, images, device)
        predicted = resize_logits(logits, target.shape[-2:]).argmax(dim=1).bool().cpu().numpy()
        for mask, reference in zip(predicted, target.numpy()):
            meter.update(mask, reference)
    metrics = meter.compute()
    prefix = DIRECTIONS[direction][2]
    metrics[f"{prefix}_f1"] = metrics.pop("changed_f1")
    metrics[f"{prefix}_precision"] = metrics["precision"]
    return metrics


def train(args, device):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    training_samples = get_samples(args.dataset, "train")
    validation_samples = get_samples(args.dataset, "val")
    if args.smoke:
        training_samples = smoke_samples(training_samples, args.direction)
        validation_samples = smoke_samples(validation_samples, args.direction)
    train_batches = DataLoader(
        DirectionPairs(training_samples, args.direction, args.size, training=True),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
    )
    val_batches = DataLoader(
        DirectionPairs(validation_samples, args.direction, args.size, training=False),
        batch_size=1, num_workers=args.workers,
    )
    model_name = f"changeformer-mit-b0-{args.direction}"
    directory = create_run(model_name, "train-smoke" if args.smoke else "finetune")
    source = ASSETS / "changeformer.pth"
    config = {
        **vars(args), "dataset": str(args.dataset.resolve()), "model": model_name,
        "scoring_split": "val", "training_pairs": len(training_samples),
        "validation_pairs": len(validation_samples), "target": DIRECTIONS[args.direction][1],
        "initial_checkpoint": str(source), "initial_checkpoint_sha256": checkpoint_digest(source),
        "model_config": str(MODEL_CONFIG), "model_config_sha256": checkpoint_digest(MODEL_CONFIG),
        "preprocessing": "Image1 then Image2, full-image bilinear resize, Open-CD RGB normalization",
        "loss": "cross-entropy plus foreground soft Dice",
    }
    write_json(directory / "config.json", config)
    began = perf_counter()
    summary = {"status": "running", "checkpoint_source": "Local fine-tuning from published ChangeFormer weights"}
    write_json(directory / "summary.json", summary)
    print(f"Run: {directory}", flush=True)
    try:
        model = build_model(MODEL_CONFIG)
        published = torch.load(source, map_location="cpu")
        model.load_state_dict(published["state_dict"], strict=True)
        del published
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        mixed_precision = device.type == "cuda"
        scaler = torch.cuda.amp.GradScaler(enabled=mixed_precision)
        checkpoint = directory / "best.pth"
        best_f1 = -1.0
        with (directory / "history.csv").open("w", newline="") as history:
            writer = csv.DictWriter(history, fieldnames=(
                "epoch", "train_loss", "train_seconds", "validation_seconds", "direction_f1",
            ))
            writer.writeheader()
            for epoch in range(1, args.epochs + 1):
                model.train()
                train_started = perf_counter()
                total_loss = 0.0
                for step, (images, masks) in enumerate(train_batches, start=1):
                    masks = masks.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, enabled=mixed_precision):
                        logits = resize_logits(normalized_logits(model, images, device), masks.shape[-2:])
                    # Accumulate the pixel-wise Dice terms in FP32 under CUDA AMP.
                    logits = logits.float()
                    foreground = logits.softmax(dim=1)[:, 1]
                    dice = (2 * (foreground * masks).sum() + 1) / (foreground.sum() + masks.sum() + 1)
                    loss = F.cross_entropy(logits, masks.long()) + (1 - dice)
                    value = loss.item()
                    if not np.isfinite(value):
                        raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {step}")
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    total_loss += value * len(images)
                    if step % 100 == 0:
                        print(f"Epoch {epoch}, batch {step}/{len(train_batches)}", flush=True)
                train_seconds = perf_counter() - train_started
                val_started = perf_counter()
                metrics = score(model, val_batches, device, args.direction)
                val_seconds = perf_counter() - val_started
                f1 = metrics[f"{DIRECTIONS[args.direction][2]}_f1"]
                if f1 > best_f1:
                    pending = checkpoint.with_suffix(".tmp")
                    torch.save({"state_dict": model.state_dict(), "direction": args.direction}, pending)
                    pending.replace(checkpoint)
                    best_f1 = f1
                    summary.update(best_epoch=epoch, metrics=metrics, checkpoint=str(checkpoint))
                writer.writerow(dict(epoch=epoch, train_loss=total_loss / len(training_samples),
                                     train_seconds=train_seconds, validation_seconds=val_seconds, direction_f1=f1))
                history.flush()
                summary.update(epochs_measured=epoch, last_epoch_seconds=train_seconds + val_seconds)
                print(f"Epoch {epoch}/{args.epochs} | val F1 {f1:.4f} | train + val {train_seconds + val_seconds:.1f} s", flush=True)
        if args.test:
            test = DataLoader(DirectionPairs(get_samples(args.dataset, "test"), args.direction, args.size, False),
                              batch_size=1, num_workers=args.workers)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu")["state_dict"], strict=True)
            test_dir = create_run(model_name, "evaluate-test")
            write_json(test_dir / "config.json", {**config, "scoring_split": "test", "checkpoint": str(checkpoint)})
            test_started = perf_counter()
            test_metrics = score(model, test, device, args.direction)
            write_json(test_dir / "summary.json", {
                "status": "completed", "checkpoint_source": summary["checkpoint_source"],
                "metrics": test_metrics, "seconds": perf_counter() - test_started,
            })
            print(f"Test results: {test_dir / 'summary.json'}", flush=True)
        summary["status"] = "completed"
    except BaseException as error:
        summary.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise
    finally:
        summary["seconds"] = perf_counter() - began
        if device.type == "cuda":
            summary["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        write_json(directory / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", choices=DIRECTIONS, required=True)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=6e-5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Train and validate on two positive pairs per split")
    mode.add_argument("--test", action="store_true", help="Score the best validation checkpoint on the test split")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.size < 32 or args.size % 32:
        parser.error("Use positive epochs and batch size, nonnegative workers, and a size divisible by 32")
    if args.smoke and args.epochs != 1:
        parser.error("The smoke test runs exactly one epoch")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this session. Run from your GPU terminal.")
    train(args, device)


if __name__ == "__main__":
    main()
