"""Train, sanity check, and record the directional ResNet baseline."""

import csv
import json
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from baseline import (
    MODEL_VERSION, DirectionalResNet, decode_masks, image_tensor, segmentation_loss,
)
from dataset import DATE_FOLDERS, SPLIT_COUNTS, draw_overlay, index_split, read_mask, read_rgb
from metrics import ChangeMetrics


PREPROCESSING = {
    "date_folders": DATE_FOLDERS,
    "input": "RGB, bilinear resize, scale [0, 255] to [-1, 1]",
    "training_masks": "Independent directions at input resolution, nearest-neighbor resize",
    "scoring": "Bilinear logit resize to native grid, sigmoid threshold, then directional union",
}


def get_samples(root, split):
    samples, missing, _ = index_split(root, split)
    if len(samples) != SPLIT_COUNTS[split] or any(missing.values()):
        raise ValueError(f"Incomplete {split} split. Run the dataset audit.")
    return samples


def load_directions(sample):
    return np.stack((read_mask(sample.new, "label1"), read_mask(sample.demolished, "label2")))


class TrainingPairs(Dataset):
    def __init__(self, samples, size, training):
        self.samples = samples
        self.size = size
        self.training = training

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        before = image_tensor(read_rgb(sample.before), self.size)
        after = image_tensor(read_rgb(sample.after), self.size)
        directions = load_directions(sample)
        if self.training:
            directions = np.stack([
                np.asarray(Image.fromarray(mask).resize(
                    (self.size, self.size), Image.Resampling.NEAREST
                ))
                for mask in directions
            ])
            return before, after, torch.from_numpy(directions).float()
        return before, after, directions, read_mask(sample.binary)


def choose_sanity_pairs(samples, count, seed):
    indices = np.random.default_rng(seed).permutation(len(samples))
    selected = []
    for index in indices:
        sample = samples[index]
        new, demolished = load_directions(sample)
        # Prefer pairs with enough examples of each direction to score separately.
        if new.sum() >= 2500 and demolished.sum() >= 2500:
            selected.append(sample)
            if len(selected) == count:
                return selected
    raise ValueError(f"Could not find {count} training pairs with enough of both labels")


@torch.inference_mode()
def measure(model, batches, device, threshold, check_order=False):
    model.eval()
    scores = ChangeMetrics(directional=True)
    max_swap_error = 0.0
    max_direction_gap = 0.0
    for before, after, directions, reference in batches:
        before, after = before.to(device), after.to(device)
        logits = model(before, after)
        if check_order:
            swapped = model(after, before).flip(dims=(1,))
            max_swap_error = max(max_swap_error, (logits - swapped).abs().max().item())
            max_direction_gap = max(max_direction_gap, (logits[:, 0] - logits[:, 1]).abs().max().item())
        masks, union = decode_masks(logits, reference.shape[-2:], threshold)
        for predicted, target, direction, directional_target in zip(
            union.cpu().numpy(), reference.numpy(), masks.cpu().numpy(), directions.numpy()
        ):
            scores.update(predicted, target, direction, directional_target)
    metrics = scores.compute()
    if check_order:
        metrics.update(swap_max_logit_error=max_swap_error, direction_max_logit_gap=max_direction_gap)
    return metrics


def save_curves(rows, directory, scoring_split):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    graph = Figure(figsize=(9, 4), layout="constrained")
    FigureCanvasAgg(graph)
    loss, score = graph.subplots(1, 2)
    epochs = [row["epoch"] for row in rows]
    loss.plot(epochs, [row["train_loss"] for row in rows], marker=".")
    loss.set(xlabel="Epoch", ylabel="Training loss")
    for field, label in (
        ("changed_f1", "Changed"), ("new_construction_f1", "Construction"),
        ("demolition_f1", "Demolition"),
    ):
        score.plot(epochs, [row[field] for row in rows], marker=".", label=label)
    score.set(xlabel="Epoch", ylabel=f"Pixel F1 ({scoring_split})", ylim=(0, 1))
    score.legend()
    graph.savefig(directory / "learning_curves.png", dpi=140)


@torch.inference_mode()
def save_examples(model, samples, directory, size, threshold, device):
    model.eval()
    for sample in samples[:2]:
        before, after = read_rgb(sample.before), read_rgb(sample.after)
        logits = model(
            image_tensor(before, size).unsqueeze(0).to(device),
            image_tensor(after, size).unsqueeze(0).to(device),
        )
        predicted, _ = decode_masks(logits, (after.height, after.width), threshold)
        target = load_directions(sample)
        for label, directions in (("prediction", predicted[0].cpu().numpy()), ("reference", target)):
            overlay = draw_overlay(after, directions[0], "#35ef87")
            overlay = draw_overlay(overlay, directions[1], "#ff8229")
            overlay.save(directory / f"{sample.split}_{sample.sample_id}_{label}.png")


def train(args, create_run, write_json):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this Python session")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    sanity = args.mode == "overfit"
    epochs = 1 if args.mode == "pilot" else args.epochs
    train_samples = get_samples(args.dataset, "train")
    if sanity:
        train_samples = choose_sanity_pairs(train_samples, args.pairs, args.seed)
    score_samples = train_samples if sanity else get_samples(args.dataset, "val")
    train_data = TrainingPairs(train_samples, args.size, training=True)
    scoring_data = TrainingPairs(score_samples, args.size, training=False)
    if sanity:
        # Reuse exactly the same labelled grids for every optimizer step.
        train_data = list(train_data[index] for index in range(len(train_data)))
        scoring_data = list(scoring_data[index] for index in range(len(scoring_data)))
    generator = torch.Generator().manual_seed(args.seed)
    workers = 0 if sanity else args.workers
    training_batches = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, generator=generator,
        num_workers=workers, timeout=60 if workers else 0,
    )
    scoring_batches = DataLoader(
        scoring_data, batch_size=args.batch_size, num_workers=workers,
        timeout=60 if workers else 0,
    )

    directory = create_run("resnet18", args.mode)
    for name in ("graphs", "examples", "checkpoints"):
        (directory / name).mkdir()
    config = {
        "dataset": str(args.dataset.resolve()), "dataset_release": "S2Looking official splits",
        "training_split": "train", "scoring_split": "train (same pairs)" if sanity else "val",
        "training_pairs": len(train_samples), "scoring_pairs": len(score_samples),
        "sample_ids": [sample.sample_id for sample in train_samples] if sanity else "all split IDs",
        "model_version": MODEL_VERSION, "run_type": args.mode,
        "seed": args.seed, "preprocessing": PREPROCESSING, "size": args.size,
        "batch_size": args.batch_size, "epochs": epochs, "target_full_epochs": args.epochs,
        "optimizer": "AdamW", "learning_rate": args.learning_rate, "weight_decay": 0.01,
        "loss": "binary cross-entropy plus soft Dice, averaged over independent directions",
        "threshold": args.threshold, "threshold_protocol": "fixed at configuration before scoring",
        "checkpoint_source": "locally trained from random initialization",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": str(torch.__version__), "workers": workers,
        "torch_threads": args.threads,
    }
    write_json(directory / "config.json", config)
    started = perf_counter()
    summary = {"status": "running", "run_type": args.mode, "checkpoint_source": config["checkpoint_source"]}
    write_json(directory / "summary.json", summary)
    print(f"Run: {directory}", flush=True)

    model = DirectionalResNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    rows = []
    best_f1 = -1.0
    best_path = directory / "checkpoints" / "best.pt"
    try:
        with (directory / "history.csv").open("w", newline="", encoding="utf-8") as history:
            for epoch in range(1, epochs + 1):
                model.train()
                start = perf_counter()
                loss_total = 0.0
                for step, (before, after, target) in enumerate(training_batches, start=1):
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(before.to(device), after.to(device))
                    loss = segmentation_loss(logits, target.to(device))
                    loss.backward()
                    optimizer.step()
                    loss_total += loss.item() * before.shape[0]
                    if not sanity and step % 100 == 0:
                        print(f"Epoch {epoch}/{epochs} step {step}/{len(training_batches)}", flush=True)
                train_seconds = perf_counter() - start
                start = perf_counter()
                metrics = measure(model, scoring_batches, device, args.threshold, sanity)
                score_seconds = perf_counter() - start
                row = {
                    "epoch": epoch, "optimizer_steps": len(training_batches),
                    "train_loss": loss_total / len(train_samples),
                    "train_seconds": train_seconds, "scoring_seconds": score_seconds, **metrics,
                }
                if not rows:
                    writer = csv.DictWriter(history, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                history.flush()
                rows.append(row)
                if metrics["changed_f1"] > best_f1:
                    best_f1 = metrics["changed_f1"]
                    checkpoint_temp = best_path.with_suffix(".pt.tmp")
                    torch.save({"model": model.state_dict(), "config": config, "epoch": epoch}, checkpoint_temp)
                    checkpoint_temp.replace(best_path)
                    summary.update(best_epoch=epoch, metrics=metrics, checkpoint=str(best_path))
                if epoch == 1 or epoch % 10 == 0 or not sanity:
                    print(f"Epoch {epoch}/{epochs} loss={row['train_loss']:.4f} "
                          f"F1={best_f1:.4f} (best) new={metrics['new_construction_f1']:.4f} "
                          f"demolition={metrics['demolition_f1']:.4f}", flush=True)
                if sanity and sanity_passes(summary["metrics"], args.sanity_f1):
                    break
        save_curves(rows, directory / "graphs", config["scoring_split"])
        model.load_state_dict(torch.load(best_path, weights_only=True, map_location=device)["model"])
        save_examples(model, score_samples, directory / "examples", args.size, args.threshold, device)
        summary["status"] = "passed" if sanity else "completed"
        if sanity and not sanity_passes(summary["metrics"], args.sanity_f1):
            summary["status"] = "sanity_target_not_met"
        if args.mode == "pilot":
            epoch_seconds = rows[0]["train_seconds"] + rows[0]["scoring_seconds"]
            summary.update(
                measured_epoch_seconds=epoch_seconds,
                estimated_full_seconds=epoch_seconds * args.epochs,
                within_two_hour_budget=epoch_seconds * args.epochs <= 7200,
            )
    except BaseException as error:
        summary.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                       error=str(error))
        raise
    finally:
        summary.update(seconds=perf_counter() - started, epochs_measured=len(rows))
        write_json(directory / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 1 if summary["status"] == "sanity_target_not_met" else 0


def sanity_passes(metrics, minimum_f1):
    return (
        metrics["new_construction_f1"] >= minimum_f1
        and metrics["demolition_f1"] >= minimum_f1
        and metrics["swap_max_logit_error"] < 1e-4
        and metrics["direction_max_logit_gap"] > 1e-3
    )
