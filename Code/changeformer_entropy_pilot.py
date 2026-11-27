"""Evaluate suppression of existing binary ChangeFormer detections on validation."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage
import torch

from baseline import resize_logits
from dataset import SPLIT_COUNTS, index_split, read_mask
from entropy_inference import PATCH, PENALTY, entropy_weighted, patch_entropy
from evaluation import checkpoint_digest
from export_opencd import foreground_scores, load_inferencer
from run_utils import DATASET, ROOT, create_run, write_json
from metrics import PixelMetrics


BASELINE = 0.5
RECALL_BUDGET = 0.01
MAX_RECALL_GAP = 0.02
THRESHOLDS = np.linspace(0, 1, 201, dtype=np.float32)
FILTERS = ("score_only", "entropy")
WEIGHTS = ROOT / "Models" / "ChangeFormer"


@torch.inference_mode()
def score_maps(inferencer, sample, shape):
    features = []
    hook = inferencer.model.backbone.register_forward_hook(
        lambda _module, _inputs, output: features.append(output[0][0])
    )
    try:
        scores = foreground_scores(inferencer, sample, shape)
    finally:
        hook.remove()
    if len(features) != 2 or features[0].shape != features[1].shape:
        raise ValueError(f"{sample.sample_id}: expected two aligned first-stage MiT feature maps")
    entropy = resize_logits(patch_entropy(features[0] - features[1]), shape)[0, 0].numpy()
    return {"score_only": scores, "entropy": entropy_weighted(scores, entropy)}


def alert_counts(prediction, reference):
    # An entire component with no labelled overlap is an unambiguous false alert proxy.
    labels, count = ndimage.label(prediction, structure=np.ones((3, 3), dtype=bool))
    touched = np.bincount(labels[reference], minlength=count + 1)[1:]
    return int(np.count_nonzero(touched == 0))


def run(args):
    samples, missing, _ = index_split(args.dataset, "val")
    if len(samples) != SPLIT_COUNTS["val"] or any(missing.values()):
        raise ValueError("Incomplete S2Looking validation split")
    if not 2 <= args.pairs <= len(samples):
        raise ValueError("--pairs must be between 2 and the validation split size")
    order = np.random.default_rng(args.seed).choice(len(samples), args.pairs, replace=False)
    groups = [[samples[i] for i in indices] for indices in (order[:args.pairs // 2], order[args.pairs // 2:])]
    calibration, evaluation = groups
    torch.set_num_threads(4)
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    inferencer = load_inferencer(args.config, args.checkpoint, device)
    directory = create_run("changeformer-entropy", "entropy-val")
    write_json(directory / "config.json", {
        "split": "val", "dataset": str(args.dataset.resolve()), "seed": args.seed,
        "calibration_ids": [sample.sample_id for sample in calibration],
        "evaluation_ids": [sample.sample_id for sample in evaluation],
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_digest(args.checkpoint),
        "model_config": str(args.config.resolve()), "model_config_sha256": checkpoint_digest(args.config),
        "device": device, "feature_stage": "MiT stage 1 before feature fusion",
        "patch_side": PATCH, "penalty": PENALTY, "baseline_threshold": BASELINE,
        "suppression_only": True, "threshold_grid": THRESHOLDS.tolist(),
        "calibration_recall_budget": RECALL_BUDGET, "maximum_evaluation_recall_gap": MAX_RECALL_GAP,
    })
    print(f"Run: {directory}", flush=True)
    started = perf_counter()
    counts = {key: np.zeros((2, len(THRESHOLDS) + 1), dtype=np.int64) for key in FILTERS}
    total_positives = 0
    for sample in calibration:
        target = read_mask(sample.binary)
        scores = score_maps(inferencer, sample, target.shape)
        original = scores["score_only"] > BASELINE
        total_positives += int(target.sum())
        for key, values in scores.items():
            bins = np.searchsorted(THRESHOLDS, values[original], side="right")
            positive = target[original]
            for index, region in enumerate((positive, ~positive)):
                counts[key][index] += np.bincount(bins[region], minlength=counts[key].shape[1])
    baseline_tp = int(counts["score_only"][0].sum())
    if not baseline_tp:
        raise ValueError("Calibration pairs have no baseline true-positive pixels")
    minimum_tp = max(1, int(np.ceil(baseline_tp - RECALL_BUDGET * total_positives)))
    thresholds, calibration_recall = {}, {}
    for key, histogram in counts.items():
        true_positives, false_positives = histogram[:, ::-1].cumsum(axis=1)[:, -2::-1]
        eligible = np.flatnonzero(true_positives >= minimum_tp)
        best = min(eligible, key=lambda i: (false_positives[i], -true_positives[i], i))
        thresholds[key] = float(THRESHOLDS[best])
        calibration_recall[key] = float(true_positives[best] / total_positives)

    meters = {key: PixelMetrics() for key in ("baseline", *FILTERS)}
    alerts = dict.fromkeys(meters, 0)
    rows = {}
    for sample in evaluation:
        target = read_mask(sample.binary)
        scores = score_maps(inferencer, sample, target.shape)
        original = scores["score_only"] > BASELINE
        masks = {"baseline": original, **{key: original & (values >= thresholds[key]) for key, values in scores.items()}}
        rows[sample.sample_id] = {}
        for key, mask in masks.items():
            pair = PixelMetrics()
            pair.update(mask, target)
            meters[key].update(mask, target)
            false_alerts = alert_counts(mask, target)
            alerts[key] += false_alerts
            rows[sample.sample_id][key] = {
                "true_positive_pixels": pair.tp, "false_positive_pixels": pair.fp,
                "false_negative_pixels": pair.fn, "zero_overlap_components": false_alerts,
            }
    if not meters["baseline"].true_area:
        raise ValueError("Evaluation pairs have no labelled change pixels")
    methods = {key: dict(meter.compute(), false_positive_pixels=meter.fp,
                         zero_overlap_components=alerts[key]) for key, meter in meters.items()}
    baseline_gap = methods["entropy"]["recall"] - methods["baseline"]["recall"]
    control_gap = methods["entropy"]["recall"] - methods["score_only"]["recall"]
    summary = {
        "status": "completed", "seconds": perf_counter() - started,
        "checkpoint_source": "Published binary ChangeFormer with PhyUnfold-inspired entropy",
        "metrics": methods["entropy"], "methods": methods, "thresholds": thresholds,
        "calibration_recall": {"baseline": baseline_tp / total_positives, **calibration_recall},
        "recall_gap_vs_baseline": baseline_gap, "recall_gap_vs_score_only": control_gap,
        "comparable_recall": max(abs(baseline_gap), abs(control_gap)) <= MAX_RECALL_GAP,
    }
    write_json(directory / "per-pair.json", rows)
    write_report(directory / "report.md", summary, len(calibration), len(evaluation))
    write_json(directory / "summary.json", summary)
    print(f"Results: {directory / 'report.md'}", flush=True)


def write_report(path, summary, calibration_pairs, evaluation_pairs):
    names = {"baseline": "Published ChangeFormer", "score_only": "Higher confidence cutoff",
             "entropy": "Entropy-weighted cutoff"}
    lines = [
        "# ChangeFormer entropy suppression pilot", "",
        f"Used {calibration_pairs} S2Looking validation pairs to tune cutoffs and {evaluation_pairs} separate "
        "validation pairs to score them. Both filters can only remove pixels from the published argmax mask. "
        "The test split was unused.", "",
        "The entropy filter weights the foreground probability using 4 × 4 patches of first-stage MiT feature "
        "differences. The confidence-only control isolates the effect of raising the cutoff. Both cutoffs "
        "minimized false-positive pixels within a 1 percentage point recall budget on the calibration pairs.", "",
        "| Method | Cutoff | Calibration recall | Precision | Recall | F1 | IoU | False-positive pixels | Zero-overlap components |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, result in summary["methods"].items():
        cutoff = summary["thresholds"].get(key, BASELINE)
        lines.append(f"| {names[key]} | {cutoff:.3f} | {summary['calibration_recall'][key]:.2%} | "
                     f"{result['precision']:.2%} | {result['recall']:.2%} | {result['changed_f1']:.2%} | "
                     f"{result['iou']:.2%} | {result['false_positive_pixels']:,} | {result['zero_overlap_components']} |")
    lines.extend([
        "", "A zero-overlap component is an 8-connected prediction with no pixels overlapping the reference. "
        "This proxy counts even small fragments.",
        "", f"Entropy recall relative to baseline and confidence-only was "
        f"{summary['recall_gap_vs_baseline'] * 100:+.2f} and "
        f"{summary['recall_gap_vs_score_only'] * 100:+.2f} percentage points, respectively. "
        f"Comparable by the preset ±{MAX_RECALL_GAP * 100:g}-point tolerance: "
        f"{'yes' if summary['comparable_recall'] else 'no'}.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--pairs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--config", type=Path, default=WEIGHTS / "changeformer_mit-b0_512x512_1M_s2looking.py")
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS / "changeformer.pth")
    run(parser.parse_args())
