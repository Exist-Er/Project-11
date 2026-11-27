"""Test whether patch singular-value entropy improves frozen ResNet-18 scores."""

import json
from time import perf_counter

import numpy as np

from dataset import SPLIT_COUNTS, index_split, read_mask, read_rgb
from entropy_inference import FEATURE_STAGE, PATCH, PENALTY, directional_scores, entropy_weighted
from evaluation import calibration_threshold, checkpoint_digest
from inference import Predictor
from metrics import PixelMetrics


RECALL_TOLERANCE = 0.02
THRESHOLDS = np.arange(1, 201, dtype=np.float32) / 200


def maps(predictor, sample):
    before, after = read_rgb(sample.before), read_rgb(sample.after)
    reference = read_mask(sample.binary)
    if (after.height, after.width) != reference.shape:
        raise ValueError(f"{sample.sample_id}: image and annotation grids differ")
    probabilities, entropy = directional_scores(predictor, before, after)
    return probabilities.max(axis=0), entropy, reference


def run(args, root, create_run, write_json):
    samples, missing, _ = index_split(args.dataset, "val")
    if len(samples) != SPLIT_COUNTS["val"] or any(missing.values()):
        raise ValueError("Incomplete S2Looking validation split")
    if not 2 <= args.pairs <= len(samples):
        raise ValueError("--pairs must be between 2 and the validation split size")
    selected = np.random.default_rng(args.seed).choice(len(samples), args.pairs, replace=False)
    cut = args.pairs // 2
    calibration = [samples[index] for index in selected[:cut]]
    evaluation = [samples[index] for index in selected[cut:]]

    manifest = json.loads((root / "Code" / "reviewer_models.json").read_text())
    run_id = args.checkpoint_run or next(iter(manifest["resnet18"]), None)
    calibration_run = manifest["resnet18"].get(run_id)
    if not calibration_run:
        raise ValueError("Choose a calibrated ResNet-18 run from reviewer_models.json")
    checkpoint = root / "Runs" / run_id / "checkpoints" / "best.pt"
    calibration_summary = root / "Runs" / calibration_run / "summary.json"
    digest = checkpoint_digest(checkpoint)
    baseline_threshold = calibration_threshold(calibration_summary, args.dataset, digest)
    predictor = Predictor(checkpoint, args.device)
    directory = create_run("phyunfold-inspired", "entropy-val")
    write_json(directory / "config.json", {
        "split": "val", "dataset": str(args.dataset.resolve()), "seed": args.seed,
        "filter_calibration_ids": [sample.sample_id for sample in calibration],
        "evaluation_ids": [sample.sample_id for sample in evaluation],
        "checkpoint": str(checkpoint), "checkpoint_sha256": digest,
        "baseline_calibration": str(calibration_summary), "baseline_threshold": baseline_threshold,
        "device": str(predictor.device), "input_size": predictor.config["size"],
        "feature_stage": FEATURE_STAGE, "patch_side": PATCH, "penalty": PENALTY,
        "threshold_grid": THRESHOLDS.tolist(), "recall_tolerance": RECALL_TOLERANCE,
        "paper": "https://arxiv.org/abs/2603.19566",
    })
    print(f"Run: {directory}", flush=True)
    started = perf_counter()
    counts = np.zeros((2, len(THRESHOLDS) + 1), dtype=np.int64)
    baseline = PixelMetrics()
    for sample in calibration:
        scores, entropy, target = maps(predictor, sample)
        baseline.update(scores >= baseline_threshold, target)
        weighted = entropy_weighted(scores, entropy)
        bins = np.searchsorted(THRESHOLDS, weighted, side="right")
        for index, region in enumerate((target, ~target)):
            counts[index] += np.bincount(bins[region], minlength=counts.shape[1])
    if baseline.tp + baseline.fn == 0:
        raise ValueError("The filter calibration subset has no annotated change pixels")
    true_positives, false_positives = counts[:, ::-1].cumsum(axis=1)[:, -2::-1]
    best = min(range(len(THRESHOLDS)),
               key=lambda i: (abs(int(true_positives[i]) - baseline.tp), false_positives[i], -i))
    filter_threshold = float(THRESHOLDS[best])

    meters = {"baseline": PixelMetrics(), "entropy": PixelMetrics()}
    entropy_totals = np.zeros(2)
    per_pair = {}
    for sample in evaluation:
        scores, entropy, target = maps(predictor, sample)
        original = scores >= baseline_threshold
        weighted = entropy_weighted(scores, entropy)
        enhanced = weighted >= filter_threshold
        counts_for_pair = {}
        for key, predicted in (("baseline", original), ("entropy", enhanced)):
            meters[key].update(predicted, target)
            counts_for_pair[key] = {
                "true_positive_pixels": int(np.count_nonzero(predicted & target)),
                "false_positive_pixels": int(np.count_nonzero(predicted & ~target)),
                "false_negative_pixels": int(np.count_nonzero(~predicted & target)),
            }
        entropy_totals += (entropy[original & target].sum(dtype=np.float64),
                           entropy[original & ~target].sum(dtype=np.float64))
        per_pair[sample.sample_id] = counts_for_pair
    baseline_eval = meters["baseline"]
    if baseline_eval.tp + baseline_eval.fn == 0:
        raise ValueError("The evaluation subset has no annotated change pixels")
    methods = {key: dict(meter.compute(), false_positive_pixels=meter.fp,
                         false_positive_pixels_per_pair=meter.fp / meter.pairs)
               for key, meter in meters.items()}
    recall_gap = methods["entropy"]["recall"] - methods["baseline"]["recall"]
    comparable = abs(recall_gap) <= RECALL_TOLERANCE
    improved = meters["entropy"].fp < baseline_eval.fp
    means = [float(total / count) if count else None
             for total, count in zip(entropy_totals, (baseline_eval.tp, baseline_eval.fp))]
    summary = {
        "status": "completed", "seconds": perf_counter() - started,
        "checkpoint_source": "Frozen calibrated ResNet-18 with PhyUnfold-inspired entropy",
        "metrics": methods["entropy"], "methods": methods, "filter_threshold": filter_threshold,
        "filter_calibration_recall": int(true_positives[best]) / (baseline.tp + baseline.fn),
        "baseline_calibration_subset_recall": baseline.compute()["recall"],
        "recall_gap": recall_gap, "recall_comparable": comparable,
        "verdict": ("fewer false-positive pixels" if improved else "no false-positive reduction")
        if comparable else "recall gap exceeds tolerance",
        "baseline_true_positive_mean_entropy": means[0], "baseline_false_positive_mean_entropy": means[1],
    }
    write_json(directory / "per-pair.json", per_pair)
    write_report(directory / "report.md", summary, baseline_threshold, len(calibration), len(evaluation))
    write_json(directory / "summary.json", summary)
    print(f"{summary['verdict']}. Results: {directory / 'report.md'}", flush=True)
    return 0


def write_report(path, report, baseline_threshold, calibration_pairs, evaluation_pairs):
    calibration_recall = report["filter_calibration_recall"]
    target_recall = report["baseline_calibration_subset_recall"]
    gap = report["recall_gap"]
    lines = [
        "# PhyUnfold-inspired entropy pilot", "",
        f"Frozen ResNet-18 on S2Looking validation. {calibration_pairs} pairs selected the entropy threshold "
        f"and {evaluation_pairs} disjoint pairs scored both methods. The test split was unused.", "",
        f"Each {PATCH} × {PATCH} patch in the layer1 feature difference is scored by normalized singular-value "
        f"entropy. The binary score is multiplied by `1 − {PENALTY} × (1 − entropy)`. This tests the "
        "entropy cue alone. [PhyUnfold-Net paper](https://arxiv.org/abs/2603.19566)", "",
        f"The filter threshold was {report['filter_threshold']:.3f}, giving {calibration_recall:.2%} "
        f"recall on the calibration subset against the baseline's {target_recall:.2%}.", "",
        "| Method | Precision | Recall | F1 | IoU | False-positive pixels per pair |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("baseline", f"ResNet-18 ({baseline_threshold:.2f})"), ("entropy", "ResNet-18 + entropy")):
        scores = report["methods"][key]
        lines.append(f"| {label} | {scores['precision']:.2%} | {scores['recall']:.2%} | "
                     f"{scores['changed_f1']:.2%} | {scores['iou']:.2%} | "
                     f"{scores['false_positive_pixels_per_pair']:,.1f} |")
    lines.extend(["", f"Evaluation recall gap was {gap * 100:+.2f} percentage points. "
                  f"The preset tolerance was ±{RECALL_TOLERANCE * 100:g} points.",
                  f"**Result — {report['verdict']}.**", "",
                  "The mean normalized entropy among baseline-positive pixels was "
                  + " versus ".join("unavailable" if value is None else f"{value:.3f}" for value in (
                      report["baseline_true_positive_mean_entropy"], report["baseline_false_positive_mean_entropy"]))
                  + " for true positives and false positives, respectively."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
