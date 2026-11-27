"""Evaluate local checkpoints and exported binary masks on S2Looking's native grid."""

import hashlib
import json
from time import perf_counter

import numpy as np
from PIL import Image

from dataset import SPLIT_COUNTS, draw_overlay, index_split, read_mask, read_rgb
from metrics import ChangeMetrics


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calibration_threshold(path, dataset, digest):
    calibration = json.loads(path.read_text())
    threshold = calibration.get("threshold")
    if (calibration.get("split") != "val" or calibration.get("status") != "completed"
            or calibration.get("checkpoint_sha256") != digest
            or calibration.get("dataset") != str(dataset.resolve())
            or not isinstance(threshold, (float, int)) or not 0 < threshold < 1):
        raise ValueError("Calibration must come from validation on this dataset and checkpoint")
    return threshold


def evaluate(args, create_run, write_json):
    samples, missing, _ = index_split(args.dataset, args.split)
    if len(samples) != SPLIT_COUNTS[args.split] or any(missing.values()):
        raise ValueError(f"Incomplete {args.split} split. Run the dataset audit.")

    predictor = None
    digest = None
    if args.checkpoint:
        from baseline import resize_logits
        from inference import Predictor

        predictor = Predictor(args.checkpoint, args.device)
        digest = checkpoint_digest(args.checkpoint)
        if predictor.config["run_type"] == "overfit":
            raise ValueError("Use a pilot or baseline checkpoint for held-out evaluation")
        model = "resnet18"
        if args.split == "val":
            thresholds = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70)
        else:
            if not args.calibration:
                raise ValueError("Test evaluation requires a validation calibration summary")
            thresholds = (calibration_threshold(args.calibration, args.dataset, digest),)
        provenance = {
            "result_type": "local_retraining", "checkpoint_source": predictor.config["checkpoint_source"],
            "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": digest,
            "preprocessing": predictor.config["preprocessing"], "device": str(predictor.device),
            "threshold_protocol": "Maximum binary F1 over fixed validation threshold grid",
        }
    else:
        if not args.metadata or not args.model:
            raise ValueError("External masks require --model and --metadata")
        model = args.model
        if not model or any(not (character.isalnum() or character in "-_") for character in model):
            raise ValueError("Model name may contain letters, numbers, hyphens and underscores")
        provenance = json.loads(args.metadata.read_text())
        required = {"result_type", "checkpoint_source", "preprocessing", "threshold_protocol"}
        if not isinstance(provenance, dict) or not all(provenance.get(key) for key in required):
            raise ValueError("Metadata requires result_type, checkpoint_source, preprocessing and threshold_protocol")
        if provenance["result_type"] not in {"local_published_weights", "local_retraining"}:
            raise ValueError("External predictions must come from a local run")
        if provenance.get("split", args.split) != args.split:
            raise ValueError("External metadata split does not match the requested split")
        if provenance.get("status", "completed") != "completed":
            raise ValueError("External export has not completed")
        expected = {sample.sample_id for sample in samples}
        exported = {path.stem for path in args.predictions.glob("*.png") if path.is_file()}
        if missing_ids := expected - exported:
            raise ValueError(f"Missing {len(missing_ids)} predictions, e.g. {sorted(missing_ids)[:5]}")
        if extra_ids := exported - expected:
            raise ValueError(f"Unexpected {len(extra_ids)} predictions, e.g. {sorted(extra_ids)[:5]}")
        thresholds = (None,)

    directory = create_run(model, f"evaluate-{args.split}")
    config = {
        "dataset": str(args.dataset.resolve()), "split": args.split, "model": model,
        "binary_target": "label", "scoring_grid": "original dataset pixels",
        "threshold_candidates": thresholds, "provenance": provenance,
    }
    write_json(directory / "config.json", config)
    print(f"Run: {directory}", flush=True)
    scores = {threshold: ChangeMetrics(directional=predictor is not None) for threshold in thresholds}
    started = perf_counter()
    prediction_seconds = 0.0
    validation_errors = []
    try:
        for sample in samples:
            reference = read_mask(sample.binary)
            if predictor:
                before, after = read_rgb(sample.before), read_rgb(sample.after)
                direction_reference = np.stack((
                    read_mask(sample.new, "label1"), read_mask(sample.demolished, "label2"),
                ))
                start = perf_counter()
                logits = predictor.scores(before, after)
                probabilities = resize_logits(logits, reference.shape).sigmoid()[0].detach().cpu().numpy()
                prediction_seconds += perf_counter() - start
                per_threshold = {}
                for threshold, meter in scores.items():
                    directions = probabilities >= threshold
                    binary = directions.any(axis=0)
                    meter.update(binary, reference, directions, direction_reference)
                    if args.split == "val":
                        per_threshold[threshold] = (
                            int(np.count_nonzero(binary & ~reference)),
                            int(np.count_nonzero(reference & ~binary)),
                        )
                if per_threshold:
                    validation_errors.append((sample, per_threshold))
            else:
                predicted = read_mask(args.predictions / f"{sample.sample_id}.png")
                scores[None].update(predicted, reference)
        by_threshold = {threshold: meter.compute() for threshold, meter in scores.items()}
        selected = max(thresholds, key=lambda threshold: (
            by_threshold[threshold]["changed_f1"], -abs((threshold or 0.5) - 0.5)
        ))
        examples = []
        if validation_errors:
            examples_dir = directory / "examples"
            examples_dir.mkdir()
            for kind, column in (("false_positive", 0), ("false_negative", 1)):
                ranked = sorted(validation_errors, key=lambda row: row[1][selected][column], reverse=True)
                for sample, errors in ranked[:2]:
                    if not errors[selected][column]:
                        continue
                    before, after = read_rgb(sample.before), read_rgb(sample.after)
                    _, binary = predictor.predict(before, after, selected)
                    reference = read_mask(sample.binary)
                    overlay = draw_overlay(after, binary & ~reference, "#ff388b")
                    overlay = draw_overlay(overlay, reference & ~binary, "#65ccff")
                    board = Image.new("RGB", (before.width + 2 * after.width, after.height))
                    for index, image in enumerate((before, after, overlay)):
                        board.paste(image, (index * after.width, 0))
                    example = examples_dir / f"{kind}_{sample.sample_id}.png"
                    board.save(example)
                    examples.append({
                        "id": sample.sample_id, "ranked_by": kind, "path": str(example),
                        "false_positive_pixels": errors[selected][0],
                        "false_negative_pixels": errors[selected][1],
                    })
        summary = {
            "status": "completed", "dataset": str(args.dataset.resolve()), "split": args.split,
            "checkpoint_sha256": digest, "threshold": selected, "metrics": by_threshold[selected],
            "calibration_scores": [{"threshold": t, **by_threshold[t]} for t in thresholds] if args.split == "val" else [],
            "seconds": perf_counter() - started,
            "inference_seconds": prediction_seconds if predictor else None,
            "validation_error_examples": examples,
            "reported_external_inference_seconds": provenance.get("inference_seconds") if not predictor else None,
            "checkpoint_source": provenance["checkpoint_source"], "result_type": provenance["result_type"],
        }
    except BaseException as error:
        write_json(directory / "summary.json", {
            "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            "error": str(error), "seconds": perf_counter() - started,
        })
        raise
    write_json(directory / "summary.json", summary)
    print(json.dumps({**summary, "calibration_scores": len(summary["calibration_scores"])}, indent=2))
    return 0
