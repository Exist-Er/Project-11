"""Benchmark RF-DETR whole-instance voting on a fixed S2Looking subset."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from dataset import index_split, read_mask, read_rgb
from directional import ChangeFormerMasks
from evaluation import checkpoint_digest
from footprint_voting import DIRECTIONS, VISIBLE_DATE, COVERAGE_OPTIONS, sweep_instances
from instance_segmentation import load_rfdetr, rfdetr_instances
from metrics import PixelMetrics, boundary_counts, boundary_metrics
from run_utils import DATASET, ROOT, create_run, write_json


CUTOFFS = (70, 50, 40)
ASSETS = ROOT / "Models" / "BuildingInstances"


def cache_valid(directory, sid, cutoffs=CUTOFFS):
    """Only reuse complete native-grid cache entries, including their audit details."""
    try:
        json.loads((directory / "masks" / f"{sid}.json").read_text())
        with np.load(directory / "masks" / f"{sid}.npz", allow_pickle=False) as stored:
            reference = stored["reference"]
            shape = reference.shape
            return (reference.dtype == np.bool_ and len(shape) == 3 and shape[0] == 2
                    and all(stored[key].shape == shape and stored[key].dtype == np.bool_
                            for key in ("original", *(str(c) for c in cutoffs)))
                    and stored["binary_reference"].shape == shape[1:]
                    and stored["binary_reference"].dtype == np.bool_)
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return False


def prepare(args):
    started = perf_counter()
    directory = args.resume
    existing = json.loads((directory / "config.json").read_text()) if directory else None
    dataset = Path(existing["dataset"]) if existing else args.dataset
    split = existing["split"] if existing else args.split
    all_samples, missing, _ = index_split(dataset, split)
    if any(missing.values()):
        raise ValueError("The chosen split has incomplete image/label pairs")
    if existing:
        by_id = {sample.sample_id: sample for sample in all_samples}
        samples = [by_id[sid] for sid in existing["sample_ids"]]
    else:
        if not 1 <= args.pairs <= len(all_samples):
            raise ValueError("Select a pair count within the chosen split")
        selected = np.random.default_rng(args.seed).choice(len(all_samples), args.pairs, replace=False)
        samples = [all_samples[i] for i in selected]
    selection = json.loads((ROOT / "Code/reviewer_models.json").read_text())["changeformer"]
    changeformer = ChangeFormerMasks(ROOT / "Runs", dataset, args.device, selection=selection)
    model_files = {name: checkpoint_digest(ASSETS / name)
                   for name in ("config.json", "model.safetensors", "preprocessor_config.json")}
    if existing and (existing["changeformer"] != changeformer.checkpoints
                     or existing["model_files_sha256"] != model_files):
        raise ValueError("Cannot resume with changed model checkpoints, configuration, or thresholds")
    directory = directory or create_run("changeformer-rfdetr-footprints", "baseline")
    masks_dir = directory / "masks"
    masks_dir.mkdir(exist_ok=True)
    processor_config = json.loads((ASSETS / "preprocessor_config.json").read_text())
    config = existing or {
        "split": split, "dataset": str(dataset.resolve()), "seed": args.seed,
        "sample_ids": [sample.sample_id for sample in samples], "cutoffs": list(CUTOFFS),
        "changeformer": changeformer.checkpoints, "model_files_sha256": model_files,
        "instance_model": "merve/rf-detr-seg-satellite-buildings", "instance_score_threshold": 0.5,
        "policy": "Union of accepted whole instances; original mask is scored separately",
    }
    cutoffs = tuple(dict.fromkeys((*CUTOFFS, *config["cutoffs"], *getattr(args, "coverage", CUTOFFS))))
    config["cutoffs"] = list(cutoffs)
    config.update(schema_version=2, device=args.device, split_pairs=len(all_samples),
                  selected_pairs=len(samples), full_split=len(samples) == len(all_samples),
                  input_sizes={"changeformer": [entry["size"] for entry in changeformer.checkpoints],
                               "rfdetr": processor_config["size"]},
                  scoring_grid="original dataset pixels", inference_policy="persistent ChangeFormer worker")
    write_json(directory / "config.json", config)
    pending = [sample for sample in samples if not cache_valid(directory, sample.sample_id, cutoffs)]
    progress = {"status": "running", "stage": "inference", "processed_pairs": len(samples) - len(pending),
                "total_pairs": len(samples), "split_pairs": len(all_samples), "full_split": config["full_split"],
                "cached_pairs_reused": len(samples) - len(pending), "fresh_pairs": 0,
                "timing_scope": "current invocation; cached inference time is excluded",
                "requested_device": args.device, "changeformer_seconds": 0.0, "instance_seconds": 0.0}
    def update(**values):
        progress.update(values, seconds=perf_counter() - started)
        write_json(directory / "progress.json", progress)
        write_json(directory / "summary.json", {
            **progress, "checkpoint_source": "Directional ChangeFormer and RF-DETR"})
    print(f"Run: {directory}", flush=True)
    print(f"{len(samples)}/{len(all_samples)} {split} pairs; {len(pending)} require inference", flush=True)
    update()
    try:
        if pending:
            (directory / "ready.json").unlink(missing_ok=True)
            processor, detector = load_rfdetr(ASSETS, args.device)
            with changeformer.session() as worker:
                update(actual_devices={"changeformer": worker.device, "rfdetr": str(next(detector.parameters()).device)})
                for sample in pending:
                    dates = {date: read_rgb(getattr(sample, date)) for date in ("before", "after")}
                    tick = perf_counter()
                    original = worker.predict_masks(dates["before"], dates["after"])
                    progress["changeformer_seconds"] += perf_counter() - tick
                    masks = {"original": original}
                    votes = {cutoff: [] for cutoff in cutoffs}
                    details = {}
                    tick = perf_counter()
                    for direction, change in zip(DIRECTIONS, original):
                        instances = rfdetr_instances(dates[VISIBLE_DATE[direction]], processor, detector)
                        _, thresholded, rows, detected = sweep_instances(change, instances, cutoffs)
                        for cutoff, mask in thresholded.items():
                            votes[cutoff].append(mask)
                        for row in rows:
                            row["passes"] = {str(c): 100 * row["intersection"] >= c * row["area"] for c in cutoffs}
                        details[direction] = {"detected": detected, "intersecting": rows}
                    progress["instance_seconds"] += perf_counter() - tick
                    masks.update({str(cutoff): np.stack(pairs) for cutoff, pairs in votes.items()})
                    masks["reference"] = np.stack((read_mask(sample.new, "label1"), read_mask(sample.demolished, "label2")))
                    masks["binary_reference"] = read_mask(sample.binary)
                    temporary = masks_dir / f"{sample.sample_id}.npz.tmp"
                    with temporary.open("wb") as stream:
                        np.savez_compressed(stream, **masks)
                    temporary.replace(masks_dir / f"{sample.sample_id}.npz")
                    write_json(masks_dir / f"{sample.sample_id}.json", details)
                    update(processed_pairs=progress["processed_pairs"] + 1, fresh_pairs=progress["fresh_pairs"] + 1)
                    print(f"{progress['processed_pairs']}/{len(samples)} {split}/{sample.sample_id} cached", flush=True)
        write_json(directory / "ready.json", {"status": "completed"})
        update(stage="scoring", inference_seconds=perf_counter() - started)
    except BaseException as error:
        update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise
    return directory


def score(directory, cutoffs):
    started = perf_counter()
    config = json.loads((directory / "config.json").read_text())
    if not (directory / "ready.json").is_file():
        raise ValueError("Wait until footprint preparation completes")
    modes = ["original", *(str(cutoff) for cutoff in cutoffs)]
    names = (*DIRECTIONS, "binary_union")
    meters = {mode: {direction: PixelMetrics() for direction in names} for mode in modes}
    boundaries = {mode: {direction: np.zeros(4, np.int64) for direction in names} for mode in modes}
    additions = {mode: dict.fromkeys(names, 0) for mode in modes}
    for sid in config["sample_ids"]:
        with np.load(directory / "masks" / f"{sid}.npz", allow_pickle=False) as stored:
            missing = set(modes) - set(stored.files)
            if missing:
                raise ValueError(f"Missing cached coverage masks {sorted(missing)} for {sid}; "
                                 "a fresh evaluation with the requested --coverage values is required")
            reference = stored["reference"]
            original = stored["original"]
            for mode in modes:
                predicted = stored[mode]
                for i, direction in enumerate(names):
                    mask, label, baseline = ((predicted[i], reference[i], original[i]) if i < 2 else
                                             (predicted.any(0), stored["binary_reference"], original.any(0)))
                    meters[mode][direction].update(mask, label)
                    boundaries[mode][direction] += boundary_counts(mask, label)
                    additions[mode][direction] += int(np.count_nonzero(mask & ~baseline & ~label))
    results = {mode: {direction: {**meter.compute(), **boundary_metrics(boundaries[mode][direction]),
                                  "false_pixels_added": additions[mode][direction], "false_pixels": meter.fp}
                      for direction, meter in by_direction.items()} for mode, by_direction in meters.items()}
    lines = ["# ChangeFormer + RF-DETR footprint baseline", "",
             f"Scored {len(config['sample_ids'])} S2Looking {config['split']} pairs (seed {config['seed']}). "
             "All cutoffs use the same cached ChangeFormer and RF-DETR outputs. Thresholds are instance coverage "
             "percentages. Boundary F1 uses a two-pixel tolerance. False pixels added are new false-positive "
             "pixels outside the original directional change mask or binary union.", "",
             "| Mask | Direction | Precision | Recall | F1 | IoU | Boundary F1 | False pixels | False pixels added |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    if "split_pairs" in config:
        lines[2:2] = [f"Selection: **{len(config['sample_ids'])}/{config['split_pairs']} pairs** "
                      f"({'full split' if config['full_split'] else 'subset'}). "
                      f"ChangeFormer input sizes: {config['input_sizes']['changeformer']}; "
                      f"RF-DETR input size: {config['input_sizes']['rfdetr']}. "
                      f"RF-DETR confidence cutoff: {config['instance_score_threshold']}. "
                      f"ChangeFormer cutoffs: {[entry['threshold'] for entry in config['changeformer']]}. "
                      "Metrics use the original image grid.", ""]
    for mode, by_direction in results.items():
        for direction, m in by_direction.items():
            label = "ChangeFormer" if mode == "original" else f"{mode}% whole instances"
            lines.append(f"| {label} | {direction} | {m['precision']:.2%} | {m['recall']:.2%} | "
                         f"{m['changed_f1']:.2%} | {m['iou']:.2%} | {m['boundary_f1']:.2%} | "
                         f"{m['false_pixels']:,} | {m['false_pixels_added']:,} |")
    stem = "report" if tuple(cutoffs) == CUTOFFS else "coverage-" + "-".join(map(str, cutoffs))
    path = directory / f"{stem}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    progress_path = directory / "progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
    progress.update(status="completed", stage="completed", processed_pairs=len(config["sample_ids"]),
                    total_pairs=len(config["sample_ids"]), scoring_seconds=perf_counter() - started,
                    scoring_source="cached masks")
    progress["seconds"] = progress.get("inference_seconds", 0) + progress["scoring_seconds"]
    write_json(directory / ("summary.json" if stem == "report" else f"{stem}.json"),
               {**progress, "checkpoint_source": "Directional ChangeFormer and RF-DETR",
                "metrics": results[modes[1]]["binary_union"], "coverage_metrics": results})
    if stem == "report" and progress_path.is_file():
        write_json(progress_path, progress)
    print(path, flush=True)


def configure_parser(parser):
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-run", type=Path, help="Score cached native-grid masks without running inference")
    source.add_argument("--resume", type=Path, help="Resume the saved selection, reusing complete cached pairs")
    parser.add_argument("--coverage", type=int, nargs="+", choices=COVERAGE_OPTIONS, default=CUTOFFS)
    return parser


def run(args):
    if len(set(args.coverage)) != len(args.coverage):
        raise ValueError("Use distinct coverage thresholds")
    directory = args.from_run or prepare(args)
    try:
        score(directory, args.coverage)
        if tuple(args.coverage) != CUTOFFS and not args.from_run:
            result = json.loads((directory / ("coverage-" + "-".join(map(str, args.coverage)) + ".json")).read_text())
            write_json(directory / "summary.json", result)
            write_json(directory / "progress.json", {key: value for key, value in result.items()
                                                     if key not in ("metrics", "coverage_metrics")})
    except BaseException as error:
        if not args.from_run:
            path = directory / "progress.json"
            progress = json.loads(path.read_text())
            progress.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
            write_json(path, progress)
            write_json(directory / "summary.json", progress)
        raise
    return 0


def main():
    parser = configure_parser(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
