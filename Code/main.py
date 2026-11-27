"""Command-line entry point for Project 50."""

import argparse
from pathlib import Path
from time import perf_counter

from dataset import audit_dataset, write_audit_previews
from run_utils import ROOT, DATASET, create_run, write_json


def audit(args):
    output = args.output.resolve() if args.output else create_run("s2looking", "audit")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", {
        "dataset": str(args.dataset.resolve()),
        "splits": ["train", "val", "test"],
        "preview_split": args.preview_split,
        "preview_count": args.previews,
        "preprocessing": "Native grids and raw uint8 masks",
    })
    started = perf_counter()
    report, candidates = audit_dataset(args.dataset)
    report["previews"] = write_audit_previews(
        candidates, args.preview_split, args.previews, output / "examples"
    )
    report["status"] = "passed" if report["passed"] else "failed"
    report["seconds"] = round(perf_counter() - started, 2)
    write_json(output / "summary.json", report)
    for name, split in report["splits"].items():
        print(f"{name}: {split['complete_pairs']} complete pairs, "
              f"{split['pairs_with_union_mismatch']} directional-union discrepancies, "
              f"{len(split['errors'])} grid or mask errors")
    print(f"Audit {report['status']}. Results: {output}")
    return 0 if report["passed"] else 1


def train(args):
    if min(args.epochs, args.batch_size, args.pairs, args.threads) < 1 or args.workers < 0:
        raise ValueError("Epochs, batch size, pairs and threads must be positive; workers cannot be negative")
    if args.size < 64 or args.size % 32:
        raise ValueError("Input size must be a multiple of 32 and at least 64")
    if not 0 < args.threshold < 1 or not 0 < args.sanity_f1 <= 1 or args.learning_rate <= 0:
        raise ValueError("Check the threshold, sanity F1 target and learning rate")
    try:
        from training import train as train_baseline
    except ModuleNotFoundError as error:
        raise ValueError(f"Training requires PyTorch and torchvision: {error}") from error
    return train_baseline(args, create_run, write_json)


def infer(args):
    from dataset import read_rgb
    from inference import Predictor, save_masks

    predictor = Predictor(args.checkpoint, args.device)
    directions, binary = predictor.predict(read_rgb(args.before), read_rgb(args.after))
    directory = create_run("resnet18", "infer")
    save_masks(directory / "examples", "prediction", directions, binary)
    write_json(directory / "config.json", {
        "checkpoint": str(args.checkpoint.resolve()), "model_version": predictor.config["model_version"],
        "before": str(args.before.resolve()), "after": str(args.after.resolve()),
        "preprocessing": predictor.config["preprocessing"], "threshold": predictor.config["threshold"],
    })
    write_json(directory / "summary.json", {
        "status": "completed", "grid_height_width": list(binary.shape),
        "checkpoint_source": predictor.config["checkpoint_source"], "changed_pixels": int(binary.sum()),
    })
    print(f"Masks: {directory / 'examples'}")
    return 0


def evaluate(args):
    from evaluation import evaluate as evaluate_run

    return evaluate_run(args, create_run, write_json)


def reviewer(args):
    from reviewer import serve

    if not 0 <= args.port <= 65535:
        raise ValueError("Port must be between 0 and 65535")
    return serve(args.checkpoint, args.dataset.resolve(), ROOT / "Runs",
                 args.device, args.port, args.calibration)


def evaluate_changeformer(args):
    from directional import ChangeFormerMasks

    adapter = ChangeFormerMasks(ROOT / "Runs", args.dataset, args.device)
    print("Calibrating ChangeFormer on validation", flush=True)
    calibration = Path(adapter.evaluate("val").strip())
    print(calibration, flush=True)
    adapter.use_calibration(calibration)
    print("Evaluating ChangeFormer on test", flush=True)
    print(adapter.evaluate("test").strip(), flush=True)
    return 0


def entropy_pilot(args):
    from entropy_pilot import run

    return run(args, ROOT, create_run, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    from footprint_baseline import configure_parser, run as run_footprints
    footprint_parser = configure_parser(commands.add_parser(
        "footprint-baseline", help="Evaluate ChangeFormer plus building instances, or resume cached progress"))
    footprint_parser.set_defaults(handler=run_footprints)
    audit_parser = commands.add_parser("audit", help="Check S2Looking pairing, grids and masks")
    audit_parser.add_argument("--dataset", type=Path, default=DATASET)
    audit_parser.add_argument("--preview-split", choices=("train", "val"), default="val")
    audit_parser.add_argument("--previews", type=int, choices=range(1, 6), default=2)
    audit_parser.add_argument("--output", type=Path)
    audit_parser.set_defaults(handler=audit)
    train_parser = commands.add_parser("train", help="Train or sanity check the Phase II baseline")
    train_parser.add_argument("--dataset", type=Path, default=DATASET)
    train_parser.add_argument("--mode", choices=("overfit", "pilot", "baseline"), required=True)
    train_parser.add_argument("--seed", type=int, default=50)
    train_parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    train_parser.add_argument("--size", type=int, default=256)
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument("--epochs", type=int, default=15)
    train_parser.add_argument("--learning-rate", type=float, default=0.001)
    train_parser.add_argument("--threshold", type=float, default=0.5)
    train_parser.add_argument("--pairs", type=int, default=2, help="Training pairs in overfit mode")
    train_parser.add_argument("--sanity-f1", type=float, default=0.65)
    train_parser.add_argument("--threads", type=int, default=4)
    train_parser.add_argument("--workers", type=int, default=0)
    train_parser.set_defaults(handler=train)
    infer_parser = commands.add_parser("infer", help="Export aligned directional and binary masks")
    infer_parser.add_argument("--checkpoint", type=Path, required=True)
    infer_parser.add_argument("--before", type=Path, required=True)
    infer_parser.add_argument("--after", type=Path, required=True)
    infer_parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    infer_parser.set_defaults(handler=infer)
    evaluation_parser = commands.add_parser("evaluate", help="Score native-grid predictions with one evaluator")
    source = evaluation_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--predictions", type=Path, help="Directory of binary PNG masks named by sample ID")
    evaluation_parser.add_argument("--dataset", type=Path, default=DATASET)
    evaluation_parser.add_argument("--split", choices=("val", "test"), required=True)
    evaluation_parser.add_argument("--calibration", type=Path, help="Validation summary for local test scoring")
    evaluation_parser.add_argument("--model", help="Published model name to record for exported masks")
    evaluation_parser.add_argument("--metadata", type=Path, help="Published model provenance JSON")
    evaluation_parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    evaluation_parser.set_defaults(handler=evaluate)
    pair_eval = commands.add_parser("evaluate-changeformer", help="Calibrate and evaluate both ChangeFormer directions")
    pair_eval.add_argument("--dataset", type=Path, default=DATASET)
    pair_eval.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    pair_eval.set_defaults(handler=evaluate_changeformer)
    entropy = commands.add_parser("entropy-pilot", help="Test patch entropy with a frozen ResNet-18")
    entropy.add_argument("--dataset", type=Path, default=DATASET)
    entropy.add_argument("--pairs", type=int, default=40, help="Total validation pairs, divided into two subsets")
    entropy.add_argument("--seed", type=int, default=50)
    entropy.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    entropy.add_argument("--checkpoint-run", help="Calibrated ResNet-18 run from reviewer_models.json")
    entropy.set_defaults(handler=entropy_pilot)
    app_parser = commands.add_parser("reviewer", help="Open the local reviewer and experiments app")
    app_parser.add_argument("--checkpoint", type=Path, help="Preselect a ResNet-18 checkpoint")
    app_parser.add_argument("--calibration", type=Path, help="Preselect the matching ResNet-18 validation calibration")
    app_parser.add_argument("--dataset", type=Path, default=DATASET)
    app_parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    app_parser.add_argument("--port", type=int, default=8765)
    app_parser.set_defaults(handler=reviewer)
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
