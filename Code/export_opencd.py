"""Export and optionally score an Open-CD model's native-grid binary predictions."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from dataset import SPLIT_COUNTS, index_split
from evaluation import checkpoint_digest, evaluate
from run_utils import DATASET, create_run, write_json


def load_inferencer(config, checkpoint, device):
    from opencd.apis import OpenCDInferencer

    return OpenCDInferencer(
        model=str(config.resolve()), weights=str(checkpoint.resolve()), device=device,
        classes=("unchanged", "changed"), palette=[[0, 0, 0], [255, 255, 255]],
    )


def foreground_scores(inferencer, sample, shape):
    result = inferencer([[str(sample.after), str(sample.before)]], show=False, return_datasamples=True)
    logits = result.seg_logits.data
    if tuple(logits.shape) != (2, *shape):
        raise ValueError(f"{sample.sample_id}: expected two native-grid ChangeFormer logit channels")
    scores = logits.float().softmax(dim=0)[1].cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError(f"{sample.sample_id}: non-finite ChangeFormer foreground scores")
    # The published argmax assigns tied logits to the background.
    if not np.array_equal(scores > 0.5, result.pred_sem_seg.data[0].cpu().numpy()):
        raise ValueError(f"{sample.sample_id}: foreground scores disagree with published class predictions")
    return scores


def export_mask(prediction, shape, path):
    prediction = np.asarray(prediction)
    if prediction.shape == (1, *shape):
        prediction = prediction[0]
    if prediction.shape != shape:
        raise ValueError(f"{path.stem}: predicted grid {prediction.shape}, expected {shape}")
    if np.any((prediction != 0) & (prediction != 1)):
        raise ValueError(f"{path.stem}: expected binary class indices 0 and 1")
    Image.fromarray(prediction.astype(np.uint8) * 255).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--model", default="changerex")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-source", required=True, help="Publisher's model URL or citation")
    parser.add_argument("--device", default="cuda:0")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--sample-id", action="append", help="Export only this pair for a smoke check. Repeat for more pairs.")
    scope.add_argument("--evaluate", action="store_true", help="Score the full export with the common evaluator")
    args = parser.parse_args()
    if not args.model or any(not (char.isalnum() or char in "-_") for char in args.model):
        parser.error("Use only letters, numbers, hyphens and underscores in the model name")
    for path in (args.config, args.checkpoint):
        if not path.is_file():
            parser.error(f"File does not exist: {path}")
    samples, missing, _ = index_split(args.dataset, args.split)
    if len(samples) != SPLIT_COUNTS[args.split] or any(missing.values()):
        parser.error(f"Incomplete {args.split} split. Run the dataset audit.")
    if args.sample_id:
        requested = set(args.sample_id)
        if unknown := requested - {sample.sample_id for sample in samples}:
            parser.error(f"Unknown {args.split} sample IDs: {', '.join(sorted(unknown))}")
        samples = [sample for sample in samples if sample.sample_id in requested]

    run_type = "export-smoke" if args.sample_id else f"export-{args.split}"
    directory = create_run(args.model, run_type)
    masks = directory / "examples" / "binary"
    masks.mkdir(parents=True)
    config = {
        "model": args.model, "dataset": str(args.dataset.resolve()), "split": args.split,
        "model_config": str(args.config.resolve()), "model_config_sha256": checkpoint_digest(args.config),
        "checkpoint_path": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_digest(args.checkpoint),
        "checkpoint_source": args.checkpoint_source, "device": args.device,
        "result_type": "local_published_weights",
        "preprocessing": "Open-CD S2Looking test pipeline, Image1 then Image2 in dataset folder order",
        "threshold_protocol": "Published config's binary class prediction",
        "sample_ids": [sample.sample_id for sample in samples] if args.sample_id else "all split IDs",
    }
    write_json(directory / "config.json", config)
    print(f"Run: {directory}", flush=True)
    began = perf_counter()
    inference_seconds = 0.0
    exported = 0
    summary = {**config, "status": "running"}
    write_json(directory / "summary.json", summary)
    try:
        predictor = load_inferencer(args.config, args.checkpoint, args.device)
        for sample in samples:
            with Image.open(sample.after) as after:
                shape = (after.height, after.width)
            start = perf_counter()
            result = predictor([[str(sample.after), str(sample.before)]], show=False)
            inference_seconds += perf_counter() - start
            export_mask(result["predictions"], shape, masks / f"{sample.sample_id}.png")
            exported += 1
            if exported % 100 == 0:
                print(f"{exported}/{len(samples)}", flush=True)
        summary["status"] = "completed"
    except BaseException as error:
        summary.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                       error=str(error))
        raise
    finally:
        summary.update(seconds=perf_counter() - began, inference_seconds=inference_seconds,
                       exported_pairs=exported)
        write_json(directory / "summary.json", summary)
    metadata = directory / "summary.json"
    print(json.dumps({"predictions": str(masks), "metadata": str(metadata)}, indent=2), flush=True)
    if args.evaluate:
        score_args = argparse.Namespace(
            dataset=args.dataset, split=args.split, checkpoint=None, predictions=masks,
            model=args.model, metadata=metadata,
        )
        return evaluate(score_args, create_run, write_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
