"""Rank saved AnyChange proposals with patch entropy from SAM features."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from anychange_objects import ObjectMask, classify_proposals, compare, components, matches
from anychange_pilot import decode_rle, load_prompts, run_inputs
from baseline import resize_logits
from dataset import read_mask, read_rgb
from entropy_inference import PATCH, patch_entropy
from evaluation import checkpoint_digest
from run_utils import ROOT, create_run, write_json
from metrics import PixelMetrics


SOURCE = ROOT / "Runs" / "20261122T235925867236Z_changeformer-anychange_validation-pilot"
METHODS = ("baseline", "all", "confidence", "entropy")


def entropy_map(model, sample, shape):
    embeddings = []
    for path in (sample.before, sample.after):
        image = np.asarray(read_rgb(path))
        if image.shape[:2] != shape or shape[0] != shape[1]:
            raise ValueError(f"{sample.sample_id}: expected an aligned square grid without SAM padding")
        embeddings.append(model.maskgen.image_encoder(image)["image_embedding"][0])
    entropy = patch_entropy(embeddings[1] - embeddings[0])
    return resize_logits(entropy, shape)[0, 0].numpy()


def region_mean(obj, values):
    y0, y1, x0, x1 = obj.box
    return float(values[y0:y1, x0:x1][obj.pixels].mean())


def run(args):
    from torchange import __version__
    from torchange.models.segment_any_change import AnyChange

    config, samples = run_inputs(args.source)
    path = args.source / "proposals.json"
    source = json.loads(path.read_text())
    if source["sample_ids"] != config["sample_ids"] or source["prompts"] != load_prompts(args.source):
        raise ValueError("Proposals must match the saved validation pairs and prompts")
    settings = source["settings"]
    checkpoint = args.sam_checkpoint or Path(settings["sam_checkpoint"])
    digest = checkpoint_digest(checkpoint)
    if digest != settings["sam_checkpoint_sha256"]:
        raise ValueError("SAM checkpoint differs from the saved proposal run")
    torch.set_num_threads(4)
    model = AnyChange(settings["sam_backbone"], sam_checkpoint=str(checkpoint.resolve()))
    rules = config["object_rules"]
    directory = create_run("anychange-entropy", "entropy-val")
    write_json(directory / "config.json", {
        "split": "val", "dataset": config["dataset"], "sample_ids": config["sample_ids"],
        "source_run": str(args.source.resolve()), "proposals_sha256": checkpoint_digest(path),
        "sam_checkpoint": str(checkpoint.resolve()), "sam_checkpoint_sha256": digest,
        "torchange": __version__, "torch": torch.__version__, "device": str(model.device),
        "patch_side": PATCH, "retention": "Highest-ranked half per image, rounded up",
        "entropy_score": "Mean normalized singular-value entropy of SAM embedding differences inside proposal",
        "confidence_score": "Mean cached binary ChangeFormer foreground probability inside proposal",
        "object_rules": rules,
    })
    print(f"Run: {directory}", flush=True)
    started = perf_counter()
    meters = {key: PixelMetrics() for key in METHODS}
    totals = {key: dict(proposals=0, recovered=0, extra_false_alerts=0, boundary_improvements=0) for key in METHODS}
    rows = {}
    with torch.inference_mode():
        for sample in samples:
            sid = sample.sample_id
            target = read_mask(sample.binary)
            with np.load(args.source / "scores" / f"{sid}.npz", allow_pickle=False) as stored:
                scores = stored["foreground"]
            if scores.shape != target.shape:
                raise ValueError(f"{sid}: missing native grid alignment")
            original = scores > config["baseline_threshold"]
            baseline, references = components(original), components(target)
            baseline_matches = matches(baseline, references, rules["match_iou"])
            raw = [ObjectMask.from_mask(decode_rle(record["rle"], target.shape))
                   for record in source["candidates"][sid]]
            distinct, boundary, _ = classify_proposals(
                [obj for obj in raw if obj is not None], baseline, lower_threshold=False, rules=rules
            )
            candidates = distinct + boundary
            entropy = entropy_map(model, sample, target.shape) if candidates else None
            rankings = {
                "confidence": [region_mean(obj, scores) for obj in candidates],
                "entropy": [region_mean(obj, entropy) for obj in candidates],
            }
            keep = (len(candidates) + 1) // 2
            indices = {"baseline": [], "all": list(range(len(candidates)))}
            for key, values in rankings.items():
                indices[key] = sorted(range(len(candidates)), key=values.__getitem__, reverse=True)[:keep]
            rows[sid] = {"candidate_scores": rankings, "distinct_proposals": len(distinct), "methods": {}}
            for key, kept in indices.items():
                retained_distinct = [candidates[i] for i in kept if i < len(distinct)]
                retained_boundary = [candidates[i] for i in kept if i >= len(distinct)]
                mask = original.copy()
                for obj in retained_distinct + retained_boundary:
                    obj.draw(mask)
                result, _ = compare(mask, retained_distinct, retained_boundary, [], baseline,
                                    references, baseline_matches, rules["match_iou"])
                row = dict(proposals=len(kept), recovered=result["recovered"],
                           extra_false_alerts=result["extra_false_alerts"],
                           boundary_improvements=len(result["boundary_improvements"]))
                rows[sid]["methods"][key] = {**row, "retained_indices": kept}
                for metric, count in row.items():
                    totals[key][metric] += count
                meters[key].update(mask, target)
            print(f"{sid}: {len(candidates)} distinct or boundary proposals", flush=True)

    results = {key: dict(totals[key], false_positive_pixels=meter.fp, **meter.compute())
               for key, meter in meters.items()}
    summary = {
        "status": "completed", "seconds": perf_counter() - started,
        "checkpoint_source": "Saved AnyChange proposals ranked by SAM feature-difference entropy",
        "methods": results, "metrics": results["entropy"],
    }
    write_json(directory / "per-pair.json", rows)
    write_report(directory / "report.md", results, len(samples))
    write_json(directory / "summary.json", summary)
    print(f"Results: {directory / 'report.md'}", flush=True)


def write_report(path, results, pairs):
    lines = [
        "# AnyChange proposal filtering with PhyUnfold-inspired entropy", "",
        f"Reused the saved AnyChange proposals on {pairs} S2Looking validation pairs. The ChangeFormer "
        "baseline stays fixed. Duplicate proposals are removed before ranking. The test split was unused.", "",
        "Each proposal receives the mean normalized singular-value entropy of 4 × 4 patches in the SAM "
        "embedding difference. Entropy and mean ChangeFormer confidence each retain the highest-ranked "
        "half of proposals per pair, rounded up. Neither ranking is tuned with labels.", "",
        "| Method | Proposals kept | Missed objects recovered | Extra false alerts | Boundary improvements | "
        "False-positive pixels | Pixel precision | Pixel recall | Pixel F1 | Pixel IoU |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    names = ("ChangeFormer baseline", "All AnyChange proposals", "ChangeFormer confidence", "SAM entropy")
    for name, result in zip(names, results.values()):
        lines.append(f"| {name} | {result['proposals']} | {result['recovered']} | "
                     f"{result['extra_false_alerts']} | {result['boundary_improvements']} | "
                     f"{result['false_positive_pixels']:,} | {result['precision']:.2%} | {result['recall']:.2%} | "
                     f"{result['changed_f1']:.2%} | {result['iou']:.2%} |")
    lines.extend(["", "Extra false alerts are distinct proposals left unmatched after one-to-one IoU matching "
                  "at 0.50. Reference objects are connected components of the binary annotations. "
                  "Baseline matches are fixed. Boundary proposals are assessed separately."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--sam-checkpoint", type=Path)
    run(parser.parse_args())
