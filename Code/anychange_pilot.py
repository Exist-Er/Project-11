"""Prepare and evaluate the date-assisted, validation-only AnyChange pilot."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from dataset import SPLIT_COUNTS, draw_overlay, index_split, read_mask, read_rgb
from evaluation import checkpoint_digest
from run_utils import DATASET, ROOT, create_run, write_json


CHANGEFORMER = ROOT / "Models" / "ChangeFormer"
MODEL_CONFIG = CHANGEFORMER / "changeformer_mit-b0_512x512_1M_s2looking.py"
CHECKPOINT = CHANGEFORMER / "changeformer.pth"
DATE_CODES = {"before": 1, "after": 2}
COSINE_BLOCK_ROWS = 32
BASELINE = 0.5
LOWER = (0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1)
OBJECT_RULES = {"match_iou": 0.5, "duplicate_iou": 0.8, "boundary_iou": 0.3,
                "boundary_containment": 0.5, "comparable_alert_gap_per_image": 0.2}
COLORS = {"baseline": "#9b65d6", "recovered": "#13c788", "boundary": "#fdb347",
          "false_alert": "#eb3e5b"}
CSV_FIELDS = ("sample_id", "prompt_id", "x", "y", "date")


def validation_samples(dataset):
    samples, missing, _ = index_split(dataset, "val")
    if len(samples) != SPLIT_COUNTS["val"] or any(missing.values()):
        raise ValueError("Incomplete S2Looking validation split")
    return {sample.sample_id: sample for sample in samples}


def prompt_preview(sample, points, output):
    before, after = read_rgb(sample.before), read_rgb(sample.after)
    for image in (before, after):
        draw = ImageDraw.Draw(image)
        for point in points:
            x, y = point["x"], point["y"]
            draw.ellipse((x-7, y-7, x+7, y+7), outline="yellow", width=2)
            draw.text((x+9, y), str(point["prompt_id"]), fill="yellow", stroke_width=1, stroke_fill="black")
    save_board(before, after, output, f"S2Looking {sample.sample_id}    |    Prompt IDs")


def save_board(before, after, output, caption):
    width, height = before.size
    board = Image.new("RGB", (2 * width, height + 38), "#171c23")
    board.paste(before, (0, 20))
    board.paste(after, (width, 20))
    draw = ImageDraw.Draw(board)
    draw.text((8, 4), "Before (Image2)", fill="white")
    draw.text((width + 8, 4), "After (Image1)", fill="white")
    draw.text((8, height + 23), caption, fill="white")
    board.save(output)


def prepare(args):
    from anychange_objects import seed_points
    from export_opencd import foreground_scores, load_inferencer
    import torch

    samples = validation_samples(args.dataset)
    if args.smoke:
        if args.smoke not in samples:
            raise ValueError(f"Unknown validation pair {args.smoke}")
        ids = [args.smoke]
    else:
        ids = np.random.default_rng(args.seed).choice(sorted(samples), size=args.count, replace=False).tolist()
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(4)
    run = create_run("changeformer-anychange", "validation-smoke" if args.smoke else "validation-pilot")
    (run / "scores").mkdir()
    (run / "prompt-previews").mkdir()
    config = {
        "split": "val", "dataset": str(args.dataset.resolve()), "sample_ids": ids, "seed": args.seed,
        "date_assisted": True, "smoke": bool(args.smoke), "baseline_threshold": BASELINE,
        "lower_thresholds": LOWER, "object_rules": OBJECT_RULES,
        "reference_objects": "8-connected components of the binary label mask, used as instance proxies",
        "predicted_objects": "8-connected components for score maps, individual deduplicated AnyChange masks for proposals",
        "overlap_matching": "Maximum-cardinality one-to-one IoU matching with baseline matches held fixed",
        "changeformer_order": ["Image1", "Image2"], "anychange_order": ["Image2", "Image1"],
        "changeformer_checkpoint": str(CHECKPOINT), "changeformer_checkpoint_sha256": checkpoint_digest(CHECKPOINT),
        "changeformer_config": str(MODEL_CONFIG), "changeformer_config_sha256": checkpoint_digest(MODEL_CONFIG),
        "changeformer_device": device, "seed_threshold": args.seed_threshold,
        "min_seed_area": args.min_seed_area, "max_prompts_per_pair": args.prompts_per_pair,
    }
    write_json(run / "config.json", config)
    write_json(run / "summary.json", {"status": "preparing"})
    print(f"Run: {run}", flush=True)
    predictor = load_inferencer(MODEL_CONFIG, CHECKPOINT, device)
    seeds = {}
    with (run / "prompt-dates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for sample_id in ids:
            sample = samples[sample_id]
            before, after = read_rgb(sample.before), read_rgb(sample.after)
            if before.size != after.size:
                raise ValueError(f"{sample_id}: unaligned images")
            scores = foreground_scores(predictor, sample, (after.height, after.width))
            np.savez_compressed(run / "scores" / f"{sample_id}.npz", foreground=scores)
            points = seed_points(scores, args.seed_threshold, args.min_seed_area, args.prompts_per_pair)
            seeds[sample_id] = points
            for point in points:
                writer.writerow({"sample_id": sample_id, **{key: point[key] for key in CSV_FIELDS[1:-1]}, "date": ""})
            if points:
                prompt_preview(sample, points, run / "prompt-previews" / f"{sample_id}.jpg")
            print(f"{sample_id}: {len(points)} potential prompts", flush=True)
    write_json(run / "seeds.json", seeds)
    write_json(run / "summary.json", {"status": "awaiting_dates", "sample_ids": ids,
                                      "unseeded_pairs": sum(not points for points in seeds.values())})


def run_inputs(run):
    config = json.loads((run / "config.json").read_text())
    if config["split"] != "val":
        raise ValueError("This pilot only accepts validation runs")
    samples = validation_samples(Path(config["dataset"]))
    return config, [samples[sample_id] for sample_id in config["sample_ids"]]


def load_prompts(run):
    seeds = json.loads((run / "seeds.json").read_text())
    expected = {(sample_id, point["prompt_id"]): point for sample_id, points in seeds.items() for point in points}
    prompts = {sample_id: [] for sample_id in seeds}
    with (run / "prompt-dates.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["sample_id"], int(row["prompt_id"]))
            point = expected.pop(key, None)
            if point is None or (point["x"], point["y"]) != (int(row["x"]), int(row["y"])):
                raise ValueError(f"{key}: unexpected prompt or coordinate edit")
            date = row["date"].strip().lower()
            if date not in (*DATE_CODES, "skip"):
                raise ValueError(f"{key}: choose before, after, or skip in prompt-dates.csv")
            prompts[key[0]].append({**point, "date": date})
    if expected:
        raise ValueError("Some generated prompts are missing from prompt-dates.csv")
    return prompts


class NoPromptMask(Exception):
    """SAM produced no usable mask for the labelled point."""


def point_query(model, xy, date, before, after):
    import torch
    from torch.overrides import TorchFunctionMode

    class BlockedCosine(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.cosine_similarity and len(args) == 2 and kwargs.get("dim") == 0:
                query, features = args
                # AnyChange broadcasts a C×1×1 query over the entire C×H×W grid.
                if query.ndim == features.ndim == 3 and query.shape[1:] == (1, 1):
                    return torch.cat([
                        func(query, rows, **kwargs)
                        for rows in features.split(COSINE_BLOCK_ROWS, dim=1)
                    ], dim=0)
            return func(*args, **kwargs)

    maskgen = model.maskgen
    decode_point = maskgen.embedding_point_to_mask
    status = "standard"

    def decode_with_fallback(image_embedding, original_size, points):
        nonlocal status
        masks = decode_point(image_embedding, original_size, points)
        if len(masks["areas"]) and masks["areas"][0] > 0:
            return masks

        # The scene-wide generator has already run. Relax only the query decode.
        iou_threshold = maskgen.pred_iou_thresh
        stability_threshold = maskgen.stability_score_thresh
        try:
            maskgen.pred_iou_thresh = 0.0
            maskgen.stability_score_thresh = 0.0
            masks = decode_point(image_embedding, original_size, points)
        finally:
            maskgen.pred_iou_thresh = iou_threshold
            maskgen.stability_score_thresh = stability_threshold

        x, y = xy
        usable = [index for index, rle in enumerate(masks["rles"])
                  if masks["areas"][index] > 0 and decode_rle(rle, original_size)[y, x]]
        if not usable:
            raise NoPromptMask("SAM returned no nonempty mask covering the point")
        best = max(usable, key=lambda index: float(masks["iou_preds"][index]))
        masks.filter(torch.tensor([best]))
        status = "fallback"
        return masks

    maskgen.embedding_point_to_mask = decode_with_fallback
    try:
        with BlockedCosine():
            return model.single_point_match(xy, DATE_CODES[date], before, after), status
    finally:
        del maskgen.embedding_point_to_mask
        model.clear_cached_embedding()


def propose(args):
    import torch
    from torchange import __version__
    from torchange.models.segment_any_change import AnyChange

    config, samples = run_inputs(args.run)
    prompts = load_prompts(args.run)
    if min(args.points_per_side, args.points_per_batch) < 1:
        raise ValueError("AnyChange point counts must be positive")
    if config["smoke"] and not any(p["date"] in DATE_CODES for p in prompts[samples[0].sample_id]):
        raise ValueError("The smoke test needs at least one date-labelled prompt")
    torch.set_num_threads(4)
    model = AnyChange(args.backbone, sam_checkpoint=str(args.sam_checkpoint.resolve()))
    model.make_mask_generator(points_per_side=args.points_per_side, points_per_batch=args.points_per_batch,
                              stability_score_thresh=0.95)
    model.set_hyperparameters(change_confidence_threshold=145, object_sim_thresh=60,
                              use_normalized_feature=True, bitemporal_match=True)
    provenance = {"torchange": __version__, "torch": torch.__version__, "device": str(model.device),
                  "sam_backbone": args.backbone, "sam_checkpoint": str(args.sam_checkpoint.resolve()),
                  "sam_checkpoint_sha256": checkpoint_digest(args.sam_checkpoint),
                  "points_per_side": args.points_per_side, "points_per_batch": args.points_per_batch,
                  "stability_score_thresh": 0.95, "change_confidence_threshold": 145, "object_sim_thresh": 60,
                  "query_cosine_block_rows": COSINE_BLOCK_ROWS,
                  "query_fallback": "Disable point-only quality filters and take the highest predicted IoU "
                                    "among nonempty masks covering the point"}
    result = {}
    query_outcomes = {}
    with torch.inference_mode():
        for sample in samples:
            before, after = (np.asarray(read_rgb(path)) for path in (sample.before, sample.after))
            candidates = []
            outcomes = []
            for point in prompts[sample.sample_id]:
                if point["date"] == "skip":
                    continue
                x, y = point["x"], point["y"]
                if before.shape != after.shape or not (0 <= y < before.shape[0] and 0 <= x < before.shape[1]):
                    raise ValueError(f"{sample.sample_id}: invalid image grid or prompt (x, y)")
                try:
                    found, status = point_query(model, [x, y], point["date"], before, after)
                except NoPromptMask as error:
                    outcomes.append({"prompt_id": point["prompt_id"], "status": "no_query_mask",
                                     "reason": str(error)})
                    continue
                outcomes.append({"prompt_id": point["prompt_id"], "status": status,
                                 "returned_masks": len(found["rles"])})
                for rle in found["rles"]:
                    if tuple(rle["size"]) != before.shape[:2]:
                        raise ValueError(f"{sample.sample_id}: AnyChange returned a non-native mask grid")
                    candidates.append({"prompt_id": point["prompt_id"], "rle": {
                        "size": [int(value) for value in rle["size"]],
                        "counts": [int(value) for value in rle["counts"]],
                    }})
            result[sample.sample_id] = candidates
            query_outcomes[sample.sample_id] = outcomes
            print(f"{sample.sample_id}: {len(candidates)} AnyChange masks", flush=True)
    write_json(args.run / "proposals.json", {
        "settings": provenance, "prompts": prompts, "candidates": result, "sample_ids": config["sample_ids"],
        "query_outcomes": query_outcomes,
    })
    if config["smoke"] and not any(outcome["status"] != "no_query_mask"
                                    for outcomes in query_outcomes.values() for outcome in outcomes):
        raise ValueError("Smoke test could not resolve a SAM query mask. See proposals.json for details.")


def decode_rle(rle, shape):
    counts = np.asarray(rle["counts"], dtype=np.int64)
    if tuple(rle["size"]) != shape or np.any(counts < 0) or counts.sum() != np.prod(shape):
        raise ValueError("Invalid native-grid AnyChange mask RLE")
    return np.repeat(np.arange(counts.size) % 2 == 1, counts).reshape(shape, order="F")


def save_overlay(sample, baseline, categories, output):
    before, after = read_rgb(sample.before), read_rgb(sample.after)
    images = [draw_overlay(image, baseline, COLORS["baseline"]) for image in (before, after)]
    for kind, mask in categories.items():
        images = [draw_overlay(image, mask & ~baseline, COLORS[kind]) for image in images]
    save_board(*images, output, "Purple baseline | Green recovered | Orange boundary extension | Red false alert")


def score_run(run, changeformer_only=False):
    from anychange_objects import ObjectMask, classify_proposals, compare, components, matches
    from metrics import PixelMetrics

    config, samples = run_inputs(run)
    prompts = load_prompts(run)
    generated = None
    if not changeformer_only:
        generated = json.loads((run / "proposals.json").read_text())
        if generated["prompts"] != prompts or generated["sample_ids"] != config["sample_ids"]:
            raise ValueError("Saved proposals do not match the frozen sample and prompt dates")
    rules = config["object_rules"]
    thresholds = {f"lower_{threshold:.2f}": threshold for threshold in config["lower_thresholds"]}
    methods = [*thresholds] if changeformer_only else [*thresholds, "hybrid"]
    meters = {name: PixelMetrics() for name in ("baseline", *methods)}
    totals = {name: dict(recovered=0, extra_false_alerts=0, boundary_improvements=0) for name in meters}
    overlays = run / "overlays"
    if not changeformer_only:
        overlays.mkdir(exist_ok=True)
    rows, examples = {}, {}
    missed_total, baseline_false = 0, 0
    for sample in samples:
        sample_id = sample.sample_id
        with np.load(run / "scores" / f"{sample_id}.npz", allow_pickle=False) as stored:
            scores = stored["foreground"]
        truth = read_mask(sample.binary)
        baseline_mask = scores > config["baseline_threshold"]
        if scores.shape != truth.shape:
            raise ValueError(f"{sample_id}: scores and reference grids do not align")
        baseline, reference = components(baseline_mask), components(truth)
        baseline_matches = matches(baseline, reference, rules["match_iou"])
        missed, false_alerts = len(reference) - len(baseline_matches), len(baseline) - len(baseline_matches)
        missed_total += missed
        baseline_false += false_alerts
        meters["baseline"].update(baseline_mask, truth)
        baseline_meter = PixelMetrics()
        baseline_meter.update(baseline_mask, truth)
        candidates = generated["candidates"][sample_id] if generated else []
        row = {"reference_objects": len(reference), "baseline_matches": baseline_matches,
               "baseline_false_alerts": false_alerts, "initially_missed": missed,
               "baseline_pixel_metrics": baseline_meter.compute(),
               "methods": {}}
        if generated:
            row["raw_anychange_proposals"] = len(candidates)
        raw = []
        prompt_ids = []
        for candidate in candidates:
            if obj := ObjectMask.from_mask(decode_rle(candidate["rle"], truth.shape)):
                raw.append(obj)
                prompt_ids.append(candidate["prompt_id"])
        for name in methods:
            lower = name in thresholds
            prediction = scores > thresholds[name] if lower else baseline_mask.copy()
            proposals = components(prediction) if lower else raw
            distinct, boundary, records = classify_proposals(proposals, baseline, lower_threshold=lower, rules=rules)
            if not lower:
                for record, prompt_id in zip(records, prompt_ids):
                    record["prompt_id"] = prompt_id
                for obj in (*distinct, *boundary):
                    obj.draw(prediction)
            result, categories = compare(prediction, distinct, boundary, records, baseline,
                                         reference, baseline_matches, rules["match_iou"])
            per_pair_meter = PixelMetrics()
            per_pair_meter.update(prediction, truth)
            result["pixel_metrics"] = per_pair_meter.compute()
            meters[name].update(prediction, truth)
            for key in ("recovered", "extra_false_alerts"):
                totals[name][key] += result[key]
            totals[name]["boundary_improvements"] += len(result["boundary_improvements"])
            row["methods"][name] = result
            if name == "hybrid":
                path = overlays / f"{sample_id}.jpg"
                save_overlay(sample, baseline_mask, categories, path)
                for kind, detected in (("recovered", result["recovered"]), ("boundary", result["boundary_improvements"]),
                                       ("false_alert", result["extra_false_alerts"])):
                    if detected:
                        examples.setdefault(kind, str(path.relative_to(run)))
        rows[sample_id] = row
    n = len(samples)
    results = {
        name: {**totals[name], "missed_recovered_fraction": totals[name]["recovered"] / missed_total if missed_total else None,
               "extra_false_alerts_per_image": totals[name]["extra_false_alerts"] / n,
               "pixel_metrics": meter.compute()}
        for name, meter in meters.items()
    }
    summary = {"status": "completed", "split": "val", "date_assisted": not changeformer_only,
               "smoke": config["smoke"], "pairs": n, "initially_missed": missed_total,
               "baseline_false_alerts": baseline_false, "methods": results, "examples": examples}
    if changeformer_only:
        write_json(run / "changeformer-only-per-pair.json", rows)
        write_json(run / "changeformer-only-summary.json", summary)
        write_report(run, summary, filename="changeformer-only-report.md")
        print(run / "changeformer-only-report.md")
        return

    hybrid = results["hybrid"]
    def alert_gap(name):
        return results[name]["extra_false_alerts_per_image"] - hybrid["extra_false_alerts_per_image"]
    nearest = min(thresholds, key=lambda name: (abs(alert_gap(name)), -results[name]["recovered"]))
    comparable = [name for name in thresholds if abs(alert_gap(name)) <= rules["comparable_alert_gap_per_image"] + 1e-9]
    strongest = max(comparable, key=lambda name: (results[name]["recovered"], -abs(alert_gap(name)))) if comparable else None
    verdict = ("inconclusive" if not strongest or config["smoke"] or not missed_total else
               "keep" if hybrid["recovered"] > results[strongest]["recovered"] else "stash")
    outcome_counts = None
    if "query_outcomes" in generated:
        outcome_counts = dict.fromkeys(("standard", "fallback", "no_query_mask"), 0)
        for outcomes in generated["query_outcomes"].values():
            for outcome in outcomes:
                outcome_counts[outcome["status"]] += 1
    write_json(run / "per-pair.json", rows)
    summary.update(
        unprompted_pairs=sum(not any(p["date"] in DATE_CODES for p in points) for points in prompts.values()),
        query_outcomes=outcome_counts,
        settings=generated["settings"], verdict=verdict, nearest_lower_threshold=nearest,
        nearest_signed_alert_gap_per_image=alert_gap(nearest), strongest_comparable_lower_threshold=strongest,
    )
    write_report(run, summary)
    write_json(run / "summary.json", summary)
    print(run / "report.md")


def write_report(run, summary, filename="report.md"):
    rows = [
        "# Date-assisted AnyChange validation" if summary["date_assisted"] else "# ChangeFormer validation controls",
        "",
        f"Scored **{summary['pairs']} validation pairs**. The baseline missed **{summary['initially_missed']}** annotated components.",
        "",
        "Annotated buildings are approximated by 8-connected binary label components. Matching uses one-to-one IoU ≥ 0.50. Baseline matches stay fixed.",
        "A lower-threshold component touching an original prediction counts as a boundary extension, including when it merges regions.",
        "The comparison tolerance is 0.20 extra false alerts per image.",
        "",
        "| Method | Recovered | Missed recovered | Extra false alerts / image | Boundary improvements | Precision | Recall | F1 | IoU |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in summary["methods"].items():
        pixel = result["pixel_metrics"]
        fraction = result["missed_recovered_fraction"]
        rate = f"{fraction:.1%}" if fraction is not None else "—"
        rows.append(f"| {name} | {result['recovered']} | {rate} | {result['extra_false_alerts_per_image']:.2f} | "
                    f"{result['boundary_improvements']} | {pixel['precision']:.1%} | {pixel['recall']:.1%} | "
                    f"{pixel['changed_f1']:.1%} | {pixel['iou']:.1%} |")
    if summary["date_assisted"]:
        outcomes = summary.get("query_outcomes")
        if outcomes is not None:
            rows.extend(["", f"SAM resolved {outcomes['standard']} prompts with its standard filters and "
                         f"{outcomes['fallback']} with the point-only fallback. "
                         f"{outcomes['no_query_mask']} prompts produced no usable query mask."])
        rows.extend(["", f"Nearest lower-threshold point is **{summary['nearest_lower_threshold']}**. "
                     f"Its extra false alerts per image minus the hybrid rate is **{summary['nearest_signed_alert_gap_per_image']:+.2f}**.",
                     "", f"Strongest lower-threshold point within the comparison tolerance is **{summary['strongest_comparable_lower_threshold'] or 'unavailable'}**.",
                     "", f"**Pilot decision — {summary['verdict']}.**"])
    if summary["examples"]:
        rows.extend(["", "Examples", "", *[f"- [{name.replace('_', ' ')}]({path})" for name, path in summary["examples"].items()]])
    (run / filename).write_text("\n".join(rows) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prep = actions.add_parser("prepare", help="Cache scores and generate the date-selection sheet")
    prep.add_argument("--dataset", type=Path, default=DATASET)
    prep.add_argument("--smoke", metavar="VAL_ID", help="Prepare a single validation pair")
    prep.add_argument("--count", type=int, choices=range(20, 31), default=25)
    prep.add_argument("--seed", type=int, default=50)
    prep.add_argument("--seed-threshold", type=float, default=0.8)
    prep.add_argument("--min-seed-area", type=int, default=64)
    prep.add_argument("--prompts-per-pair", type=int, default=1)
    prep.add_argument("--device", choices=("auto", "cpu", "cuda:0"), default="auto")
    search = actions.add_parser("propose", help="Run AnyChange after date selection")
    search.add_argument("run", type=Path)
    search.add_argument("--sam-checkpoint", type=Path, required=True)
    search.add_argument("--backbone", choices=("vit_b", "vit_l", "vit_h"), default="vit_b")
    search.add_argument("--points-per-side", type=int, default=16)
    search.add_argument("--points-per-batch", type=int, default=8)
    run = actions.add_parser("run", help="Run proposals in a separate Python environment and score")
    run.add_argument("run", type=Path)
    run.add_argument("--anychange-python", type=Path, required=True)
    run.add_argument("--sam-checkpoint", type=Path, required=True)
    run.add_argument("--backbone", choices=("vit_b", "vit_l", "vit_h"), default="vit_b")
    run.add_argument("--points-per-side", type=int, default=16)
    run.add_argument("--points-per-batch", type=int, default=8)
    scoring = actions.add_parser("score", help="Score the controls or previously exported AnyChange proposals")
    scoring.add_argument("run", type=Path)
    scoring.add_argument("--changeformer-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            if not BASELINE < args.seed_threshold < 1 or min(args.min_seed_area, args.prompts_per_pair) < 1:
                parser.error("Use a seed threshold above baseline and below 1, and positive seed counts")
            prepare(args)
        elif args.action == "propose":
            propose(args)
        elif args.action == "run":
            load_prompts(args.run)
            started = perf_counter()
            subprocess.run([
                str(args.anychange_python), str(Path(__file__).resolve()), "propose", str(args.run),
                "--sam-checkpoint", str(args.sam_checkpoint), "--backbone", args.backbone,
                "--points-per-side", str(args.points_per_side), "--points-per-batch", str(args.points_per_batch),
            ], check=True)
            score_run(args.run)
            print(f"Proposal generation and scoring took {perf_counter() - started:.1f} s")
        else:
            score_run(args.run, args.changeformer_only)
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
