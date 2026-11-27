"""Pilot local SAM footprint proposals for directional ChangeFormer masks."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

from dataset import draw_overlay, index_split, read_mask, read_rgb
from directional import ChangeFormerMasks, checked_masks
from evaluation import checkpoint_digest
from run_utils import DATASET, ROOT, create_run, write_json
from metrics import PixelMetrics, boundary_metrics
from footprint_voting import (DIRECTIONS, VISIBLE_DATE, INSTANCE_COVERAGE_PERCENT, COVERAGE_OPTIONS,
                              validate_coverage, vote_instances, sweep_instances)
from instance_segmentation import load_rfdetr, rfdetr_instances
from screening import polygon_mask


DATES = ("before", "after")
RULES = {
    "min_blob_pixels": 64, "max_blobs_per_direction": 3, "sam_quality": 0.78,
    "min_blob_coverage": 0.80, "min_footprint_coverage": 0.30,
    "alternative_blob_coverage": 0.20, "distinct_roof_iou": 0.20,
    "deduplicate_iou": 0.80, "other_date_iou": 0.40, "other_date_footprint_overlap": 0.60,
    "other_date_contained_fraction": 0.30, "other_date_containment": 0.80,
    "min_added_pixels": 16, "appearance_floor": 0.10, "appearance_margin": 0.03,
    "min_added_changed_fraction": 0.60, "boundary_tolerance_px": 2,
}


def fractions(blob, footprint):
    overlap = blob.intersection(footprint)
    return overlap / blob.area, overlap / footprint.area


def appearance_support(blob, footprint, change):
    from scipy import ndimage

    footprint_mask = np.zeros(change.shape, dtype=bool)
    footprint.draw(footprint_mask)
    blob_mask = np.zeros_like(footprint_mask)
    blob.draw(blob_mask)
    added = footprint_mask & ~blob_mask
    ring = ndimage.binary_dilation(footprint_mask, iterations=8) & ~footprint_mask & ~blob_mask
    background = float(np.median(change[ring])) if ring.any() else 0
    floor = max(RULES["appearance_floor"], background + RULES["appearance_margin"])
    return {
        "added_pixels": int(added.sum()),
        "local_rgb_change_floor": floor,
        "added_changed_fraction": float(np.mean(change[added] >= floor)) if added.any() else 0.0,
    }


def decide(blob, visible, other, change):
    """Choose a visible-date pixel mask and decide whether it can expand the blob."""
    ranked = sorted(visible, key=lambda item: (item["quality"], item["blob_coverage"]), reverse=True)
    eligible = [item for item in ranked
                if item["blob_coverage"] >= RULES["min_blob_coverage"]
                and item["footprint_coverage"] >= RULES["min_footprint_coverage"]]
    if not ranked:
        return "no_reliable_mask", None, {}
    chosen = (eligible or sorted(ranked, key=lambda item: item["blob_coverage"], reverse=True))[0]
    roof = chosen["mask"]
    plausible = [item for item in ranked if item["blob_coverage"] >= RULES["alternative_blob_coverage"]]
    for index, first in enumerate(plausible):
        if any(first["mask"].iou(second["mask"]) < RULES["distinct_roof_iou"]
               for second in plausible[index + 1:]):
            return "multiple_roofs_review", chosen, {}
    if not eligible:
        return "ambiguous_overlap_review", chosen, {}

    counterpart = []
    for item in other:
        their_roof = item["mask"]
        overlap = roof.intersection(their_roof)
        footprint_fraction = overlap / roof.area
        other_fraction = overlap / their_roof.area
        counterpart.append({
            "candidate": item["id"], "iou": roof.iou(their_roof),
            "visible_footprint_overlap": footprint_fraction, "other_mask_overlap": other_fraction,
        })
    evidence = {"other_date_matches": counterpart, **appearance_support(blob, roof, change)}
    if any(entry["iou"] >= RULES["other_date_iou"]
           or entry["visible_footprint_overlap"] >= RULES["other_date_footprint_overlap"]
           or (entry["visible_footprint_overlap"] >= RULES["other_date_contained_fraction"]
               and entry["other_mask_overlap"] >= RULES["other_date_containment"])
           for entry in counterpart):
        return "persistent_roof_or_extension_review", chosen, evidence
    if evidence["added_pixels"] < RULES["min_added_pixels"]:
        return "already_covered", chosen, evidence
    if evidence["added_changed_fraction"] < RULES["min_added_changed_fraction"]:
        return "weak_two_date_evidence_review", chosen, evidence
    return "whole_building_candidate", chosen, evidence


def prompt_spec(blob, shape):
    from scipy import ndimage

    y0, y1, x0, x1 = blob.box
    margin = max(8, round(max(y1 - y0, x1 - x0) * 0.35))
    box = [max(0, x0 - margin), max(0, y0 - margin),
           min(shape[1] - 1, x1 + margin), min(shape[0] - 1, y1 + margin)]
    distance = ndimage.distance_transform_edt(np.pad(blob.pixels, 1))[1:-1, 1:-1]
    yy, xx = np.nonzero(blob.pixels)
    center = np.unravel_index(distance.argmax(), distance.shape)
    points = [[int(center[1] + x0), int(center[0] + y0)]]
    # Probe both sides of an elongated component so an adjacent roof can disagree.
    axis = xx if x1 - x0 >= y1 - y0 else yy
    for quantile in (0.20, 0.80):
        band = np.abs(axis - np.quantile(axis, quantile)) <= 2
        if band.any():
            eligible = np.flatnonzero(band)
            i = eligible[np.argmax(distance[yy[eligible], xx[eligible]])]
            point = [int(xx[i] + x0), int(yy[i] + y0)]
            if all(np.linalg.norm(np.subtract(point, prior)) >= 6 for prior in points):
                points.append(point)
    return box, points


def save_mask(path, mask):
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def sam_candidates(predictor, blob, shape, destination, prefix):
    from anychange_objects import ObjectMask

    box, points = prompt_spec(blob, shape)
    gathered = []
    for point in points:
        masks, quality, _ = predictor.predict(point_coords=np.asarray([point]),
                                              point_labels=np.ones(1, dtype=np.int32),
                                              box=np.asarray(box), multimask_output=True)
        for pixels, score in zip(masks, quality):
            if pixels.shape != shape or not np.isfinite(score):
                raise ValueError("SAM returned a non-native mask or non-finite score")
            if score >= RULES["sam_quality"] and pixels[point[1], point[0]]:
                mask = ObjectMask.from_mask(pixels)
                if mask and mask.area >= 16:
                    gathered.append((float(score), point, mask))
    retained = []
    for quality, point, mask in sorted(gathered, key=lambda item: item[0], reverse=True):
        if any(mask.iou(item["mask"]) >= RULES["deduplicate_iou"] for item in retained):
            continue
        footprint_id = f"{prefix}_{len(retained) + 1}"
        relative = f"candidates/{footprint_id}.png"
        if destination is not None:
            pixels = np.zeros(shape, dtype=bool)
            mask.draw(pixels)
            save_mask(destination / relative, pixels)
        blob_coverage, footprint_coverage = fractions(blob, mask)
        retained.append({"id": footprint_id, "mask": mask, "path": relative, "quality": quality,
                         "point_xy": point, "prompt_box_xyxy": box, "mask_area": mask.area,
                         "blob_coverage": blob_coverage, "footprint_coverage": footprint_coverage})
    return retained


def overlap_counts(mask, label):
    from scipy import ndimage

    structure = np.ones((3, 3), dtype=bool)
    pred = mask & ~ndimage.binary_erosion(mask, structure)
    truth = label & ~ndimage.binary_erosion(label, structure)
    radius = RULES["boundary_tolerance_px"]
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
    disk = x*x + y*y <= radius*radius
    return np.array([(pred & ndimage.binary_dilation(truth, structure=disk)).sum(), pred.sum(),
                     (truth & ndimage.binary_dilation(pred, structure=disk)).sum(), truth.sum()],
                    dtype=np.int64)


def propose_footprints(images, originals, predictor, destination=None, permitted=None):
    from anychange_objects import components

    shape = checked_masks(originals, images["after"]).shape[1:]
    arrays = {date: np.asarray(image) for date, image in images.items()}
    change = np.abs(arrays["after"].astype(np.float32) - arrays["before"]).mean(axis=2) / 255
    blobs = {}
    for i, direction in enumerate(DIRECTIONS):
        blobs[direction] = sorted(components(originals[i]), key=lambda obj: obj.area, reverse=True)
    selected = {direction: [blob for blob in items if blob.area >= RULES["min_blob_pixels"]]
                [:RULES["max_blobs_per_direction"]] for direction, items in blobs.items()}
    candidates = {date: {} for date in DATES}
    if any(selected.values()):
        for date in DATES:
            predictor.set_image(arrays[date])
            for direction in DIRECTIONS:
                for index, blob in enumerate(selected[direction]):
                    key = (direction, index)
                    candidates[date][key] = sam_candidates(
                        predictor, blob, shape, destination, f"{direction}_{index+1}_{date}")
        predictor.reset_image()

    proposals = {}
    for i, direction in enumerate(DIRECTIONS):
        visible_date = VISIBLE_DATE[direction]
        other_date = DATES[1 - DATES.index(visible_date)]
        original = originals[i]
        proposed = np.zeros(shape, dtype=bool)
        refined = original.copy()
        rows = []
        for index, blob in enumerate(blobs[direction]):
            key = (direction, index)
            dates = {date: candidates[date].get(key, []) for date in DATES}
            if index >= len(selected[direction]):
                rows.append({"blob": index+1, "blob_area": blob.area, "decision": "outside_prompt_budget"})
                continue
            decision, chosen, evidence = decide(blob, dates[visible_date], dates[other_date], change)
            rows.append({"blob": index+1, "blob_area": blob.area, "decision": decision,
                         "visible_date": visible_date, "selected_candidate": chosen["id"] if chosen else None,
                         "evidence": evidence,
                         "candidates": {date: [{k: v for k, v in item.items() if k != "mask"}
                                               for item in items] for date, items in dates.items()}})
            if chosen:
                chosen["mask"].draw(proposed)
                if permitted is not None:
                    y0, y1, x0, x1 = chosen["mask"].box
                    rows[-1]["candidate_outside_pixels_added"] = int(np.count_nonzero(
                        chosen["mask"].pixels & ~permitted[y0:y1, x0:x1] & ~original[y0:y1, x0:x1]))
                if decision == "whole_building_candidate":
                    chosen["mask"].draw(refined)
        proposals[direction] = proposed, refined, rows
    return proposals


def evaluate_pair(images, originals, sample, destination, predictor, config, group):
    destination.mkdir()
    (destination / "candidates").mkdir()
    shape = checked_masks(originals, images["after"]).shape[1:]
    vertices = config["polygons"].get(sample.sample_id)
    polygon_source = "provided"
    if vertices is None:
        height, width = shape
        vertices = [[0, 0], [width//2-1, 0], [width//2-1, height-1], [0, height-1]]
        polygon_source = "synthetic left-half demonstration"
    permitted = polygon_mask(shape, vertices)
    result = {"sample_id": sample.sample_id, "group": group, "polygon": {"vertices": vertices,
              "source": polygon_source}, "directions": {}}
    outputs = {}
    proposals = propose_footprints(images, originals, predictor, destination, permitted)
    for i, direction in enumerate(DIRECTIONS):
        original = originals[i]
        visible_date = VISIBLE_DATE[direction]
        proposed, refined, rows = proposals[direction]
        label = read_mask(sample.new, "label1") if direction == "construction" else read_mask(sample.demolished, "label2")
        original_count = int(np.count_nonzero(original & ~permitted))
        refined_count = int(np.count_nonzero(refined & ~permitted))
        proposed_count = int(np.count_nonzero((original | proposed) & ~permitted))
        stats = {"original_screening_outside_pixels": original_count,
                 "eligible_refinement_outside_pixels": refined_count,
                 "eligible_outside_delta": refined_count - original_count,
                 "all_proposed_footprints_outside_pixels": proposed_count,
                 "all_proposed_outside_delta": proposed_count - original_count}
        metrics = {}
        for mode, mask in (("original", original), ("refined", refined)):
            meter = PixelMetrics()
            meter.update(mask, label)
            metrics[mode] = {**meter.compute(), **boundary_metrics(overlap_counts(mask, label))}
        delta = refined & ~original
        metrics["false_pixels_added"] = int(np.count_nonzero(delta & ~label))
        metrics["true_pixels_added"] = int(np.count_nonzero(delta & label))
        result["directions"][direction] = {"blobs": rows, "outside_polygon": stats, "metrics": metrics}
        for name, mask in (("original", original), ("proposed", proposed), ("refined", refined), ("label", label)):
            save_mask(destination / f"{direction}_{name}.png", mask)
        make_overlay(destination / f"{direction}_overlay.jpg", images, visible_date, original, proposed,
                     refined, label, vertices)
        outputs[direction] = (original, refined, label)
    write_json(destination / "decisions.json", result)
    return result, outputs


def make_overlay(path, images, visible_date, original, proposed, refined, label, vertices):
    other = DATES[1 - DATES.index(visible_date)]
    visible = images[visible_date]
    w, h = visible.size
    board = Image.new("RGB", (2*w, 2*(h+26)), "#171c23")
    panels = [
        (f"{other.title()} image", images[other]),
        (f"{visible_date.title()} image | Original change (purple)", draw_overlay(visible, original, "#aa72ec")),
        ("Review footprints (amber) | Eligible additions (green)",
         draw_overlay(draw_overlay(visible, proposed & ~original, "#ffc257"), refined & ~original, "#13c788")),
        ("Reference change (blue) | False area added (red)",
         draw_overlay(draw_overlay(visible, label, "#65bdff"), refined & ~original & ~label, "#eb3e5b")),
    ]
    for i, (text, image) in enumerate(panels):
        x, y = i % 2 * w, i // 2 * (h + 26)
        if i:
            ImageDraw.Draw(image).line([tuple(pt) for pt in (*vertices, vertices[0])], fill="#ffffff", width=2)
        board.paste(image, (x, y+26))
        ImageDraw.Draw(board).text((x+8, y+5), text, fill="white")
    board.save(path, quality=86)


def smoke_fixtures(path):
    """Labeled geometric fixtures isolate the decision rules from SAM variability."""
    from anychange_objects import ObjectMask

    def mask(rectangles):
        pixels = np.zeros((64, 64), dtype=bool)
        for y0, y1, x0, x1 in rectangles:
            pixels[y0:y1, x0:x1] = True
        return pixels

    roof = [(12, 32, 12, 32)]
    half = [(12, 32, 12, 23)]
    right = [(12, 32, 34, 51)]
    bridge = [(20, 22, 23, 43)]
    cases = [
        ("incomplete_roof", half, [roof], [], roof, "whole_building_candidate"),
        ("adjacent_roofs", half + right + bridge, [roof, right], [], roof + right, "multiple_roofs_review"),
        ("partial_extension", [(12, 32, 28, 38)], [[(12, 32, 12, 38)]], [roof],
         [(12, 32, 32, 38)], "persistent_roof_or_extension_review"),
    ]
    result = {}
    for name, blob_rects, current, previous, truth_rects, expected in cases:
        original, truth = mask(blob_rects), mask(truth_rects)
        blob = ObjectMask.from_mask(original)
        def candidates(spec):
            items = []
            for index, rectangles in enumerate(spec):
                obj = ObjectMask.from_mask(mask(rectangles))
                coverage, support = fractions(blob, obj)
                items.append({"id": str(index), "mask": obj, "quality": 0.95,
                              "blob_coverage": coverage, "footprint_coverage": support})
            return items
        before_roofs = mask([rect for footprint in previous for rect in footprint])
        after_roofs = mask([rect for footprint in current for rect in footprint])
        before = np.repeat(np.where(before_roofs, 180, 40)[..., None], 3, axis=2).astype(np.uint8)
        after = np.repeat(np.where(after_roofs, 180, 40)[..., None], 3, axis=2).astype(np.uint8)
        change = np.abs(after.astype(np.float32) - before).mean(axis=2) / 255
        decision, chosen, _ = decide(blob, candidates(current), candidates(previous), change)
        if decision != expected:
            raise AssertionError(f"{name}: expected {expected}, got {decision}")
        refined = original.copy()
        if decision == "whole_building_candidate":
            chosen["mask"].draw(refined)
        original_iou = np.count_nonzero(original & truth) / np.count_nonzero(original | truth)
        refined_iou = np.count_nonzero(refined & truth) / np.count_nonzero(refined | truth)
        assert (refined_iou > original_iou if name == "incomplete_roof" else np.array_equal(refined, original))
        for kind, pixels in (("original", original), ("refined", refined), ("label", truth)):
            save_mask(path / f"{name}_{kind}.png", pixels)
        for date, pixels in (("before", before), ("after", after)):
            Image.fromarray(pixels).save(path / f"{name}_{date}.png")
        result[name] = {"decision": decision, "original_iou": original_iou, "refined_iou": refined_iou}
    return result


def write_report(path, results, config, examples):
    text = [
        "# Directional building-footprint refinement pilot", "",
        "Locally prompted SAM masks are footprint candidates. The two-date check uses a matching mask on "
        "the opposite date and RGB change evidence relative to the surrounding area. These cues can be "
        "affected by view angle, shadows, and alignment.", "",
        f"Smoke used {len(config['pairs']['val'])} real labeled validation pairs plus three labeled geometric "
        f"fixtures. Held-out results use {len(config['pairs']['test'])} fixed-seed S2Looking test pairs.", "",
        "| Direction | Mask | IoU | Boundary F1 | False pixels added | True pixels added |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for direction, row in results.items():
        for mode in ("original", "refined"):
            metrics = row[mode]
            text.append(f"| {direction} | {mode} | {metrics['iou']:.2%} | {metrics['boundary_f1']:.2%} | "
                        f"{row['false_pixels_added'] if mode == 'refined' else 0:,} | "
                        f"{row['true_pixels_added'] if mode == 'refined' else 0:,} |")
    text += ["", f"Boundary F1 matches boundary pixels within {RULES['boundary_tolerance_px']} native pixels. "
             "False area added is new predicted area outside the directional change annotation. "
             "S2Looking labels supply change masks, and the geometric fixtures supply known roof layouts.",
             "", "The original mask remains the screening basis. Per-pair decisions record outside-polygon counts "
             "for the original, eligible refinements, and all review proposals. Pairs without a supplied polygon "
             "use a synthetic left-half example.", "", "## Held-out overlays", ""]
    for direction, rows in examples.items():
        gains = [row for row in rows if row["iou_gain"] > 0]
        false_adds = [row for row in rows if row["false_pixels_added"] > 0]
        if gains:
            best = max(gains, key=lambda row: row["iou_gain"])
            text.append(f"- {direction.title()} IoU gain of {best['iou_gain'] * 100:.2f} points. "
                        f"[Overlay]({best['path']})")
        if false_adds:
            worst = max(false_adds, key=lambda row: row["false_pixels_added"])
            text.append(f"- {direction.title()} added {worst['false_pixels_added']:,} false pixels. "
                        f"[Overlay]({worst['path']})")
        if not gains and not false_adds:
            text.append(f"- {direction.title()} had no area-changing refinements. [Example]({rows[0]['path']})")
    path.write_text("\n".join(text), encoding="utf-8")


def sam_predictor(checkpoint, device):
    import torch
    from torchange.models.segment_any_change.segment_anything import SamPredictor, sam_model_registry

    torch.set_num_threads(4)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("SAM CUDA is unavailable")
    model = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
    return SamPredictor(model.to(device).eval())


def review_pair(directory, checkpoint, device, building_model=None, coverage=INSTANCE_COVERAGE_PERCENT):
    coverage = validate_coverage(coverage)
    originals = np.load(directory / "masks.npy", allow_pickle=False)
    generator = None
    detector = None
    for i, direction in enumerate(DIRECTIONS):
        date = VISIBLE_DATE[direction]
        image = read_rgb(directory / f"{date}.png")
        ids_path = directory / f"{date}_instances.png"
        if ids_path.is_file():
            with Image.open(ids_path) as png:
                ids = np.array(png)
            instances = ((label, ids == label) for label in np.unique(ids) if label)
            source = "Supplied building instances"
        elif building_model is not None:
            if detector is None:
                processor, detector = load_rfdetr(building_model, device)
            instances = rfdetr_instances(image, processor, detector)
            source = "RF-DETR building instances"
        else:
            if generator is None:
                from torchange.models.segment_any_change.simple_maskgen import SimpleMaskGenerator
                model = sam_predictor(checkpoint, device).model
                generator = SimpleMaskGenerator(model, points_per_side=16, points_per_batch=8,
                                                pred_iou_thresh=0.78, stability_score_thresh=0.92)
            # The fixed point grid sees the image alone. ChangeFormer is applied only during voting.
            from torchange.models.segment_any_change.segment_anything.utils.amg import rle_to_mask
            data = generator.generate_with_image_embedding(**generator.image_encoder(np.asarray(image)))
            instances = ((index, rle_to_mask(rle)) for index, (rle, area) in
                         enumerate(zip(data["rles"], data["areas"]), start=1)
                         if 64 <= int(area) <= image.width * image.height * 0.15)
            source = "Automatic SAM object candidates"
        proposed, refined, details, detected = vote_instances(originals[i], instances, coverage)
        np.savez_compressed(directory / f"{direction}.npz", proposed=proposed, refined=refined)
        write_json(directory / f"{direction}.json", {"source": source, "detected": detected,
                                                     "threshold_percent": coverage,
                                                     "instances": details})


def worker(directory):
    config = json.loads((directory / "config.json").read_text())
    checkpoint = Path(config["sam_checkpoint"])
    if checkpoint_digest(checkpoint) != config["sam_checkpoint_sha256"]:
        raise ValueError("SAM checkpoint changed between extraction and refinement")
    predictor = sam_predictor(checkpoint, config["device"])
    device = str(predictor.device)
    meters = {direction: {mode: PixelMetrics() for mode in ("original", "refined")} for direction in DIRECTIONS}
    boundaries = {direction: {mode: np.zeros(4, dtype=np.int64) for mode in ("original", "refined")}
                  for direction in DIRECTIONS}
    added = {direction: Counter() for direction in DIRECTIONS}
    decisions = {split: Counter() for split in config["pairs"]}
    examples = {direction: [] for direction in DIRECTIONS}
    for split, ids in config["pairs"].items():
        samples = {sample.sample_id: sample for sample in index_split(Path(config["dataset"]), split)[0]}
        parent = directory / split
        parent.mkdir()
        for sid in ids:
            sample = samples[sid]
            images = {date: read_rgb(getattr(sample, date)) for date in DATES}
            original = np.load(directory / "changeformer" / f"{split}_{sid}.npy", allow_pickle=False)
            result, outputs = evaluate_pair(images, original, sample, parent / sid, predictor, config, split)
            for direction, row in result["directions"].items():
                decisions[split].update(blob["decision"] for blob in row["blobs"])
                if split != "test":
                    continue
                first, refined, label = outputs[direction]
                for mode, mask in (("original", first), ("refined", refined)):
                    meters[direction][mode].update(mask, label)
                    boundaries[direction][mode] += overlap_counts(mask, label)
                delta = refined & ~first
                added[direction]["false_pixels_added"] += int(np.count_nonzero(delta & ~label))
                added[direction]["true_pixels_added"] += int(np.count_nonzero(delta & label))
                stats = row["metrics"]
                examples[direction].append({"path": f"{split}/{sid}/{direction}_overlay.jpg",
                                            "iou_gain": stats["refined"]["iou"] - stats["original"]["iou"],
                                            "false_pixels_added": stats["false_pixels_added"]})
            print(f"{split}/{sid} processed", flush=True)
    results = {}
    for direction in DIRECTIONS:
        results[direction] = {mode: {**meter.compute(), **boundary_metrics(boundaries[direction][mode])}
                              for mode, meter in meters[direction].items()}
        results[direction].update(added[direction])
    write_report(directory / "report.md", results, config, examples)
    write_json(directory / "summary.json", {"status": "completed", "sam_device": device,
                                          "decision_counts": decisions, "held_out": results,
                                          "checkpoint_source": "Directional ChangeFormer and locally prompted SAM ViT-B"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--sam-checkpoint", type=Path, default=ROOT / "Models/AnyChange/sam_vit_b_01ec64.pth")
    parser.add_argument("--sam-python", type=Path, default=ROOT / ".venv-anychange/bin/python")
    parser.add_argument("--smoke-id", nargs="+", default=["3431", "923", "3941"])
    parser.add_argument("--test-pairs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--polygons", type=Path, help="JSON object mapping sample IDs to pixel vertices")
    parser.add_argument("--sam-worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--review-pair", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--building-model", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--coverage", type=int, choices=COVERAGE_OPTIONS, default=INSTANCE_COVERAGE_PERCENT,
                        help="Minimum instance overlap percentage for --review-pair")
    args = parser.parse_args()
    if args.review_pair:
        return review_pair(args.review_pair, args.sam_checkpoint, args.device, args.building_model, args.coverage)
    if args.sam_worker:
        return worker(args.sam_worker)

    import torch
    from changeformer_pair import ChangeFormerPair

    dataset = args.dataset.resolve()
    val, test = (index_split(dataset, split)[0] for split in ("val", "test"))
    by_id = {sample.sample_id: sample for sample in val}
    if (not 1 <= args.test_pairs <= len(test) or len(set(args.smoke_id)) != len(args.smoke_id)
            or not set(args.smoke_id) <= by_id.keys()):
        parser.error("Choose distinct available smoke IDs and a valid held-out sample size")
    test = [test[index] for index in np.random.default_rng(args.seed).choice(len(test), args.test_pairs, replace=False)]
    samples = {"val": [by_id[sid] for sid in args.smoke_id], "test": test}
    polygons = json.loads(args.polygons.read_text()) if args.polygons else {}
    if not isinstance(polygons, dict):
        parser.error("Polygons must be a JSON object mapping sample IDs to pixel vertices")
    torch.set_num_threads(4)
    root_runs = ROOT / "Runs"
    settings = json.loads((ROOT / "Code/reviewer_models.json").read_text())["changeformer"]
    directional = ChangeFormerMasks(root_runs, dataset, args.device, selection=settings)
    adapter = ChangeFormerPair(directional.checkpoints, args.device)
    directory = create_run("changeformer-sam-footprints", "pilot")
    (directory / "changeformer").mkdir()
    fixtures = directory / "smoke-fixtures"
    fixtures.mkdir()
    smoke = smoke_fixtures(fixtures)
    write_json(fixtures / "summary.json", smoke)
    config = {
        "split": "test", "dataset": str(dataset), "device": args.device, "seed": args.seed,
        "changeformer": directional.checkpoints, "sam_backbone": "vit_b",
        "sam_checkpoint": str(args.sam_checkpoint.resolve()), "sam_checkpoint_sha256": checkpoint_digest(args.sam_checkpoint),
        "rules": RULES, "pairs": {split: [sample.sample_id for sample in selected] for split, selected in samples.items()},
        "polygons": polygons, "screening_basis": "original directional ChangeFormer mask",
    }
    write_json(directory / "config.json", config)
    write_json(directory / "summary.json", {"status": "running"})
    print(f"Run: {directory}", flush=True)
    try:
        for split, selected in samples.items():
            for sample in selected:
                before, after = read_rgb(sample.before), read_rgb(sample.after)
                pred = checked_masks(adapter.predict_masks(before, after), after)
                np.save(directory / "changeformer" / f"{split}_{sample.sample_id}.npy", pred, allow_pickle=False)
        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        subprocess.run([str(args.sam_python.absolute()), str(Path(__file__).resolve()),
                        "--sam-worker", str(directory)], check=True)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        write_json(directory / "summary.json", {"status": "failed", "error": str(error)})
        raise
    print(f"Results: {directory / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
