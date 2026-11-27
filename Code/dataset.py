"""Read and audit the original S2Looking grids without changing their labels."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


SPLIT_COUNTS = {"train": 3500, "val": 500, "test": 1000}
FOLDERS = ("Image1", "Image2", "label", "label1", "label2")
MASK_FOLDERS = FOLDERS[2:]
DATE_FOLDERS = {"before": "Image2", "after": "Image1"}
DIRECTIONS = {"label1": "new construction", "label2": "demolition"}
SEMANTICS_SOURCE = "https://doi.org/10.3390/rs13245094 (Figure 2)"
MASK_VALUES = (0, 255)
MASK_ENCODINGS = {
    "label": "L: 0 background, 255 change",
    "label1": "RGB: (0, 0, 0) background, (0, 0, 255) new construction",
    "label2": "RGB: (0, 0, 0) background, (255, 0, 0) demolition",
}


@dataclass(frozen=True)
class Sample:
    split: str
    sample_id: str
    before: Path
    after: Path
    binary: Path
    new: Path
    demolished: Path

    @property
    def masks(self):
        return self.binary, self.new, self.demolished


def index_split(root, split):
    """Return complete pairs and diagnostics for files missing a counterpart."""
    files = {}
    for folder in FOLDERS:
        directory = Path(root) / split / folder
        if not directory.is_dir():
            raise ValueError(f"Missing dataset directory: {directory}")
        files[folder] = {
            path.stem: path for path in directory.glob("*.png") if path.is_file()
        }

    all_ids = set().union(*(set(paths) for paths in files.values()))
    missing = {
        folder: sorted(all_ids - paths.keys()) for folder, paths in files.items()
    }
    complete_ids = set.intersection(*(set(paths) for paths in files.values()))
    samples = [
        Sample(split, sample_id, *(files[folder][sample_id] for folder in (
            DATE_FOLDERS["before"], DATE_FOLDERS["after"], *MASK_FOLDERS,
        )))
        for sample_id in sorted(complete_ids)
    ]
    return samples, missing, all_ids


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def read_mask_values(path, folder="label"):
    with Image.open(path) as image:
        if folder == "label" and image.mode == "L":
            return np.asarray(image)
        if folder in DIRECTIONS and image.mode == "RGB":
            active = 2 if folder == "label1" else 0
            extrema = image.getextrema()
            if any(high != 0 for index, (_, high) in enumerate(extrema) if index != active):
                raise ValueError(f"Unexpected color channel values in {folder}: {path}")
            return np.asarray(image.getchannel(active))
        raise ValueError(f"Expected {MASK_ENCODINGS[folder]}, found {image.mode}: {path}")


def read_mask(path, folder="label"):
    values = read_mask_values(path, folder)
    if np.any((values != 0) & (values != 255)):
        raise ValueError(f"Expected mask values 0 or 255: {path}")
    return values == 255


def audit_dataset(root):
    root = Path(root).resolve()
    report = {
        "dataset": str(root),
        "date_folders": DATE_FOLDERS,
        "directional_masks": DIRECTIONS,
        "mask_encodings": MASK_ENCODINGS,
        "semantics_source": SEMANTICS_SOURCE,
        "binary_benchmark_target": "label",
        "image_validation": "PNG headers and grid sizes; full pixel decode for previews",
        "splits": {},
    }
    split_ids = {}
    preview_candidates = {}
    for split, expected_count in SPLIT_COUNTS.items():
        samples, missing, split_ids[split] = index_split(root, split)
        stats = Counter()
        headers = Counter()
        mask_values = {folder: set() for folder in MASK_FOLDERS}
        issues = []
        union_mismatches = []
        candidates = []
        for sample in samples:
            try:
                with Image.open(sample.before) as before, Image.open(sample.after) as after:
                    headers[f"{before.mode} {before.size} -> {after.mode} {after.size}"] += 1
                    expected_shape = (before.height, before.width)
                    if before.size != after.size:
                        raise ValueError(f"Image sizes differ: {before.size} and {after.size}")
                masks = []
                for folder, path in zip(MASK_FOLDERS, sample.masks):
                    values = read_mask_values(path, folder)
                    if values.shape != expected_shape:
                        raise ValueError(f"{folder} grid {values.shape} differs from {expected_shape}")
                    if values.dtype != np.uint8:
                        raise ValueError(f"{folder} mask is {values.dtype}, expected uint8")
                    observed = set(np.flatnonzero(np.bincount(values.ravel())).tolist())
                    mask_values[folder].update(observed)
                    if not observed.issubset(MASK_VALUES):
                        raise ValueError(f"{folder} has unexpected values {sorted(observed)}")
                    masks.append(values == 255)
                binary, new, demolished = masks
            except (OSError, ValueError) as error:
                issues.append({"id": sample.sample_id, "error": str(error)})
                continue

            union = new | demolished
            supplied_only = int(np.count_nonzero(binary & ~union))
            directional_only = int(np.count_nonzero(union & ~binary))
            if supplied_only or directional_only:
                union_mismatches.append({
                    "id": sample.sample_id,
                    "supplied_only_pixels": supplied_only,
                    "directional_only_pixels": directional_only,
                })
            new_pixels = int(np.count_nonzero(new))
            demolished_pixels = int(np.count_nonzero(demolished))
            overlap = int(np.count_nonzero(new & demolished))
            stats.update({
                "checked_masks": 1,
                "new_pixels": new_pixels,
                "demolished_pixels": demolished_pixels,
                "supplied_binary_pixels": int(np.count_nonzero(binary)),
                "directional_overlap_pixels": overlap,
                "pairs_with_directional_overlap": int(overlap > 0),
                "supplied_only_pixels": supplied_only,
                "directional_only_pixels": directional_only,
            })
            if split != "test":
                candidates.append((new_pixels, demolished_pixels, sample))

        report["splits"][split] = {
            "expected_pairs": expected_count,
            "complete_pairs": len(samples),
            "missing_by_folder": missing,
            "image_headers": dict(headers),
            "mask_values": {folder: sorted(values) for folder, values in mask_values.items()},
            **stats,
            "pairs_with_union_mismatch": len(union_mismatches),
            "union_mismatches": union_mismatches,
            "errors": issues,
        }
        if split != "test":
            preview_candidates[split] = candidates

    report["cross_split_ids"] = {
        f"{first}/{second}": sorted(split_ids[first] & split_ids[second])
        for first, second in combinations(SPLIT_COUNTS, 2)
    }
    report["passed"] = not any(report["cross_split_ids"].values()) and all(
        split["complete_pairs"] == split["expected_pairs"]
        and split.get("checked_masks", 0) == split["complete_pairs"]
        and not any(split["missing_by_folder"].values())
        and not split["errors"]
        for split in report["splits"].values()
    )
    return report, preview_candidates


def draw_overlay(image, mask, color):
    tint = Image.new("RGB", image.size, color)
    alpha = Image.fromarray(mask.astype(np.uint8) * 165)
    return Image.composite(tint, image, alpha)


def save_preview(sample, target):
    """Show each direction on both dates to make the mapping inspectable."""
    before, after = read_rgb(sample.before), read_rgb(sample.after)
    new = read_mask(sample.new, "label1")
    demolished = read_mask(sample.demolished, "label2")
    # Crop the source grid around a changed area so individual buildings stay visible.
    panels = [((0, 0, before.width, before.height), "Full pair")]
    for mask, label in ((new, "New construction"), (demolished, "Demolition")):
        ys, xs = np.nonzero(mask)
        if not xs.size:
            continue
        x, y = int(np.median(xs)), int(np.median(ys))
        # Center on an actual labelled pixel if separate groups straddle the median.
        nearest = np.argmin((xs - x) ** 2 + (ys - y) ** 2)
        x, y = int(xs[nearest]), int(ys[nearest])
        left = max(0, min(x - 96, before.width - 192))
        top = max(0, min(y - 96, before.height - 192))
        box = (left, top, min(before.width, left + 192), min(before.height, top + 192))
        panels.append((box, label))

    tile, header, row_label = 340, 72, 24
    canvas = Image.new("RGB", (tile * 4, header + (tile + row_label) * len(panels)), "#151b24")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 10), f"S2Looking {sample.split} / {sample.sample_id}   |   Reference annotations", fill="white", font_size=19)
    draw.text((10, 36), "Green = new construction     Orange = demolition", fill="white", font_size=17)
    overlays = []
    for image in (before, after):
        overlay = draw_overlay(image, new, "#35ef87")
        overlays.append(draw_overlay(overlay, demolished, "#ff8229"))
    titles = ("Before (Image2)", "After (Image1)", "Before + reference", "After + reference")
    for column, title in enumerate(titles):
        draw.text((column * tile + 9, header - 17), title, fill="white", font_size=15)
    for row, (box, label) in enumerate(panels):
        y = header + row * (tile + row_label)
        for column, image in enumerate((before, after, *overlays)):
            resized = image.crop(box)
            resampling = Image.Resampling.NEAREST if row else Image.Resampling.LANCZOS
            resized = resized.resize((tile - 8, tile - 8), resampling)
            canvas.paste(resized, (column * tile + 4, y))
        draw.text((10, y + tile - 3), f"{label}   |   pixel bounds {box}", fill="white", font_size=15)
    canvas.save(target)


def write_audit_previews(candidates, split, count, directory):
    ranked = sorted(
        candidates[split], key=lambda item: (min(item[:2]), sum(item[:2])), reverse=True
    )
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for _, _, sample in ranked[:count]:
        path = directory / f"{split}_{sample.sample_id}.png"
        save_preview(sample, path)
        paths.append(str(path))
    return paths
