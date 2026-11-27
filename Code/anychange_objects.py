"""Object accounting for the validation-only AnyChange comparison."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


@dataclass
class ObjectMask:
    box: tuple
    pixels: np.ndarray
    area: int

    @classmethod
    def from_mask(cls, mask):
        rows, cols = np.nonzero(mask)
        if not rows.size:
            return None
        y0, y1, x0, x1 = int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1
        return cls((y0, y1, x0, x1), mask[y0:y1, x0:x1].copy(), int(rows.size))

    def draw(self, output):
        y0, y1, x0, x1 = self.box
        output[y0:y1, x0:x1] |= self.pixels

    def intersection(self, other):
        y0, y1, x0, x1 = self.box
        v0, v1, u0, u1 = other.box
        top, bottom, left, right = max(y0, v0), min(y1, v1), max(x0, u0), min(x1, u1)
        if top >= bottom or left >= right:
            return 0
        return int(np.count_nonzero(
            self.pixels[top-y0:bottom-y0, left-x0:right-x0]
            & other.pixels[top-v0:bottom-v0, left-u0:right-u0]
        ))

    def iou(self, other):
        overlap = self.intersection(other)
        return overlap / (self.area + other.area - overlap)


def components(mask, min_area=1):
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    result = []
    for index, (ys, xs) in enumerate(ndimage.find_objects(labels), start=1):
        if areas[index] >= min_area:
            result.append(ObjectMask((ys.start, ys.stop, xs.start, xs.stop),
                                     labels[ys, xs] == index, int(areas[index])))
    return result


def matches(predictions, references, threshold):
    if not predictions or not references:
        return {}
    edges = [[pred.iou(ref) >= threshold for ref in references] for pred in predictions]
    matched = maximum_bipartite_matching(csr_matrix(edges), perm_type="column")
    return {index: int(ref) for index, ref in enumerate(matched) if ref >= 0}


def seed_points(scores, threshold, min_area, limit):
    regions = components(scores >= threshold, min_area)
    regions.sort(key=lambda obj: -obj.area)
    points = []
    for index, region in enumerate(regions[:limit], start=1):
        y0, y1, x0, x1 = region.box
        distance = ndimage.distance_transform_edt(np.pad(region.pixels, 1))[1:-1, 1:-1]
        row, col = np.unravel_index(distance.argmax(), distance.shape)
        points.append({
            "prompt_id": index, "x": int(x0 + col), "y": int(y0 + row),
            "score": float(scores[y0 + row, x0 + col]), "area": region.area,
        })
    return points


def classify_proposals(proposals, baseline, *, lower_threshold, rules):
    """Partition native-grid masks before looking at reference annotations."""
    distinct, boundary, records = [], [], []
    for proposal in proposals:
        if lower_threshold and any(proposal.iou(obj) == 1 for obj in baseline):
            continue
        if not lower_threshold and any(proposal.iou(obj) >= rules["duplicate_iou"]
                                       for obj in (*baseline, *distinct, *boundary)):
            kind = "duplicate"
        elif any(
            proposal.intersection(obj) > 0 if lower_threshold else
            (proposal.iou(obj) >= rules["boundary_iou"]
             or proposal.intersection(obj) >= rules["boundary_containment"] * min(proposal.area, obj.area))
            for obj in baseline
        ):
            kind = "boundary"
            boundary.append(proposal)
        else:
            kind = "distinct"
            distinct.append(proposal)
        records.append({"kind": kind, "box_yxyx": proposal.box, "area": proposal.area})
    return distinct, boundary, records


def compare(prediction, distinct, boundary, records, baseline, references, baseline_matches, match_iou):
    """Lock baseline matches and credit only distinct additions against missed references."""
    missed = [index for index in range(len(references)) if index not in baseline_matches.values()]
    added_matches = matches(distinct, [references[index] for index in missed], match_iou)
    categories = {kind: np.zeros_like(prediction) for kind in ("recovered", "boundary", "false_alert")}
    for index, obj in enumerate(distinct):
        obj.draw(categories["recovered" if index in added_matches else "false_alert"])
    for obj in boundary:
        obj.draw(categories["boundary"])
    improved = []
    for pred_index, reference_index in baseline_matches.items():
        original, reference = baseline[pred_index], references[reference_index]
        expanded = np.zeros_like(prediction)
        original.draw(expanded)
        for obj in boundary:
            if obj.intersection(original):
                obj.draw(expanded)
        new_iou = ObjectMask.from_mask(expanded).iou(reference)
        old_iou = original.iou(reference)
        if new_iou > old_iou:
            improved.append({"reference": reference_index, "baseline_iou": old_iou, "expanded_iou": new_iou})
    row = {
        "initially_missed": len(missed), "recovered": len(added_matches),
        "extra_false_alerts": len(distinct) - len(added_matches),
        "duplicates": sum(record["kind"] == "duplicate" for record in records),
        "boundary_proposals": len(boundary), "boundary_improvements": improved,
        "recoveries": [{"prediction": index, "reference": missed[ref],
                        "iou": distinct[index].iou(references[missed[ref]])}
                       for index, ref in added_matches.items()],
        "proposals": records,
    }
    return row, categories
