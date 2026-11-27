"""Pixel metrics shared by training and the benchmark."""

import numpy as np


def _ratio(num, den):
    return num / den if den else 0.0


class PixelMetrics:
    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0
        self.area_error = self.true_area = self.predicted_area = 0
        self.pixels = self.pairs = 0

    def update(self, predicted, reference):
        if predicted.shape != reference.shape or predicted.ndim != 2:
            raise ValueError("Pixel scoring requires two masks on the same image grid")
        intersection = int(np.count_nonzero(predicted & reference))
        actual = int(np.count_nonzero(reference))
        detected = int(np.count_nonzero(predicted))
        self.tp += intersection
        self.fp += detected - intersection
        self.fn += actual - intersection
        self.tn += predicted.size - actual - detected + intersection
        self.area_error += abs(detected - actual)
        self.true_area += actual
        self.predicted_area += detected
        self.pixels += predicted.size
        self.pairs += 1

    def compute(self):
        f1 = _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)
        background_f1 = _ratio(2 * self.tn, 2 * self.tn + self.fp + self.fn)
        return {
            "changed_f1": f1,
            "iou": _ratio(self.tp, self.tp + self.fp + self.fn),
            "precision": _ratio(self.tp, self.tp + self.fp),
            "recall": _ratio(self.tp, self.tp + self.fn),
            "macro_f1": (f1 + background_f1) / 2,
            "changed_area_error_pixels_per_pair": _ratio(self.area_error, self.pairs),
            "changed_area_error_fraction_of_grid": _ratio(self.area_error, self.pixels),
            "pairs": self.pairs,
            "scored_pixels": self.pixels,
            "reference_changed_pixels": self.true_area,
            "predicted_changed_pixels": self.predicted_area,
        }


class ChangeMetrics:
    def __init__(self, directional):
        self.binary = PixelMetrics()
        self.new = PixelMetrics() if directional else None
        self.demolition = PixelMetrics() if directional else None

    def update(self, binary, target_binary, directions=None, target_directions=None):
        self.binary.update(binary, target_binary)
        if self.new is not None:
            self.new.update(directions[0], target_directions[0])
            self.demolition.update(directions[1], target_directions[1])

    def compute(self):
        metrics = self.binary.compute()
        if self.new is not None:
            for name, meter in (("new_construction", self.new), ("demolition", self.demolition)):
                direction = meter.compute()
                metrics[f"{name}_f1"] = direction["changed_f1"]
                metrics[f"{name}_precision"] = direction["precision"]
        return metrics


def boundary_metrics(counts):
    matched_pred, predicted, matched_true, true = map(int, counts)
    precision = matched_pred / predicted if predicted else 0.0
    recall = matched_true / true if true else 0.0
    return {"boundary_precision": precision, "boundary_recall": recall,
            "boundary_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def boundary_counts(predicted, reference):
    def contour(mask):
        padded = np.pad(mask, 1)
        h, w = mask.shape
        interior = mask.copy()
        for y in range(3):
            for x in range(3):
                interior &= padded[y:y+h, x:x+w]
        return mask & ~interior

    def near(mask):
        padded = np.pad(mask, 2)
        h, w = mask.shape
        result = np.zeros_like(mask)
        for y in range(-2, 3):
            for x in range(-2, 3):
                if x*x + y*y <= 4:
                    result |= padded[2+y:2+y+h, 2+x:2+x+w]
        return result

    pred, truth = contour(predicted), contour(reference)
    return np.array([(pred & near(truth)).sum(), pred.sum(), (truth & near(pred)).sum(), truth.sum()])
