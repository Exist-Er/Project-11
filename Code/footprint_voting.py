"""Pure mask overlap rules, independent of model runtimes."""

import numpy as np

DIRECTIONS = ("construction", "demolition")
VISIBLE_DATE = {"construction": "after", "demolition": "before"}
INSTANCE_COVERAGE_PERCENT = 70
COVERAGE_OPTIONS = (70, 50, 40, 30)


def validate_coverage(coverage):
    if type(coverage) is not int or coverage not in COVERAGE_OPTIONS:
        raise ValueError('Footprint coverage must be 70, 50, 40, or 30 percent')
    return coverage


def vote_instances(change, instances, coverage=INSTANCE_COVERAGE_PERCENT):
    """Rasterize entire independent instances whose change coverage reaches the cutoff."""
    coverage = validate_coverage(coverage)
    proposed, masks, details, detected = sweep_instances(change, instances, (coverage,))
    for row in details:
        row["accepted"] = 100 * row["intersection"] >= coverage * row["area"]
    return proposed, masks[coverage], details, detected


def sweep_instances(change, instances, cutoffs):
    proposed = np.zeros_like(change)
    refined = {cutoff: np.zeros_like(change) for cutoff in cutoffs}
    details = []
    detected = 0
    for instance_id, mask in instances:
        if mask.dtype != np.bool_ or mask.shape != change.shape:
            raise ValueError("Instance masks must share the original image grid")
        area = np.count_nonzero(mask)
        if not area:
            continue
        detected += 1
        intersection = np.count_nonzero(mask & change)
        if not intersection:
            continue
        proposed |= mask
        for cutoff, output in refined.items():
            if 100 * intersection >= cutoff * area:
                output |= mask
        details.append({"instance": int(instance_id), "area": int(area), "intersection": int(intersection),
                        "footprint_coverage": intersection / area})
    return proposed, refined, details, detected
