"""Read experiment reports and curves independently of model inference."""

import csv
import json
from math import isfinite
from pathlib import Path


def experiments(runs):
    records = []
    for path in sorted(runs.glob("*/summary.json"), reverse=True):
        try:
            summary = json.loads(path.read_text())
            config = json.loads(path.with_name("config.json").read_text())
        except (OSError, ValueError):
            continue
        history = path.with_name("history.csv")
        curve = []
        if history.is_file():
            fields = {key: key for key in ("changed_f1", "new_construction_f1", "demolition_f1")}
            directional_field = {
                "construction": "new_construction_f1", "demolition": "demolition_f1",
            }.get(config.get("direction"))
            if directional_field:
                fields[directional_field] = "direction_f1"
            with history.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    try:
                        point = {"epoch": int(row["epoch"]), "train_loss": float(row["train_loss"])}
                    except (KeyError, ValueError, TypeError):
                        continue
                    if point["epoch"] < 1 or not isfinite(point["train_loss"]):
                        continue
                    for metric, column in fields.items():
                        try:
                            value = float(row.get(column))
                        except (ValueError, TypeError):
                            continue
                        if isfinite(value):
                            point[metric] = value
                    curve.append(point)
        records.append({
            "name": path.parent.name,
            "status": "superseded" if summary.get("superseded_by") else summary.get("status"),
            "metrics": summary.get("metrics", {}), "seconds": summary.get("seconds"),
            "source": summary.get("checkpoint_source"), "split": config.get("scoring_split", config.get("split")),
            "progress": {key: summary.get(key) for key in (
                "processed_pairs", "total_pairs", "cached_pairs_reused", "fresh_pairs", "actual_devices", "stage")},
            "selection": {"selected": config.get("selected_pairs"), "available": config.get("split_pairs"),
                          "full_split": config.get("full_split")},
            "curve": curve,
            "comparison": {
                key: summary[key] for key in (
                    "pairs", "initially_missed", "methods", "verdict", "nearest_lower_threshold",
                    "nearest_signed_alert_gap_per_image",
                )
            } if summary.get("date_assisted") and summary.get("methods") else None,
            "has_report": (path.parent / "report.md").is_file(),
        })
    return records


def experiment_report(runs, run_id):
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise FileNotFoundError
    path = (runs / run_id / "report.md").resolve()
    if path != runs.resolve() / run_id / "report.md":
        raise FileNotFoundError
    return path.read_bytes()
