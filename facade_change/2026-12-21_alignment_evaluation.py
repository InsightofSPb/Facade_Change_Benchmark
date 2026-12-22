"""Post-registration comparisons. These functions cannot select or refit H."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import transform_points
from .io import read_json, sha256, strict_json_decoder
from .methods.rgb import RGBScorer


def _native(folder, record, box, filename):
    if sha256(folder / filename) != record["artifact_sha256"][filename]:
        raise ValueError(f"Changed registration output: {filename}")
    with Image.open(folder / filename) as image:
        if box[2] > image.width or box[3] > image.height:
            raise ValueError("Reference does not fit on saved canvas")
        return np.asarray(image.crop(box))


def common_rgb(out, pair_id, index, results, *, _issued=None):
    """Intersect supports back on the earlier native grid, without a second warp."""
    passed = {k: r for k, r in results.items() if r["status"] == "passed"}
    report = {"pair_id": pair_id, "method": "rgb_diff", "mean": dict.fromkeys(passed),
              "reference_pixels": None, "common_pixels": None, "coverage": None}
    if len(passed) < 2:
        return {**report, "reason": "fewer than two passed alignments"}

    inputs, views, common = None, {}, None
    for method, row in passed.items():
        folder = out / row["path"]
        record = read_json(folder / "run.json")
        metrics = row["diagnostics"]
        h, w = metrics["reference_shape"]
        identity = (h, w, metrics["reference_pixels"],
                    *(record["observations"][r]["sha256"] for r in ("reference", "source")))
        if inputs is not None and identity != inputs:
            raise ValueError("Inconsistent native inputs across registration methods")
        inputs = identity
        geometry = folder / "geometry.json"
        if sha256(geometry) != record["artifact_sha256"]["geometry.json"]:
            raise ValueError("Geometry fingerprint mismatch")
        shift = np.array(read_json(geometry)["reference_to_canvas"])
        x, y = map(int, shift[:2, 2])
        if min(x, y) < 0 or not np.array_equal(shift, [[1, 0, x], [0, 1, y], [0, 0, 1]]):
            raise ValueError("Expected integer reference-to-canvas translation")
        view = (folder, record, (x, y, x + w, y + h))
        overlap = _native(*view, "overlap.png") == 255
        if overlap.sum() != metrics["overlap_pixels"]:
            raise ValueError("Inconsistent native overlap")
        common = overlap if common is None else common & overlap
        views[method] = view

    count = int(common.sum())
    denominator = inputs[2]
    report.update(reference_pixels=denominator, common_pixels=count,
                  coverage=count / denominator)
    if not count:
        return {**report, "reason": "empty common support"}
    name = f"common-{index:06d}.png"
    Image.fromarray(common).save(out / name)
    if _issued is not None:
        _issued[name] = sha256(out / name)
    report["support"] = name
    scorer = RGBScorer("rgb_diff")
    for method, view in views.items():
        scores = scorer(_native(*view, "reference_rgb.png"),
                        _native(*view, "source_rgb.png"), common)
        if not np.array_equal(np.isfinite(scores), common):
            raise ValueError("Invalid RGB-DIFF support")
        report["mean"][method] = float(np.mean(scores[common], dtype=np.float64))
    return report


def _reviews(path, digest, known):
    if path is None:
        return {}, None
    raw = Path(path).expanduser().read_bytes()
    data = strict_json_decoder().decode(raw.decode("utf-8"))
    if (not isinstance(data, dict) or data.get("schema") != "cd-registration-review-v1"
            or data.get("pairs_sha256") != digest or not isinstance(data.get("reviews"), list)):
        raise ValueError("Independent reviews must identify this exact input")
    reviews = {}
    for row in data["reviews"]:
        if not isinstance(row, dict) or set(row) - {"pair_id", "identity", "case", "landmarks"}:
            raise ValueError("Invalid review fields")
        pair_id = row.get("pair_id")
        if pair_id not in known or pair_id in reviews:
            raise ValueError("Unknown or duplicate review pair")
        if row.get("identity") not in ("positive", "negative", "unresolved"):
            raise ValueError("Expected independent positive, negative or unresolved identity")
        if "case" in row and row["case"] not in (
                "same_house", "similar_neighbour", "different_bay", "other"):
            raise ValueError("Unknown diagnostic case")
        points = row.get("landmarks", [])
        if not isinstance(points, list):
            raise ValueError("Expected held-out landmark list")
        for point in points:
            if not isinstance(point, dict) or set(point) != {"source", "reference"}:
                raise ValueError("Supply both native landmark roles")
            for xy in point.values():
                if (not isinstance(xy, list) or len(xy) != 2
                        or any(type(v) not in (int, float) or v < 0 for v in xy)):
                    raise ValueError("Expected native x,y pixel centres")
        reviews[pair_id] = row
    return reviews, hashlib.sha256(raw).hexdigest()


def _landmarks(points, metrics):
    if not points or not metrics:
        return {"landmark_count": len(points), "landmark_max_px": None,
                "landmark_median_px": None, "landmark_errors_px": None}
    source, reference = (np.array([p[role] for p in points], dtype=float)
                         for role in ("source", "reference"))
    for xy, role in ((source, "source"), (reference, "reference")):
        if np.any(xy > np.array(metrics[role + "_shape"][::-1]) - 1):
            raise ValueError(f"Held-out landmark outside native {role}")
    prediction = transform_points(source, metrics["source_to_reference"])
    errors = np.linalg.norm(prediction - reference, axis=1)
    return {"landmark_count": len(points), "landmark_max_px": float(errors.max()),
            "landmark_median_px": float(np.median(errors)), "landmark_errors_px": errors.tolist()}


def evaluate(pairs, methods, rows, digest, judgments):
    """Join answers only to finished geometry. Unavailable pairs stay in denominators."""
    reviews, review_hash = _reviews(judgments, digest, {p["pair_id"] for p in pairs})
    lookup = {(r["pair_id"], r["method"]): r for r in rows}
    by_building, cases = {}, []
    for pair in pairs:
        key = pair["pair_id"]
        review = reviews.get(key, {})
        identity = review.get("identity", "unresolved")
        building = pair.get("building_id")
        group = by_building.setdefault(str(building) if building is not None else "", {})
        for method in methods:
            row = lookup.get((key, method), {})
            status = row.get("status", "pending")
            counts = group.setdefault(method, dict.fromkeys((
                "reviewed_positives", "accepted_positives", "reviewed_negatives",
                "accepted_negatives", "unresolved", "unavailable", "failed", "pending"), 0))
            if status in ("unavailable", "failed", "pending"):
                counts[status] += 1
            if identity == "unresolved":
                counts["unresolved"] += 1
            else:
                counts[f"reviewed_{identity}s"] += 1
                counts[f"accepted_{identity}s"] += int(status == "passed")
            cases.append({
                "pair_id": key, "building_id": building, "method": method, "status": status,
                "identity": identity, "case": review.get("case"),
                **_landmarks(review.get("landmarks", []), row.get("diagnostics")),
            })
    for group in by_building.values():
        for counts in group.values():
            for label in ("positive", "negative"):
                n = counts[f"reviewed_{label}s"]
                counts[label + "_acceptance"] = counts[f"accepted_{label}s"] / n if n else None
    return {"pairs_sha256": digest, "judgments_sha256": review_hash,
            "by_building": by_building, "cases": cases}
