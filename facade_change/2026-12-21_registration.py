"""Strict, private GEO ↔ registration exchange. No temporal-manifest promotion."""
from __future__ import annotations

import hashlib
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from .io import sha256, strict_json_decoder


def read_document(path):
    raw = Path(path).expanduser().read_bytes()
    return strict_json_decoder().decode(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def fields(row, names):
    if not isinstance(row, dict) or set(row) != set(names.split()):
        raise ValueError(f"Expected exactly these fields: {names}")


def _identifier(value):
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ValueError("Missing or ambiguous ID")
    return value


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected lowercase SHA-256")
    return value


def _utc(value):
    # Compare all fractional digits, even past datetime's microsecond precision.
    match = re.fullmatch(
        r"(\d{4}-\d\d-\d\dT\d\d:\d\d(?::\d\d)?)(?:\.(\d+))?(?:Z|\+00:00)",
        value if isinstance(value, str) else "")
    if not match or (match[2] and len(match[1]) != 19):
        raise ValueError("Use ISO UTC timestamps or inclusive start/end bounds")
    return datetime.fromisoformat(match[1]), (match[2] or "").rstrip("0")


def _bounds(value):
    if isinstance(value, str):
        stamp = _utc(value)
        return stamp, stamp
    fields(value, "start end")
    start, end = _utc(value["start"]), _utc(value["end"])
    if end < start:
        raise ValueError("Reversed UTC interval")
    return start, end


def read_candidates(path, media_root):
    if not media_root:
        raise ValueError("Diagnostic pairs require --media-root")
    root = Path(media_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected a local media directory")
    document, digest = read_document(path)
    fields(document, "schema registry_sha256 as_of pairs")
    if document["schema"] != "geo-cd-pairs-v1" or not isinstance(document["pairs"], list):
        raise ValueError("Expected geo-cd-pairs-v1")
    cutoff = _utc(document["as_of"])
    _digest(document["registry_sha256"])
    images, owners, pairs = {}, {}, []
    for row in document["pairs"]:
        fields(row, "pair_id registry_id wall_candidate_id reference source")
        pair_id = _identifier(row["pair_id"])
        if pairs and pairs[-1]["pair_id"] >= pair_id:
            raise ValueError("Pair IDs must be sorted and unique")
        pair = {"pair_id": pair_id, "pairs_sha256": digest, "split": "diagnostic",
                "building_id": _identifier(row["registry_id"]),
                "wall_candidate_id": _identifier(row["wall_candidate_id"])}
        for role in ("reference", "source"):
            frame = row[role]
            fields(frame, "image_id captured_at available_at path sha256")
            image_id = _identifier(frame["image_id"])
            if not re.fullmatch(r"[^:\s]+:\S+", image_id):
                raise ValueError("Expected provider:identifier for each image")
            start, end = _bounds(frame["captured_at"])
            available, last = _bounds(frame["available_at"])
            if end > available or last > cutoff:
                raise ValueError("Full interval must establish capture, availability and cutoff")
            if role == "reference":
                earlier_end = end
            elif earlier_end >= start:
                raise ValueError("Reference capture must strictly precede source")
            file = (root / _identifier(frame["path"])).resolve(strict=True)
            if not file.is_relative_to(root) or not file.is_file():
                raise ValueError("Media must be regular files under --media-root")
            expected = _digest(frame["sha256"])
            if sha256(file) != expected:
                raise ValueError(f"Media SHA-256 mismatch for {image_id}")
            if (images.setdefault(image_id, frame) != frame
                    or owners.setdefault(expected, image_id) != image_id):
                raise ValueError("Conflicting image ID or substituted content")
            pair[role] = {**frame, "image_path": str(file)}
            pair[role + "_id"] = image_id
        pairs.append(pair)
    if not pairs:
        raise ValueError("No diagnostic pairs")
    return pairs, {"pairs_path": str(Path(path).expanduser().resolve()),
                   "pairs_sha256": digest, "media_root": str(root),
                   "registry_sha256": document["registry_sha256"], "as_of": document["as_of"]}


MEASURES = ("source_to_reference", "overlap_pixels", "reference_pixels",
            "source_inlier_hull_fraction", "reference_inlier_hull_fraction")


def registration(rows, config, pairs, methods):
    """Project measured routing outcomes. Preserve failures in full in child runs."""
    if sha256(config["pairs_path"]) != config["pairs_sha256"]:
        raise ValueError("Candidate file changed during registration")
    results = []
    for row in rows:
        metrics = row.get("diagnostics", {})
        completed = row["status"] in {"passed", "rejected"}
        reason = row.get("error")
        if completed:
            reason = "; ".join(metrics["quality_gate"]["reasons"]) or None
        results.append({
            "pair_id": row["pair_id"], "method": row["method"],
            "status": "completed" if completed else row["status"], "reason": reason,
            "quality_passed": metrics["quality_gate"]["passed"] if completed else None,
            **{key: metrics.get(key) for key in MEASURES},
        })
    document = {"schema": "geo-cd-registration-v1",
                "pairs_sha256": config["pairs_sha256"], "results": results}
    validate_registration(document, config["pairs_sha256"], pairs, methods)
    return document


def validate_registration(document, digest, pairs, methods):
    fields(document, "schema pairs_sha256 results")
    if (document["schema"] != "geo-cd-registration-v1"
            or document["pairs_sha256"] != _digest(digest)
            or not isinstance(document["results"], list)):
        raise ValueError("Unexpected registration schema or pairs SHA-256")
    pending = {(pair["pair_id"], method) for pair in pairs for method in methods}
    for row in document["results"]:
        fields(row, "pair_id method status reason quality_passed " + " ".join(MEASURES))
        key = (_identifier(row["pair_id"]), _identifier(row["method"]))
        if key not in pending:
            raise ValueError("Duplicate or unknown registration key")
        pending.remove(key)
        if row["status"] not in ("completed", "failed", "unavailable"):
            raise ValueError("Invalid registration status")
        if row["reason"] is not None or row["quality_passed"] is not True:
            _identifier(row["reason"])
        if row["status"] != "completed":
            if any(row[k] is not None for k in (*MEASURES, "quality_passed")):
                raise ValueError("Incomplete registration cannot claim measured success")
            continue
        overlap, reference = row["overlap_pixels"], row["reference_pixels"]
        if (type(row["quality_passed"]) is not bool or type(overlap) is not int
                or type(reference) is not int or not 0 < overlap <= reference):
            raise ValueError("Invalid gate or overlap denominator")
        for name in MEASURES[-2:]:
            if type(row[name]) not in (int, float) or not 0 <= row[name] <= 1:
                raise ValueError("Invalid inlier hull fraction")
        matrix = np.asarray(row["source_to_reference"], dtype=object)
        if matrix.shape != (3, 3) or any(type(x) not in (int, float) for x in matrix.flat):
            raise ValueError("Expected numeric 3x3 homography")
        matrix = matrix.astype(float)
        if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
            raise ValueError("Invalid native homography")
    return pending
