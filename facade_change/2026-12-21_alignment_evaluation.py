"""Post-registration comparisons. These functions cannot select or refit H."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

from .geometry import transform_points
from .io import read_json, sha256, strict_json_decoder
from .methods.rgb import RGBScorer


def _native_image(folder, record, box, filename):
    if sha256(folder / filename) != record["artifact_sha256"][filename]:
        raise ValueError(f"Changed registration output: {filename}")
    with Image.open(folder / filename) as image:
        if box[2] > image.width or box[3] > image.height:
            raise ValueError("Reference does not fit on saved canvas")
        return image.crop(box)


def _native(folder, record, box, filename):
    return np.asarray(_native_image(folder, record, box, filename))


def _reference_views(out, selected, index, expected):
    """Undo integer canvas offsets. GeoSCD is already on the native reference grid."""
    inputs = None
    for method, row in selected.items():
        folder = out / row["path"]
        if index is not None and sha256(folder / "run.json") != index[row["path"] + "/run.json"]:
            raise ValueError(f"Changed registration record: {folder}")
        record = read_json(folder / "run.json")
        metrics = row["diagnostics"]
        geometry = folder / "geometry.json"
        if sha256(geometry) != record["artifact_sha256"]["geometry.json"]:
            raise ValueError("Geometry fingerprint mismatch")
        geometry = read_json(geometry)
        if method == "geoscd_geometry":
            h, w = geometry["reference_native_shape"]
            x = y = 0
            pixels = int((_native(folder, record, (0, 0, w, h), "reference_support.png") == 255).sum())
        else:
            h, w = metrics["reference_shape"]
            pixels = metrics["reference_pixels"]
            shift = np.array(geometry["reference_to_canvas"])
            x, y = map(int, shift[:2, 2])
            if min(x, y) < 0 or not np.array_equal(shift, [[1, 0, x], [0, 1, y], [0, 0, 1]]):
                raise ValueError("Expected integer reference-to-canvas translation")
        hashes = tuple(record["observations"][r]["sha256"] for r in ("reference", "source"))
        identity = (h, w, pixels, *hashes)
        if (inputs is not None and identity != inputs) or (expected is not None and hashes != expected):
            raise ValueError("Inconsistent native inputs across registration methods")
        inputs = identity
        view = (folder, record, (x, y, x + w, y + h))
        overlap = _native(*view, "overlap.png") == 255
        if overlap.sum() != metrics["overlap_pixels"]:
            raise ValueError("Inconsistent native overlap")
        yield method, view, overlap, pixels


def _common_views(out, selected, *, index=None, expected=None):
    views, common, denominator = {}, None, 0
    for method, view, overlap, denominator in _reference_views(out, selected, index, expected):
        common = overlap if common is None else common & overlap
        views[method] = view
    return views, common, denominator


def reference_previews(out, selected, index, expected):
    """Keep the entire reference frame and each method's own overlap for visual review."""
    for method, view, overlap, _ in _reference_views(out, selected, index, expected):
        reference = _native_image(*view, "reference_rgb.png")
        source = _native_image(*view, "source_rgb.png")
        outside = Image.fromarray(~overlap)
        overlay = Image.blend(reference, source, .5)
        overlay.paste((40, 40, 40), mask=outside)
        overlay.thumbnail((1400, 1000))
        residual = ImageChops.difference(reference, source)
        residual.paste((0, 0, 0), mask=outside)
        residual.thumbnail((1400, 1000))
        yield method, (overlay, residual)


def common_rgb(out, pair_id, index, results, *, _issued=None):
    """Intersect supports back on the earlier native grid, without a second warp."""
    passed = {k: r for k, r in results.items() if r["status"] == "passed"}
    report = {"pair_id": pair_id, "method": "rgb_diff", "mean": dict.fromkeys(passed),
              "reference_pixels": None, "common_pixels": None, "coverage": None}
    if len(passed) < 2:
        return {**report, "reason": "fewer than two passed alignments"}

    views, common, denominator = _common_views(out, passed)
    count = int(common.sum())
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


def _appearance(reference, source, support):
    """Reuse the benchmark scorers. Five rows of context preserve the 11x11 SSIM window."""
    rgb, ssim = RGBScorer("rgb_diff"), RGBScorer("ssim")
    total_rgb = total_change = 0.
    h, w = support.shape
    step = max(1, 262144 // w)
    for start in range(0, h, step):
        end = min(start + step, h)
        mask = support[start:end]
        if not mask.any():
            continue
        diff = rgb(reference[start:end], source[start:end], mask)
        total_rgb += diff[mask].sum(dtype=np.float64)
        top = max(0, start - 5)
        rows = slice(top, end + 5)
        change = ssim(reference[rows], source[rows], support[rows])
        total_change += change[start - top:end - top][mask].sum(dtype=np.float64)
    count = int(support.sum())
    return float(total_rgb / count), float(1 - 2 * total_change / count)


def _structure(rgb, interior):
    import cv2

    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 1.)
    dx, dy = (cv2.Sobel(gray, cv2.CV_16S, i, 1 - i) for i in (1, 0))
    dx[~interior] = dy[~interior] = 0
    edge = cv2.Canny(dx, dy, 50, 100, L2gradient=True) != 0
    # Undirected orientations, so reversing the contrast preserves the direction.
    directions = np.full(edge.shape, -1, np.int8)
    angle = np.arctan2(dy[edge].astype(np.float32), dx[edge])
    directions[edge] = np.rint(angle * (8 / np.pi)).astype(np.int8) % 8
    # Sobel responses are integers. Retain the same magnitudes in a fresh replay process.
    mag = np.sqrt(np.square(dx[interior], dtype=np.float32) + np.square(dy[interior], dtype=np.float32))
    if mag.size:
        mag -= mag.mean(dtype=np.float64)
    return directions, mag


def _edge_distances(left, right):
    """Nearest edge for F1, minimum spatial + angular cost for directional Chamfer."""
    import cv2

    pos = np.nonzero(left >= 0)
    angles = left[pos]
    nearest = np.full(angles.shape, np.inf, np.float32)
    cost = nearest.copy()
    for direction in range(8):
        other = right != direction
        if other.all():
            continue
        d = cv2.distanceTransform(other.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[pos]
        # Integer pixel centres have integer squared distances, including exactly 3² at the F1 boundary.
        d = np.sqrt(np.rint(d * d))
        delta = np.abs(angles - direction)
        np.minimum(nearest, d, out=nearest)
        np.minimum(cost, d + np.minimum(delta, 8 - delta), out=cost)
    return float(cost.mean(dtype=np.float64)), float((nearest <= 3).mean())


def _structure_scores(a, b):
    left, x = a
    right, y = b
    denom = np.sqrt(np.sum(x * x, dtype=np.float64) * np.sum(y * y, dtype=np.float64))
    ncc = float(np.clip(np.sum(x * y, dtype=np.float64) / denom, -1, 1)) if denom else None
    has_left, has_right = (left >= 0).any(), (right >= 0).any()
    if not has_left or not has_right:
        return None, (0. if has_left or has_right else None), ncc
    if np.array_equal(left, right):
        return 0., 1., ncc
    forward, recall = _edge_distances(left, right)
    reverse, precision = _edge_distances(right, left)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    return (forward + reverse) / 2, f1, ncc


def alignment_scores(out, selected, index, expected):
    """Score only finished warps, on the same supported reference pixels for each method."""
    import cv2

    views, common, denominator = _common_views(out, selected, index=index, expected=expected)
    count = int(common.sum())
    info = dict(common_pixels=count, common_fraction=count / denominator, compared_methods=len(views))
    if not count:
        return {name: dict(info, score_note="empty common support") for name in views}

    # Trim empty margins for large photos, preserving the reference pixel scale.
    x, y, w, h = cv2.boundingRect(common.view(np.uint8))
    common = common[y:y + h, x:x + w]
    for name, (folder, record, box) in views.items():
        left, top = box[0] + x, box[1] + y
        views[name] = (folder, record, (left, top, left + w, top + h))

    # Keep smoothing, derivative and edge neighbourhoods inside the supported region.
    interior = cv2.erode(common.astype(np.uint8), np.ones((9, 9), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    reference = _native(*next(iter(views.values())), "reference_rgb.png")
    baseline = _structure(reference, interior)
    scores, cache = {}, {}
    for method, view in views.items():
        # A cascade often selects the exact same warp as a standalone method.
        key = (view[1]["artifact_sha256"]["source_rgb.png"], view[2])
        if key in cache:
            if sha256(view[0] / "source_rgb.png") != key[0]:
                raise ValueError(f"Changed registration output: {view[0]}")
        else:
            source = _native(*view, "source_rgb.png")
            rgb, ssim = _appearance(reference, source, common)
            chamfer, f1, ncc = _structure_scores(baseline, _structure(source, interior))
            cache[key] = dict(info, directional_chamfer_px=chamfer, edge_f1_3px=f1,
                              gradient_ncc=ncc, ssim=ssim, rgb_diff=rgb)
        scores[method] = cache[key].copy()
    return scores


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
