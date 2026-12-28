"""Shared COCO projection and annotation-derived targets for pairs and histories.

RGB, geometric support and annotation validity are independent. In exhaustive
COCO mode an empty class set is valid, including on an image with no polygons.
"""
from __future__ import annotations

import base64
from collections import defaultdict
import io
from pathlib import Path

import numpy as np
from PIL import Image

from .io import read_json
from scripts.real_eval.real_gt_metrics import derive_labels


SCOPE = "selected target-class differences on common annotated support; outside unknown"
COCO_SCOPE = "selected COCO class differences on common valid pixels, including empty class sets"


PALETTE = np.array([[240, 96, 84], [67, 169, 145], [98, 135, 220], [233, 177, 69],
                    [166, 110, 204], [80, 187, 204], [228, 119, 178], [169, 171, 68],
                    [210, 136, 71], [107, 155, 109], [142, 147, 163]], dtype=np.uint8)


def resolve_path(value, parent):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else parent / path).resolve()


def project_masks(packed, matrix, bbox, support):
    """Use the RGB crop's source-to-anchor H and rectangle; discrete nearest sampling."""
    import cv2
    x, y, width, height = bbox
    matrix = np.asarray(matrix, dtype=np.float64)
    if (packed.dtype != np.uint16 or packed.ndim != 2 or matrix.shape != (3, 3)
            or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12
            or support.dtype != bool or support.shape != (height, width)):
        raise ValueError("Invalid annotation raster, geometry, rectangle or crop support")
    shift = np.array([[1., 0, -x], [0, 1., -y], [0, 0, 1.]])
    result = cv2.warpPerspective(packed, shift @ matrix, (width, height), flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    result[~support] = 0
    return result


def check_history_geometry(alignment, fp):
    """Validate the saved inverse field once per source, also on cache hits."""
    dense = alignment.get("dense_geometry")
    if dense is None:
        matrix = np.asarray(alignment.get("matrix"), dtype=float)
        if (alignment.get("method") == "geoscd" or matrix.shape != (3, 3)
                or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12):
            raise ValueError("Invalid source-to-earliest-anchor matrix")
        return
    if (alignment.get("method") != "geoscd" or alignment.get("review") != "accept"
            or "matrix" in alignment or dense.get("type") != "dense_reference_grid"
            or dense.get("model_grid") != [518, 518]):
        raise ValueError("Expected reviewed GeoSCD geometry on the earliest reference grid")
    path = Path(dense["path"]).resolve()
    if str(path) not in fp.files:
        fp.add(path, dense["sha256"])
    elif fp.files[str(path)] != dense["sha256"]:
        raise ValueError("Conflicting saved dense geometry hashes")


def project_history_masks(packed, alignment, bbox, support, samplers):
    """Reuse the frame's RGB coordinates, with nearest sampling for COCO bitsets."""
    if "dense_geometry" not in alignment:
        return project_masks(packed, alignment["matrix"], bbox, support)
    from .saved_geometry import FrameSampler
    dense = alignment["dense_geometry"]
    key = (dense["sha256"], tuple(dense["reference_shape"]), tuple(dense["source_shape"]))
    if key not in samplers:
        samplers[key] = FrameSampler(alignment)
    labels = samplers[key].warp(packed, bbox, nearest=True)
    labels[~support] = 0
    return labels


def annotation_policy(background):
    if not background:
        return {}
    return dict(coco_background=True, target_scope=COCO_SCOPE,
                negative_policy="all absent COCO classes are negative on valid pixels, even on empty images",
                unknown_policy="missing images, invalid geometry, crowd, ignore and conflicting alternatives")


def annotation_raster(source, image, background):
    """Keep validity separate so all 16 category bits remain available."""
    from .segmentation.data import rasterize_annotations
    annotations = source["annotations"].get(str(image["image_id"]), [])
    result = rasterize_annotations(annotations, image["height"], image["width"],
                                   source["channel_map"], return_known=background)
    if not background:
        return result, None
    packed, known = result
    return packed, known.astype(np.uint16)


def project_observation(raster, alignment, bbox, support, samplers):
    if raster is None:
        return {"packed": np.zeros(support.shape, np.uint16), "support": support}, "missing_annotation_image"
    packed, known = raster
    arrays = {"packed": project_history_masks(packed, alignment, bbox, support, samplers), "support": support}
    if known is not None:
        arrays["known"] = project_history_masks(known, alignment, bbox, support, samplers).astype(bool)
    return arrays, "projected" if known_mask(arrays).any() else "unannotated_crop"


def known_mask(state):
    """Legacy rasters have no validity plane and only supervise annotated pixels."""
    return state["known"] if "known" in state else state["packed"] != 0


def year_consensus(observations):
    """All alternatives must annotate and agree; disagreement is unknown, never a new date."""
    first = observations[0]
    support = np.logical_and.reduce([row["support"] for row in observations])
    known = support.copy()
    for row in observations:
        known &= known_mask(row) & (row["packed"] == first["packed"])
    packed = np.where(known, first["packed"], 0).astype(np.uint16)
    return {"packed": packed, "support": support,
            **({"known": known} if any("known" in row for row in observations) else {}),
            "possible_targets": np.bitwise_or.reduce([row["packed"] for row in observations])}


def target_difference(before, after, channels, radius):
    """Adapt the existing annotation-change evaluator to selected target channels."""
    support = before["support"] & after["support"]
    old, new = before["packed"], after["packed"]
    old_known, new_known = known_mask(before), known_mask(after)
    known = support & old_known & new_known
    layers = []
    for channel in channels:
        # Bit 0 retains known annotation support even when this target is absent.
        # Bit 1 represents the selected target. Original bitsets are never collapsed.
        a = old_known.astype(np.uint16) | (((old & (1 << channel)) != 0).astype(np.uint16) << 1)
        b = new_known.astype(np.uint16) | (((new & (1 << channel)) != 0).astype(np.uint16) << 1)
        layers.append(derive_labels(a, b, known, 2, radius))
    stack = np.stack(layers)
    target = np.full(support.shape, 255, dtype=np.uint8)
    target[np.all(stack == 0, axis=0)] = 0
    target[np.any(stack == 1, axis=0)] = 1
    selected_bits = sum(1 << channel for channel in channels)
    raw_changed = ((old & selected_bits) != (new & selected_bits)) & known
    ambiguous = raw_changed & (target == 255)
    return target, stack, support, ambiguous


def event_target(before, after, channels, radius=1, min_known_pixels=64,
                 min_known_fraction=.001, min_changed_pixels=8):
    target, layers, support, ambiguous = target_difference(before, after, channels, radius)
    known = int((target != 255).sum())
    changed = int((target == 1).sum())
    geometric = int(support.sum())
    fraction = known / geometric if geometric else 0.0
    selected_bits = sum(1 << channel for channel in channels)
    possible = before.get("possible_targets", before["packed"]) | after.get("possible_targets", after["packed"])
    uncomparable = int(((target == 255) & ((possible & selected_bits) != 0)).sum())
    result = {"label": "", "review_status": "unreviewed", "comparable": "unknown",
              "known_pixels": known, "changed_pixels": changed,
              "stable_pixels": int((target == 0).sum()), "unknown_pixels": int((target == 255).sum()),
              "known_fraction": fraction, "boundary_ambiguous_pixels": int(ambiguous.sum()),
              "uncomparable_target_pixels": uncomparable,
              "target_scope": COCO_SCOPE if "known" in before or "known" in after else SCOPE,
              "label_kind": "annotation_derived",
              "event_type": "", "reason": ""}
    if not known:
        result["reason"] = "no_common_annotation_support"
    elif known < min_known_pixels or fraction < min_known_fraction:
        result["reason"] = "insufficient_common_annotation_support"
    elif changed >= min_changed_pixels:
        result.update(label=1, review_status="derived", comparable="annotation_support_only",
                      event_type="annotation_change", reason="target_difference_on_annotated_support")
    elif changed or ambiguous.any():
        result["reason"] = "tiny_or_boundary_ambiguous_difference"
    elif uncomparable:
        result["reason"] = "target_annotations_without_comparable_support"
    else:
        result.update(label=0, review_status="derived", comparable="annotation_support_only",
                      event_type="annotation_stable", reason="stable_on_annotated_support_only")
    return result, target, layers


def _thumbnail(array):
    image = Image.fromarray(array)
    image.thumbnail((128, 128))
    stream = io.BytesIO()
    image.save(stream, "PNG")
    return '<img loading="lazy" src="data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode() + '">'


def mask_rgb(packed, categories, known=None):
    colors = np.full((*packed.shape, 3), 115, dtype=np.uint8)
    if known is not None:
        colors[known] = 28
    # Blend overlaps for display only; stored bitsets preserve every label.
    total, count = np.zeros_like(colors, dtype=np.float32), np.zeros(packed.shape, dtype=np.float32)
    for i in range(len(categories)):
        mask = (packed & (1 << i)) != 0
        total[mask] += PALETTE[i % len(PALETTE)]
        count[mask] += 1
    colors[count > 0] = (total[count > 0] / count[count > 0, None]).astype(np.uint8)
    return colors


def load_annotation_source(manifest_path, fingerprints):
    """Read exact reviewed COCO bytes and retain all multilabel channels."""
    fp = fingerprints
    manifest_path = Path(manifest_path).expanduser().resolve()
    fp.add(manifest_path)
    manifest = read_json(manifest_path)
    source = manifest.get("source", {})
    if not source.get("coco_json") or not source.get("coco_sha256"):
        raise ValueError("Annotation manifest needs source.coco_json and source.coco_sha256; "
                         "use the reviewed temporal/semantic manifest, not a bare COCO file")
    coco_path = resolve_path(source["coco_json"], manifest_path.parent)
    fp.add(coco_path, source["coco_sha256"])
    coco = read_json(coco_path)
    categories = sorted(coco["categories"], key=lambda c: c["id"])
    if (not 1 <= len(categories) <= 16 or len({c["id"] for c in categories}) != len(categories)
            or len({c["name"] for c in categories}) != len(categories)
            or any(type(c["id"]) is not int or c["id"] < 0 for c in categories)):
        raise ValueError("Expected 1–16 uniquely named categories with nonnegative integer IDs")
    if {(c["id"], c["name"]) for c in manifest["categories"]} != {(c["id"], c["name"]) for c in categories}:
        raise ValueError("COCO categories differ from the annotation manifest")
    channel_map = {c["id"]: i for i, c in enumerate(categories)}
    coco_images = {str(row["id"]): row for row in coco["images"]}
    if len(coco_images) != len(coco["images"]):
        raise ValueError("Duplicate COCO image ID")
    by_hash, annotations, ids = {}, defaultdict(list), set()
    for row in manifest["images"]:
        if not row.get("sha256"):
            continue
        if row["sha256"] in by_hash:
            raise ValueError("Ambiguous duplicate image SHA in annotation manifest")
        by_hash[row["sha256"]] = row
    for annotation in coco.get("annotations", []):
        if annotation["id"] in ids:
            raise ValueError("Duplicate COCO annotation ID")
        ids.add(annotation["id"])
        if (str(annotation["image_id"]) not in coco_images
                or annotation["category_id"] not in channel_map):
            raise ValueError("Annotation references an unknown image or category")
        annotations[str(annotation["image_id"])].append(annotation)
    return {"manifest_path": manifest_path, "coco_path": coco_path, "categories": categories,
            "channel_map": channel_map, "images": by_hash, "coco_images": coco_images,
            "annotations": annotations}
