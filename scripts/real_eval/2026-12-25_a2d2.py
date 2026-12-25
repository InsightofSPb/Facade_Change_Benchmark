"""X2.0: inventory a declared A2D2 front-centre subset without inference or scoring."""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from facade_change.history_features import Fingerprints
from facade_change.io import (finish_record, load_rgb, new_directory, run_record, sha256,
                              strict_json_decoder, write_json)
from .robustness_common import safe_path


CAMERA = "cam_front_center"
ROOT = Path(__file__).resolve().parents[2]


def _text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"Expected non-empty {key}")
    if key in {"source", "merge_evidence", "split_source", "trip_id", "frame_id"}:
        if value.casefold() in {"unknown", "n/a", "none"}:
            raise ValueError(f"Missing evidence for {key}")
    return value


def _integer(row, key):
    value = row.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected non-negative integer {key}")
    return value


def _read(path, inputs):
    inputs.add(path)
    doc = strict_json_decoder().decode(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return doc


def _mapping(doc):
    """IDs are explicit. Neither row order nor a trailing number implies a merge."""
    _text(doc, "source")
    if doc.get("color_order") != "RGB":
        raise ValueError("Declare RGB colors as #RRGGBB")
    rows = doc.get("labels")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Missing labels")
    by_color, targets, names, channels = {}, {}, {}, {}
    sources, designations = set(), set()
    groups = defaultdict(list)
    required = {"designation", "transformed_id", "target", "channel"}
    for row in rows:
        if not isinstance(row, dict) or not required <= row.keys():
            raise ValueError("Incomplete label row")
        color = _text(row, "color").upper()
        if not re.fullmatch(r"#[0-9A-F]{6}", color) or color in by_color:
            raise ValueError(f"Invalid or duplicate RGB color {color}")
        source = _integer(row, "source_id")
        designation = None if row["designation"] is None else _text(row, "designation")
        identity = (_text(row, "source_class"), designation)
        if source in sources or identity in designations:
            raise ValueError(f"Duplicate source ID or designation for {color}")
        sources.add(source)
        designations.add(identity)
        by_color[color] = row
        kind = _text(row, "kind")
        if kind not in ("class", "background", "ignored", "withheld"):
            raise ValueError(f"Unknown kind for {color}")
        if kind in ("ignored", "withheld") and row["channel"] is not None:
            raise ValueError(f"{kind} must have no output channel")
        if kind == "ignored":
            if row["target"] is not None or row["transformed_id"] is not None:
                raise ValueError("Ignored input must have no target")
            continue
        target_id, name = _integer(row, "transformed_id"), _text(row, "target")
        channel = None if kind == "withheld" else _integer(row, "channel")
        target = (kind, name, channel)
        if (targets.setdefault(target_id, target) != target
                or names.setdefault(name, target_id) != target_id
                or (channel is not None and channels.setdefault(channel, target_id) != target_id)):
            raise ValueError(f"Conflicting transformed ID, target or channel for {color}")
        groups[target_id].append(row)
    for members in groups.values():
        if len(members) > 1:
            for row in members:
                _text(row, "merge_evidence")
    return by_color


def _cardinality(labels):
    """Count declared values independently of numeric ranges and observed pixels."""
    return dict(colors=len(labels), source_classes=len({r["source_class"] for r in labels}),
                source_ids=len({r["source_id"] for r in labels}),
                max_source_id=max(r["source_id"] for r in labels),
                transformed_ids=len({r["transformed_id"] for r in labels} - {None}),
                channels=len({r["channel"] for r in labels} - {None}))


def _frames(doc):
    _text(doc, "split_source")
    rows = doc.get("frames")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty frame list")
    trips, frames, children = {}, {}, defaultdict(list)
    for row in rows:
        if not isinstance(row, dict) or "parent_id" not in row:
            raise ValueError("Declare parent_id, null for originals")
        frame, trip = _text(row, "frame_id"), _text(row, "trip_id")
        split = _text(row, "split")
        if row.get("camera") != CAMERA or split not in ("train", "val", "test"):
            raise ValueError(f"Expected {CAMERA} and explicit train/val/test split for {frame}")
        if trips.setdefault(trip.casefold(), (trip, split)) != (trip, split):
            raise ValueError(f"Trip in multiple splits or inconsistent ID spelling: {trip}")
        if frame.casefold() in frames:
            raise ValueError(f"Duplicate frame_id: {frame}")
        frames[frame.casefold()] = row
        if row["parent_id"] is not None:
            children[_text(row, "parent_id")].append(row)
        elif row.get("crop_xywh") is not None:
            raise ValueError(f"Crop needs a parent: {frame}")
    for parent_id, crops in children.items():
        parent = frames.get(parent_id.casefold())
        if not parent or parent["frame_id"] != parent_id or parent["parent_id"] is not None:
            raise ValueError(f"Missing original parent: {parent_id}")
        for crop in crops:
            if any(crop[key] != parent[key] for key in ("trip_id", "split")):
                raise ValueError(f"Derivative crosses trip or split: {crop['frame_id']}")
    return [(row, children[row["frame_id"]]) for row in rows if row["parent_id"] is None]


def _image(path):
    with Image.open(path) as image:
        if (image.format != "PNG" or image.mode != "RGB" or image.n_frames != 1
                or "transparency" in image.info):
            raise ValueError(f"Expected single native RGB PNG: {path}")
    return load_rgb(path)[0]  # Also rejects high-bit-depth RGB. Never apply EXIF.


def _histogram(mask):
    r, g, b = mask.astype(np.uint32).transpose(2, 0, 1)
    codes, counts = np.unique((r << 16) | (g << 8) | b, return_counts=True)
    return {f"#{code:06X}": int(count) for code, count in zip(codes, counts)}


def _check_input(path, out, label):
    if path.is_relative_to(out):
        raise ValueError(f"Output/input conflict: {label} at {path} within {out}")


def _file_id(path):
    info = path.stat()
    return (info.st_dev, info.st_ino) if info.st_ino else path


def _media_paths(rows, root, out):
    """Reserve all originals and crops before reading PNGs or writing the overlay."""
    paths = {}
    for row in rows:
        frame = row["frame_id"]
        for role in ("rgb", "mask"):
            path = safe_path(root, _text(row, role))
            _check_input(path, out, f"{frame} {role}")
            paths[frame, role] = path

    # Resolve output conflicts even for paths that do not yet exist. Only then
    # compare file identities, including hard links, without comparing mask pixels.
    owners = {}
    for (frame, role), path in paths.items():
        other, previous, alias = owners.setdefault(_file_id(path), (frame, role, path))
        if previous != role:
            raise ValueError(f"RGB/mask role conflict: {other} {previous} at {alias} "
                             f"and {frame} {role} at {path}")
    return paths


def _inventory(groups, media, inputs, out):
    seen, masks, inventory = {}, {}, []

    def read(row):
        paths = [media[row["frame_id"], role] for role in ("rgb", "mask")]
        hashes = [inputs.add(p, row.get(key)) for p, key in zip(paths, ("rgb_sha256", "mask_sha256"))]
        rgb, mask = map(_image, paths)
        if rgb.shape != mask.shape:
            raise ValueError(f"RGB/mask dimensions differ for {row['frame_id']}")
        # PNG metadata or recompression must not hide a copied frame or crop.
        pixels = hashlib.sha256(rgb).hexdigest()
        key = (rgb.shape, pixels)
        if key in seen:
            raise ValueError(f"Duplicate RGB pixels: {seen[key]} and {row['frame_id']}")
        seen[key] = row["frame_id"]
        if masks.setdefault(_file_id(paths[1]), row["split"]) != row["split"]:
            raise ValueError(f"Mask path reused across splits: {paths[1]}")
        inventory.append(dict(row, rgb_sha256=hashes[0], mask_sha256=hashes[1],
                              rgb_pixels_sha256=pixels, shape_hw=list(rgb.shape[:2]),
                              colors=_histogram(mask)))
        return rgb, mask

    for original, children in groups:
        rgb, mask = read(original)
        if len(inventory) == 1:
            Image.blend(Image.fromarray(rgb), Image.fromarray(mask), .5).save(out / "overlay.png")
        for child in children:
            box = child.get("crop_xywh")
            if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
                raise ValueError("Expected integer crop_xywh")
            x, y, w, h = box
            if min(x, y) < 0 or min(w, h) <= 0 or x + w > rgb.shape[1] or y + h > rgb.shape[0]:
                raise ValueError(f"Crop outside original: {child['frame_id']}")
            crop, labels = read(child)
            if (not np.array_equal(crop, rgb[y:y+h, x:x+w])
                    or not np.array_equal(labels, mask[y:y+h, x:x+w])):
                raise ValueError(f"Crop differs from parent: {child['frame_id']}")
    return inventory


def _counts(rows, mapping):
    """Count a frame/trip once per class, including when several raw codes merge."""
    def totals(colors):
        hits = [(row["trip_id"], sum(row["colors"].get(c, 0) for c in colors)) for row in rows]
        return dict(trips=len({trip for trip, n in hits if n}), frames=sum(n > 0 for _, n in hits),
                    pixels=sum(n for _, n in hits))

    groups = defaultdict(list)
    for color, label in mapping.items():
        groups[label["kind"], label["transformed_id"], label["target"], label["channel"]].append(color)
    unknown = sorted({c for row in rows for c in row["colors"] if c not in mapping})
    by_color = {c: dict(mapping.get(c, {"kind": "unmapped"}), **totals([c]))
                for c in [*mapping, *unknown]}
    classes = [dict(kind=kind, transformed_id=tid, target=name, channel=channel, colors=colors,
                    **totals(colors)) for (kind, tid, name, channel), colors in groups.items()]
    return dict(trips=len({row["trip_id"] for row in rows}), frames=len(rows),
                pixels=sum(sum(row["colors"].values()) for row in rows), by_color=by_color,
                classes=classes, unmapped=dict(colors=unknown, **totals(unknown)))


def audit(mapping, trips, out, pair=None):
    """Audit the listed originals and crops only. Never assign a split from filenames."""
    mapping, trips, out = (Path(p).expanduser().resolve() for p in (mapping, trips, out))
    if out == ROOT or ROOT in out.parents:
        raise ValueError("Choose a fresh output directory outside the repository")
    new_directory(out)
    config = dict(mapping=str(mapping), trips=str(trips), camera=CAMERA, color_order="RGB",
                  tool_sha256=sha256(__file__), single_pair=pair is not None)
    record = run_record("a2d2_subset_audit", config)
    inputs = Fingerprints()
    record["input_sha256"] = inputs.files
    write_json(out / "run.json", record)
    try:
        _check_input(mapping, out, "mapping")
        _check_input(trips, out, "trips")
        table, manifest = _read(mapping, inputs), _read(trips, inputs)
        labels, groups = _mapping(table), _frames(manifest)
        if pair is not None:
            if len(manifest["frames"]) != 1 or [Path(p).expanduser().resolve() for p in pair] != [
                    safe_path(trips.parent, _text(groups[0][0], key)) for key in ("rgb", "mask")]:
                raise ValueError("Single pair must match exactly one original in the trip list")
        media = _media_paths(manifest["frames"], trips.parent, out)
        rows = _inventory(groups, media, inputs, out)
        splits = {}
        for split in sorted({row["split"] for row in rows}):
            selected = [row for row in rows if row["split"] == split]
            splits[split] = _counts([r for r in selected if r["parent_id"] is None], labels)
            splits[split]["crops"] = sum(r["parent_id"] is not None for r in selected)
        unresolved = [dict(frame_id=row["frame_id"], trip_id=row["trip_id"],
                           split=row["split"], color=c, pixels=n)
                      for row in rows for c, n in row["colors"].items()
                      if c not in labels and row["parent_id"] is None]
        status = "unresolved" if unresolved else "completed"
        summary = dict(status=status, camera=CAMERA, overlay_frame_id=rows[0]["frame_id"],
                       split_source=manifest["split_source"], splits=splits,
                       declared=_cardinality(table["labels"]),
                       unmapped_pixels=sum(issue["pixels"] for issue in unresolved),
                       mapping_source=table["source"], mapping_sha256=inputs.files[str(mapping)],
                       trips_sha256=inputs.files[str(trips)], test_scored=False,
                       historical_reference=dict(reported_pairs=972, overlap="unverified",
                                                 membership="not provided"))
        shutil.copyfile(mapping, out / "mapping.json")
        if sha256(out / "mapping.json") != summary["mapping_sha256"]:
            raise ValueError("Mapping changed during audit")
        inputs.verify()
        write_json(out / "inventory.json", rows)
        write_json(out / "unresolved.json", unresolved)
        write_json(out / "summary.json", summary)
        finish_record(out, record, status)
        return summary
    except BaseException as error:
        finish_record(out, record, "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      str(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mapping", required=True, type=Path, help="Reviewed RGB #RRGGBB table (JSON)")
    parser.add_argument("--trips", required=True, type=Path, help="Trip assignments and pairs (JSON)")
    parser.add_argument("--pair", nargs=2, metavar=("RGB", "MASK"), type=Path,
                        help="Require exactly this single pair in the trip list")
    parser.add_argument("--out", required=True, type=Path, help="New folder outside the repository")
    args = parser.parse_args()
    try:
        summary = audit(**vars(args))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"A2D2 audit failed: {exc}\n")
    print(f"{summary['status']} unmapped_pixels={summary['unmapped_pixels']} {args.out}")
    return 0 if summary["status"] == "completed" else 2


if __name__ == "__main__":
    sys.exit(main())
