"""One local, already registered X1 pair. No inference or protocol discovery."""
from __future__ import annotations

from datetime import date
from pathlib import Path
import re

import numpy as np
from PIL import Image

from facade_change.io import load_rgb, strict_json_decoder
from .robustness_common import atomic_json, safe_path, sha256


EXPOSURE = ("no_target_exposure", "target_exposed_or_adapted", "unknown")
PROTOCOL_FIELDS = ("protocol_version", "primary_source", "access_terms", "license_confirmed",
                   "official_split", "change_definition", "official_metric", "weight_exposure")
FIXTURE_ID = dict(dataset="synthetic-x1", version="1", split_version="fixture-v1",
                  split="train", group_unit="scene", group_id="scene-A", pair_id="pair-A")
FIXTURE_CODES = dict(stable=[0], change=[255], ignore=[7])


def _text(record, field):
    value = record.get(field)
    if not isinstance(value, str) or not value.strip() or value.lower().strip() == "unknown":
        raise ValueError(f"Missing X1 {field}")
    return value


def _codes(codes):
    if not isinstance(codes, dict) or set(codes) != {"stable", "change", "ignore"}:
        raise ValueError("Explicit X1 stable/change/ignore code lists required")
    lookup = np.full(256, -1, np.int16)
    for name, label in (("stable", 0), ("change", 1), ("ignore", 255)):
        values = codes[name]
        if not isinstance(values, list) or (not values and name != "ignore"):
            raise ValueError(f"Invalid X1 {name} codes")
        for code in values:
            if type(code) is not int or not 0 <= code <= 255 or lookup[code] != -1:
                raise ValueError("Ambiguous or invalid X1 mask code")
            lookup[code] = label
    return lookup


def _png(path, shape, modes):
    if "L" in modes:
        # Pillow exposes packed grayscale samples as L and expands their codes.
        with Path(path).open("rb") as stream:
            header = stream.read(25)
        if len(header) != 25 or header[12:16] != b"IHDR" or header[24] != 8:
            raise ValueError(f"Expected 8-bit grayscale X1 label PNG: {path}")
    with Image.open(path) as image:
        if (image.format != "PNG" or image.mode not in modes or image.n_frames != 1
                or "transparency" in image.info or image.size != tuple(reversed(shape))):
            raise ValueError(f"Expected single native X1 PNG {modes} on grid {shape}: {path}")
        if image.mode == "L":
            return np.array(image)
    return load_rgb(path)


def read_pair(passport, fingerprints):
    """Authenticate all three inputs, keeping the declared scene and split intact."""
    path = Path(passport).expanduser().resolve()
    fingerprints.add(path)
    doc = strict_json_decoder().decode(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("Expected one X1 passport object")
    if doc.get("split") not in ("train", "val"):
        raise ValueError("X1 needs an explicit train/val assignment. TEST is closed")
    for field in ("dataset", "version", "split_version", "group_id", "pair_id"):
        _text(doc, field)
    if doc.get("group_unit") not in ("scene", "place", "route"):
        raise ValueError("Unknown X1 grouping unit")
    if (doc.get("orientation") != "earlier_to_later" or doc.get("axes") != "yx"
            or doc.get("geometry") != "aligned_identity" or doc.get("valid_area") != "full_grid"):
        raise ValueError("Only earlier-to-later aligned X1 pairs on the full reference [y,x] grid")
    shape = doc.get("shape_hw")
    if (not isinstance(shape, list) or len(shape) != 2
            or any(type(n) is not int or n <= 0 for n in shape)):
        raise ValueError("Invalid X1 shape_hw")
    frames, mask = doc.get("observations"), doc.get("labels")
    if (not isinstance(frames, list) or len(frames) != 2 or not isinstance(mask, dict)
            or not all(isinstance(row, dict) for row in frames)):
        raise ValueError("X1 requires exactly two observations and one change mask")
    ids = [_text(frame, "observation_id") for frame in frames]
    if (ids[0] == ids[1] or mask.get("observation_ids") != ids
            or mask.get("grid") != "reference" or mask.get("pair_id") != doc["pair_id"]):
        raise ValueError("X1 label grid, pair or observation order differs")
    for row in [*frames, mask]:
        for key in ("split", "group_unit", "group_id", "pair_id", "shape_hw"):
            if row.get(key, doc[key]) != doc[key]:
                raise ValueError(f"X1 asset disagrees with pair {key}")
    dates = []
    unknown = []
    for frame in frames:
        for key in ("view_id", "observed_at", "available_at", "date_source"):
            if frame.get(key) is None:
                unknown.append(f"{frame['observation_id']}.{key}")
            else:
                value = _text(frame, key)
                if key in ("observed_at", "available_at"):
                    date.fromisoformat(value)
        dates.append(frame.get("observed_at"))
    if all(dates) and date.fromisoformat(dates[0]) >= date.fromisoformat(dates[1]):
        raise ValueError("X1 dates contradict earlier-to-later order")
    lookup = _codes(doc.get("mask_codes"))
    protocol = doc.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError("Missing X1 protocol")
    if protocol.get("license_confirmed") is not None and type(protocol["license_confirmed"]) is not bool:
        raise ValueError("license_confirmed must be boolean or null")
    exposure = protocol.get("weight_exposure")
    if exposure is None:
        exposure = "unknown"
    if exposure not in EXPOSURE:
        raise ValueError("Unknown X1 target-exposure category")
    for key in PROTOCOL_FIELDS:
        if protocol.get(key) in (None, "", "unknown"):
            unknown.append("protocol." + key)
        elif key not in ("license_confirmed", "official_split"):
            _text(protocol, key)

    def checked(item):
        if not isinstance(item, dict) or not re.fullmatch("[0-9a-f]{64}", _text(item, "sha256")):
            raise ValueError("Expected X1 SHA-256")
        local = safe_path(path.parent, _text(item, "path"))
        fingerprints.add(local, item["sha256"])
        return local

    split = protocol.get("official_split")
    if split is not None:
        if not isinstance(split, dict) or split.get("split") != doc["split"]:
            raise ValueError("Official split disagrees with X1 pair")
        checked(split)
    paths = [checked(row) for row in [*frames, mask]]
    if len(set(paths)) != 3:
        raise ValueError("X1 requires separate assets")
    (reference, a), (source, b) = [_png(p, shape, ("RGB", "RGBA")) for p in paths[:2]]
    raw = _png(paths[2], shape, ("L",))
    translated = lookup[raw]
    if np.any(translated < 0):
        raise ValueError(f"Unmapped X1 mask codes: {np.unique(raw[translated < 0]).tolist()}")
    support = a & b
    target = translated.astype(np.uint8)
    labels = np.where(support, target, 255).astype(np.uint8)
    blockers = ["official_protocol_unverified", "preflight_only"]
    if protocol.get("license_confirmed") is not True:
        blockers.append("license_unconfirmed")
    blockers.extend(field for field in unknown if field.startswith("protocol."))
    if not np.any(labels != 255):
        blockers.append("no_evaluable_pixels")
    report = dict(passport=doc, input_status="verified", unknown_fields=unknown,
                  real_run_ready=False, blockers=blockers, official_score=None,
                  first_candidate="VL-CMU-CD", reserve="PSCD",
                  scope="pair change localization only", history="not_applicable",
                  weight_exposure=exposure, exposure_categories=list(EXPOSURE),
                  geometric_pixels=int(support.sum()), known_on_grid=int((labels != 255).sum()),
                  positive_pixels=int((labels == 1).sum()), signal="native uint8 RGB")
    return report, dict(reference=reference, source=source, reference_opaque=a,
                        source_opaque=b, support=support, labels=labels, target=target,
                        raw_labels=raw, known=target != 255)


def fixture_arrays():
    """Canonical pixels, independent of any user-provided passport or run."""
    y, x = np.indices((16, 24))
    a = np.stack((x * 9, y * 12, x + y), axis=-1).astype(np.uint8)
    b = a.copy()
    b[3:5, 14:16] = 255
    raw = np.zeros(a.shape[:2], np.uint8)
    raw[3:5, 14:16] = 255
    raw[1, 2] = 7
    return a, b, raw


def require_fixture(inputs, passport=None):
    """Synthetic cutoffs are restricted to the generated pair, even after rehashing."""
    a, b, raw = fixture_arrays()
    labels = _codes(FIXTURE_CODES)[raw]
    if (not np.array_equal(inputs["reference"], a)
            or not np.array_equal(inputs["source"], b)
            or not inputs["support"].all()
            or not np.array_equal(inputs["labels"], labels)):
        raise ValueError("Expected the original synthetic fixture RGB, support and labels")
    if passport is not None:
        if (any(passport[key] != value for key, value in FIXTURE_ID.items())
                or [row["observation_id"] for row in passport["observations"]] != ["a", "b"]
                or passport["mask_codes"] != FIXTURE_CODES
                or not np.array_equal(inputs["raw_labels"], raw)):
            raise ValueError("Unrecognised X1 fixture. Real X1 protocol and membership unverified")


def write_fixture(root):
    """Artificial non-square PNG example, deliberately using 255 for change."""
    root.mkdir()
    a, b, raw = fixture_arrays()

    def save(name, array):
        path = root / (name + ".png")
        Image.fromarray(array).save(path)
        return dict(path=path.name, sha256=sha256(path))

    doc = dict(FIXTURE_ID,
               orientation="earlier_to_later", axes="yx", geometry="aligned_identity",
               valid_area="full_grid", shape_hw=list(raw.shape),
               observations=[dict(observation_id=name, **save(name, rgb))
                             for name, rgb in (("a", a), ("b", b))],
               labels=dict(grid="reference", observation_ids=["a", "b"], pair_id="pair-A",
                           **save("labels", raw)),
               mask_codes=FIXTURE_CODES,
               protocol=dict.fromkeys(PROTOCOL_FIELDS))
    path = root / "x1-passport.json"
    atomic_json(path, doc)
    return path
