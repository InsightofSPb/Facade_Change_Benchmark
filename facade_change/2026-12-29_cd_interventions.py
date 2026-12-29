"""One real transition per track, in the coordinates of the original reference view."""
from __future__ import annotations

from collections import Counter, defaultdict
import importlib

import numpy as np
from tqdm import tqdm

from scripts.real_eval.robustness_prepare import control_arrays
from .history_features import digest
from .io import load_rgb

spatial = importlib.import_module(".research.2026-10-25_spatial_change", __package__)
SHIFT = (1, 2, 4, 8)
LEVELS = {"shift": SHIFT, "exposure": (.75, 1.25), "shadow": (.35, .60),
          "occlusion": (.10, .25), "blur": (.8, 1.6), "jpeg": (70, 40)}
CONDITIONS = ["clean", *(f"{name}_{level}" for name, levels in LEVELS.items() for level in levels)]
KEYS = ("building_id", "view_id", "previous_year", "current_year")


def transition(row):
    return tuple(row[k] for k in KEYS)


def transform(rgb, valid, condition):
    if condition == "clean":
        return rgb, valid, valid
    name, level = condition.split("_")
    spec = dict(id=condition.replace(".", "-"), kind=name)
    if name == "shift":
        spec.update(kind="shift_x", dx=int(level))
    elif name == "shadow":
        spec.update(template="diagonal", strength=float(level), edge_width=.035)
    elif name == "occlusion":
        # A compact central rectangle on the visible pixels, shared by every overlapping tile.
        h, w = valid.shape
        ys, xs = np.nonzero(valid)
        cx, cy = np.median(xs), np.median(ys)
        radius = np.maximum(abs(xs - cx), abs(ys - cy))
        r = float(np.quantile(radius, float(level))) + .5
        spec.update(color=[62, 68, 58], rectangle=[max(0., (cx-r)/w), max(0., (cy-r)/h),
                               min(1., (cx+r+1)/w), min(1., (cy+r+1)/h)])
    else:
        key = {"exposure": "gain", "jpeg": "quality", "blur": "sigma"}[name]
        spec[key] = int(level) if name == "jpeg" else float(level)
    zeros = np.zeros_like(valid, dtype=np.uint8)
    arrays, _ = control_arrays(dict(reference=rgb, source=rgb, support=valid, labels=zeros,
                                    reference_bits=zeros, source_bits=zeros), spec)
    return arrays["source"], arrays["support"], arrays["support"] & ~arrays["synthetic_occlusion"]


def select(data, limit):
    report = Counter(data.coverage)
    groups = defaultdict(list)
    for row in data.samples:
        track = data.history.tracks[row["track_id"]]
        if len(row["observations"]) < 3 or row["current_year"] != max(o["year"] for o in track["observations"]):
            report["not_final_or_short"] += 1
            continue
        groups[transition(row)].append(row)
    report["last_transitions"] = len(groups)
    selected, counts = [], Counter()
    for key in sorted(groups, key=lambda k: digest(list(k))):
        rows = groups[key]
        if len({tuple(o["image_sha256"] for o in row["observations"][-2:]) for row in rows}) != 1:
            report["conflicting_endpoints"] += len(rows)
            continue
        if limit and counts[key[0]] >= limit:
            report["over_limit"] += len(rows)
            continue
        counts[key[0]] += 1
        selected.extend(sorted(rows, key=lambda r: r["event_id"]))
    report.update(selected_crops=len(selected), transitions=sum(counts.values()), buildings=len(counts))
    return selected, report


def canvas(data, rows, position):
    """Paste only observed pixels. No model or target determines where a nuisance is applied."""
    boxes = [row["bbox_xywh"] for row in rows]
    x0, y0 = (min(b[i] for b in boxes) for i in (0, 1))
    w, h = (max(b[i] + b[i + 2] for b in boxes) - v for i, v in enumerate((x0, y0)))
    rgb = np.zeros((h, w, 3), np.uint8)
    valid = np.zeros((h, w), bool)
    windows = {}
    root = data.history.history_root
    for row in rows:
        obs = row["observations"][position]
        color = load_rgb(root / obs["rgb"])[0]
        mask = data.support(str(root / obs["support"]))
        x, y, width, height = row["bbox_xywh"]
        win = np.s_[y-y0:y-y0+height, x-x0:x-x0+width]
        windows[row["event_id"]] = (win, mask)
        # Keep a single deterministic observation at a shared pixel, including interpolation seams.
        use = mask & ~valid[win]
        rgb[win][use] = color[use]
        valid[win] |= mask
    return rgb, valid, windows


def histories(rows):
    for row in rows:
        n = len(row["observations"])
        yield row, "last_two"
        for i in range(n - 2):
            yield row, "drop_" + str(i + 1)
        if n >= 4:
            yield row, "reverse"
        for name in ("past_shift_4", "past_shadow_0.35"):
            yield row, name


def unit_key(row, trial, condition):
    return digest([row["event_id"], trial, condition])


def prepare(data, rows, mode, store):
    groups = defaultdict(list)
    for row in rows:
        groups[transition(row)].append(row)
    jobs = []
    if mode == "history":
        tasks = defaultdict(list)
        for row, name in histories(rows):
            old = row["observations"][-3]
            tasks[(name, row["view_id"], old["image_sha256"])].append(row)
        for (name, _, _), chosen in tasks.items():
            changed = name.startswith("past_")
            if changed:
                rgb, valid, windows = canvas(data, chosen, -3)
                warped, support, _ = transform(rgb, valid, name[5:])
            for row in chosen:
                uid = unit_key(row, "past", name)
                event = dict(unit_id=uid, event_id=row["event_id"], condition=name, trial="past")
                if not store.read_unit(uid):
                    arrays = dict(geometry=data.load(row)["geometry"])
                    if changed:
                        win, mask = windows[row["event_id"]]
                        arrays.update(rgb=warped[win], mask=support[win] & mask)
                    store.save_unit(event, arrays)
                jobs.append(event)
        return jobs
    for key, chosen in tqdm(groups.items(), desc="Общая сетка", unit="переход"):
        real = "H1" if any(np.any(spatial.metrics.binary_target(data.load(r)["target"]) == 1) for r in chosen) else "stable"
        before, early, left = canvas(data, chosen, -2)
        after, late, right = canvas(data, chosen, -1)
        overlap = np.zeros_like(early)
        for eid, (window, mask) in left.items():
            overlap[window] |= mask & right[eid][1]
        for trial in ([real, "H0"] if mode == "robust" else [real]):
            image, valid = (before, early) if trial == "H0" else (after, late)
            shift_area = overlap.copy()
            if mode == "robust":
                for dx in SHIFT:
                    shift_area &= transform(image, valid, f"shift_{dx}")[1]
            for condition in (CONDITIONS if mode == "robust" else ["clean"]):
                occlusion = condition.startswith("occlusion_")
                altered, supported, visible = transform(image, overlap if occlusion else valid, condition)
                hidden = None
                if occlusion:
                    hidden = float(np.sum(overlap & ~visible) / max(1, overlap.sum()))
                    supported = valid
                evaluated = shift_area if condition.startswith("shift_") else overlap & visible
                for row in chosen:
                    eid = row["event_id"]
                    win, b = right[eid]
                    a = left[eid][1]
                    geometry = a & b & supported[win]
                    uid = unit_key(row, trial, condition)
                    event = dict(unit_id=uid, event_id=eid, condition=condition, trial=trial,
                                 building=row["building_id"], year=row["current_year"], actual_occlusion=hidden,
                                 images=[o["image_sha256"] for o in row["observations"][-2:]])
                    if not store.read_unit(uid):
                        store.save_unit(event, dict(first=before[win], rgb=altered[win], early=a,
                                                    mask=supported[win] & (a if trial == "H0" else b),
                                                    geometry=geometry, visible=evaluated[win] & a & b))
                    jobs.append(event)
    return jobs


def candidate_size_bins(data):
    # Size = union area of changed pixels in a merged transition, in native pixels.
    values = []
    groups = defaultdict(list)
    for row in data.samples:
        if len(row["observations"]) >= 3 and row["current_year"] == max(
                o["year"] for o in data.history.tracks[row["track_id"]]["observations"]):
            groups[transition(row)].append(row)
    for rows in groups.values():
        def ground_truth(row):
            item = data.load(row)
            return np.zeros((1, *item["geometry"].shape)), item["geometry"], item["target"]
        hist, _ = spatial.metrics.collect_histograms(data, rows, ground_truth, binary_only=True)
        changed = int(next(iter(hist.values()))[-1, 1].sum())
        if changed:
            values.append(changed)
    return dict(unit="changed pixels per merged transition", count=len(values),
                cuts=np.quantile(values, [1/3, 2/3]).tolist() if values else [])
