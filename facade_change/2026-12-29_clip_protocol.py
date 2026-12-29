"""Matched MaskCLIP/LPOSS comparison on S1 native raw scores, separate from native decisions."""
from __future__ import annotations

import csv
from collections import defaultdict
from contextlib import nullcontext
import importlib
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .io import read_json, sha256, write_json

s1 = importlib.import_module("scripts.real_eval.2026-12-16_s1_check")
METHODS = ("maskclip_stock", "lposs_stock", "maskclip_ft", "lposs_ft",
           "maskclip_ft_depth1", "lposs_ft_depth1")
PREFIX = "2026-12-29-clip"
LOCK = PREFIX + "-thresholds.json"
PROTOCOL = "raw-score-ge-signed-log-v1"
RAW = "extra__raw_scores"


def grid():
    # Raw LP scores need not be bounded cosines. The same signed grid is used for all methods.
    side = np.geomspace(1e-6, 1e4, 2001, dtype=np.float32)
    return np.concatenate((-side[::-1], np.zeros(1, np.float32), side))


def curve(values, positives, thresholds):
    """Exact pixel AP with tied scores grouped, and confusion counts on a common grid."""
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Empty or non-finite CLIP raw scores")
    actual = np.sort(values[positives])
    scores = np.sort(values)
    size, count = scores.size, actual.size
    tp = count - np.searchsorted(actual, thresholds)
    fp = size - np.searchsorted(scores, thresholds) - tp
    ap = None
    if count:
        distinct, mass = np.unique(actual, return_counts=True)
        precision = np.cumsum(mass[::-1])[::-1] / (size - np.searchsorted(scores, distinct))
        ap = float(np.sum(precision * mass) / count)
    return dict(ap=ap, tp=tp, fp=fp, pixels=size, positives=count)


def mean(values):
    defined = [x for x in values if x is not None]
    return float(np.mean(defined)) if defined else None


def reduce_class(rows, thresholds, *, select):
    """Pool photographs inside buildings. Never pick an operating point on TEST."""
    positive = [r for r in rows.values() if r["positives"]]
    empty = [r for r in rows.values() if not r["positives"]]
    fpr = np.mean([r["fp"] / r["pixels"] for r in empty], axis=0) if empty else None
    index = None
    if select and positive:
        f1 = np.mean([2 * r["tp"] / (r["positives"] + r["tp"] + r["fp"]) for r in positive], axis=0)
        tied = np.flatnonzero(f1 == f1.max())
        if fpr is not None:
            tied = tied[fpr[tied] == fpr[tied].min()]
        index = int(tied[-1])
    elif not select and thresholds.size:
        if thresholds.size != 1:
            raise ValueError("TEST requires one frozen threshold per calibrated class")
        index = 0

    detail = []
    for building, row in rows.items():
        n = row["positives"]
        item = dict(building=building, pixels=row["pixels"], positives=n, ap=row["ap"],
                    tp=None, fp=None, fn=None, f1=None, iou=None, fpr_empty=None)
        if index is not None:
            tp, fp = int(row["tp"][index]), int(row["fp"][index])
            item.update(tp=tp, fp=fp, fn=n - tp)
            if n:
                item.update(f1=2 * tp / (n + tp + fp), iou=tp / (n + fp))
            else:
                item["fpr_empty"] = fp / row["pixels"]
        detail.append(item)
    metrics = {m: mean(r[m] for r in detail) for m in ("ap", "iou", "f1", "fpr_empty")}
    return dict(threshold=float(thresholds[index]) if index is not None else None,
                positive_buildings=len(positive), empty_buildings=len(empty), **metrics), detail


def contract(checks, data, fits, *, smoke):
    """Bind the same backbone, prompts, graph recipe, mask support and fitted pair per depth."""
    if not data.coco_background:
        raise ValueError("The matched comparison requires valid COCO background")
    if len({fits[name].get("train_samples") for name in ("maskclip_ft", "maskclip_ft_depth1")}) != 1:
        raise ValueError("MaskCLIP depths saw different numbers of training samples")
    common, graph, weights = set(), set(), {}
    for method in METHODS:
        check = checks[method]
        if check["status"] != "resources_checked":
            raise ValueError(f"{method} · {check.get('reason')}")
        assets = check["preflight"]
        cfg, files = assets["config"], assets["files"]
        kind = {"maskclip_stock": "stock_maskclip", "lposs_stock": "stock_lposs"}.get(method, method)
        if (cfg["kind"] != kind or cfg.get("tiling") != {"size": 512, "stride": 384}
                or [x["name"] for x in check["vocabulary"]] != [x["name"] for x in data.categories]):
            raise ValueError(f"Different method, grid or vocabulary · {method}")
        common.add(s1.digest([check["vocabulary"], check["head"], check["spatial_protocol"],
                              cfg["source_root"], files["clip_checkpoint"], files["model_config"]]))
        if method.startswith("lposs"):
            graph.add(s1.digest([files["dino_checkpoint"], assets["sources"]["dino"], cfg.get("graph", {})]))
        if method in s1.adapters.FITTED_CLIP:
            fit = fits[s1.adapters.clip_head(method)]
            if (Path(cfg["training_run"]).resolve() != Path(fit["training_run"]).resolve()
                    or files["best.pth"]["sha256"] != fit["checkpoint_sha256"]
                    or check["training_smoke"] != smoke):
                raise ValueError(f"Unexpected CLIP checkpoint or training mode · {method}")
            weights[method] = files["best.pth"]["sha256"]
    if len(common) != 1 or len(graph) != 1:
        raise ValueError("Incompatible CLIP, prompts, graph or tile settings")
    for left, right in zip(METHODS[2::2], METHODS[3::2]):
        if weights[left] != weights[right]:
            raise ValueError(f"Expected one checkpoint for {left} and {right}")
    return dict(protocol=PROTOCOL, diagnostic_only=smoke, dataset=data.metadata["sha256"],
                vocabulary=checks[METHODS[0]]["vocabulary"], grid=dict(size=512, stride=384, overlap="mean raw"),
                support="valid COCO pixels including background", weights=weights,
                models={m: s1.digest(checks[m]["preflight"]) for m in METHODS},
                training_identity_verified=all(
                    checks[m].get("training_origin", {}).get("checkpoint_train_holdout_identity_disjointness_verified",
                                                            False) for m in METHODS[2:]),
                grid_sha256=s1.hash_array(grid()), decision="independent raw >= threshold",
                objective="VAL mean F1 on positive buildings, then min FPR on empty buildings, then highest threshold")


def read_lock(folder):
    run = read_json(folder / "run.json")
    path = folder / LOCK
    if (run.get("status") != "completed" or run.get("clip_split") != "val" or run.get("diagnostic_only", True)
            or run.get("clip_thresholds_sha256") != sha256(path)):
        raise ValueError("TEST requires an intact threshold file from a completed full VAL run")
    return read_json(path)


def _csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _map(cache, pool, run, check, frame, *, smoke, replay):
    rgb = frame["rgb"]
    spec = s1._native_spec(check, dict(run, rgb_sha256=s1.hash_array(rgb)))
    if not smoke:
        # Keep raw scores only on the full split. Native masks/scores are scored once.
        spec.update(stage="clip_raw", schema="clip-raw-v1",
                    valid=s1.hash_array(frame["valid"]), packed=s1.hash_array(frame["packed"]))
    hit = cache.get(spec, names=[RAW, "covered"])
    if hit is None:
        if replay or smoke:
            raise ValueError(f"Missing or incompatible saved raw scores · {cache.key(spec)}")
        arrays, meta = s1._native_prediction(pool, check, rgb, run, keep_worker=True)
        meta["native"] = s1.report.segmentation_metrics(
            arrays["scores"], arrays["predictions"], meta["class_names"], frame["packed"], frame["valid"],
            run["categories"], run["category_to_channel"], coco_background=True)
        record = cache.put(spec, {k: arrays[k] for k in (RAW, "covered")}, meta)
    else:
        arrays, record = hit
        meta = record["metadata"]
    raw = arrays[RAW]
    classes = [item["name"] for item in check["vocabulary"]]
    if (meta["class_names"] != classes or raw.shape != (len(classes), *rgb.shape[:2])
            or raw.dtype != np.float32 or arrays["covered"].shape != rgb.shape[:2] or not arrays["covered"].all()):
        raise ValueError("CLIP channel order, score type or native coverage mismatch")
    details = meta["method_metadata"]
    kind = check["kind"]
    if (details["mode"] != s1.adapters.CLIP_MODES[kind]
            or details["tiling"] != {"size": 512, "stride": 384}
            or (kind in s1.adapters.FITTED_CLIP
                and details["checkpoint_sha256"] != check["preflight"]["files"]["best.pth"]["sha256"])):
        raise ValueError("Wrong CLIP inference mode, grid or selected checkpoint")
    return raw, record


def compare(out, run, data, checks, *, cache, smoke, locked=None, previous=None):
    """Use the exact S1 masks and raw outputs. A replay has no inference fallback."""
    split = run["clip_split"]
    if (split == "test") != (locked is not None) or split not in ("val", "test"):
        raise ValueError("Thresholds must come from VAL before reading TEST images")
    protocol = contract(checks, data, run["training"], smoke=smoke)
    if locked is not None and locked["contract"] != protocol:
        raise ValueError("Different dataset, weights or inference settings since VAL")
    if previous is not None and previous["contract"] != protocol:
        raise ValueError("Saved scores are incompatible with this configuration")
    groups = defaultdict(list)
    for key in data.image_ids(split):
        if smoke and (key not in run["timing_image_ids"] if "timing_image_ids" in run
                      else str(key) != run["config"]["selection"]["image_id"]):
            continue
        building = s1._building(data.images[key])
        if not building:
            raise ValueError(f"Missing reviewed building ID · {key}")
        groups[building].append(key)
    if not groups:
        raise ValueError("No matching images for CLIP evaluation")
    if locked is not None and set(groups).intersection(locked["buildings"]):
        raise ValueError("VAL and TEST buildings overlap")
    evidence, thresholds, native, per_class, per_building, summary = {}, {}, [], [], [], []
    channels = [item["name"] for item in protocol["vocabulary"]]
    candidates = grid()
    total = sum(map(len, groups.values())) * len(METHODS)
    replay = previous is not None
    # The full queue already published the native S1 archives, including pre-activation scores.
    frames = run.get("native_clip_frames")
    workers = nullcontext() if replay or smoke or frames else s1.remote.SemanticPool(log_dir=out / "logs")
    with workers as pool, tqdm(total=total, desc=f"CLIP · {split.upper()}", unit="фото") as progress:
        for method in METHODS:
            progress.set_postfix_str(method)
            method_rows = []
            thresholds[method] = {}
            evidence[method] = {}
            cuts, rows = {}, {}
            for name in channels:
                rows[name] = {}
                if locked is None:
                    cuts[name] = candidates
                else:
                    threshold = locked["thresholds"][method][name]
                    cuts[name] = np.asarray([] if threshold is None else [threshold], np.float32)
            for building, ids in sorted(groups.items()):
                maps, packed = [], []
                for key in ids:
                    frame = s1._frame_arrays(data, key, None, run)
                    if frames:
                        saved = frames[method][str(key)]
                        folder = Path(saved["path"])
                        if sha256(folder / "run.json") != saved["sha256"]:
                            raise ValueError(f"Изменилась запись кадра · {folder}")
                        cache = s1.Cache(folder / "cache")
                    raw, record = _map(cache, pool, run, checks[method], frame,
                                       smoke=smoke or bool(frames), replay=replay)
                    if frames and record["artifact_sha256"] != saved["archive_sha256"]:
                        raise ValueError(f"Изменились оценки CLIP · {folder}")
                    mask = frame["valid"]
                    binding = dict(key=record["cache_key"], sha256=record["artifact_sha256"],
                                   valid=s1.hash_array(mask), labels=s1.hash_array(frame["packed"]), building=building)
                    reference = evidence[METHODS[0]].get(str(key))
                    if reference and any(binding[k] != reference[k] for k in ("valid", "labels", "building")):
                        raise ValueError(f"Different evaluation support across methods · {key}")
                    if replay and previous["images"][method][str(key)] != binding:
                        raise ValueError(f"Saved image, labels or scores changed · {method} · {key}")
                    evidence[method][str(key)] = binding
                    if not smoke and not frames:
                        for item in record["metadata"]["native"]:
                            native.append(dict(method=method, building=building, image_id=key, **item))
                    maps.append(raw[:, mask])
                    packed.append(frame["packed"][mask])
                    del frame, raw
                    progress.update()
                truth = np.concatenate(packed)
                for channel, name in enumerate(channels):
                    values = np.concatenate([m[channel] for m in maps])
                    rows[name][building] = curve(values, (truth & (1 << channel)) != 0, cuts[name])
                del maps, packed, truth
            if pool:
                pool.release()
            for name in channels:
                metrics, detail = reduce_class(rows[name], cuts[name], select=locked is None)
                thresholds[method][name] = metrics["threshold"]
                method_rows.append(dict(method=method, class_name=name, **metrics))
                per_building.extend(dict(method=method, class_name=name, **r) for r in detail)
            per_class.extend(method_rows)
            summary.append(dict(method=method, buildings=len(groups), images=total // len(METHODS),
                                classes=sum(r["ap"] is not None for r in method_rows),
                                calibrated=sum(r["threshold"] is not None for r in method_rows),
                                **{k: mean(r[k] for r in method_rows) for k in ("ap", "iou", "f1", "fpr_empty")}))
    if replay and evidence != previous["images"]:
        raise ValueError("Replayed image set differs from saved comparison")
    if native:
        _csv(out / f"{PREFIX}-native.csv", native)
    _csv(out / f"{PREFIX}-classes.csv", per_class)
    _csv(out / f"{PREFIX}-buildings.csv", per_building)
    _csv(out / f"{PREFIX}-summary.csv", summary)
    payload = dict(contract=protocol, images=evidence, buildings=sorted(groups), thresholds=thresholds,
                   split=split, summary=summary, smoke=smoke)
    write_json(out / f"{PREFIX}-comparison.json", payload)
    if not smoke and split == "val" and not replay:
        write_json(out / LOCK, dict(contract=protocol, thresholds=thresholds, buildings=sorted(groups)))
        run["clip_thresholds_sha256"] = sha256(out / LOCK)
    if not protocol["training_identity_verified"]:
        print("Диагностика · независимость всех зданий TRAIN от VAL/TEST не подтверждена.")
    print("Сравнение CLIP ·", "диагностика, пороги не фиксируются" if smoke else split.upper())
    print(f"{'Метод':24} {'mAP':>8} {'mIoU':>8} {'F1':>8} {'FPR без класса':>16}")
    for row in summary:
        scores = ["—" if row[k] is None else f"{row[k]:.5f}" for k in ("ap", "iou", "f1", "fpr_empty")]
        print(f"{row['method']:24} {scores[0]:>8} {scores[1]:>8} {scores[2]:>8} {scores[3]:>16}")
    print("Таблицы", out)
    return payload
