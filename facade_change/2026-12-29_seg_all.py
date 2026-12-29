"""Segmentation TRAIN/VAL queue, timing, one-frame smoke and matched MaskCLIP/LPOSS."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import importlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
from tqdm import tqdm

from scripts.real_eval import semantic_routes as routes
from . import cd_dino_variants_and_rscd_finetuning as base
from .history_features import cache_lock
from .io import finish_record, new_directory, read_json, run_record, sha256, write_json
from .segmentation import CLIP_HEADS, model_recipe
from .segmentation.data import PreparedData

cd = base.cd
s1 = importlib.import_module("scripts.real_eval.2026-12-16_s1_check")
settings = importlib.import_module(".2026-12-29_seg_config", __package__)
clip_study = importlib.import_module(".2026-12-29_clip_protocol", __package__)
HEADS = {**base.DINO, "dino_linear_last": ("linear_last", 0), "dino_linear_spaced": ("linear_spaced", 0),
         "dino_set": ("set", 0), "dino_spatial": ("spatial", 0),
         "dino_set_m2f": ("set_m2f", 0), "dino_spatial_m2f": ("spatial_m2f", 0),
         **{name: (name, 0) for name in CLIP_HEADS}}
ABLATIONS = {"dino_set_no_ao": "dino_set", "dino_set_m2f_no_ao": "dino_set_m2f"}
RNS = {"rns_patch": "patch", "rns_sam21": "sam21", "rns_sam3": "sam3"}
METHODS = (*HEADS, *ABLATIONS, "maskclip_stock", "lposs_stock", "lposs_plus", "lposs_ft", "lposs_ft_depth1", "gla_clip",
           "sam3", "lposs_sam3", "yoloe_sam3", "yoloe_visual_sam3", *RNS)
DEPENDENCIES = {**{k: (v,) for k, v in ABLATIONS.items()},
                "lposs_ft": ("maskclip_ft",), "lposs_ft_depth1": ("maskclip_ft_depth1",),
                "lposs_sam3": ("lposs_stock", "sam3"),
                "yoloe_sam3": ("sam3",), "yoloe_visual_sam3": ("sam3", "yoloe_sam3")}
REPORT = "2026-12-29-seg-smoke.json"
CONFIG = "2026-12-29-segmentation.local.json"
TRAINING = "2026-12-29-training.json"
YOLOE_SCAN = "2026-12-29-yoloe-val"


def requested(names):
    wanted = set(names or METHODS)
    for name in reversed(METHODS):
        if name in wanted:
            wanted.update(DEPENDENCIES.get(name, ()))
    return [m for m in METHODS if m in wanted]


def image_for(data, image_id):
    val = [r for r in data.images.values() if r["split"] == "val"]
    if image_id is not None:
        matches = [r for r in val if str(r["image_id"]) == image_id]
        if len(matches) != 1:
            raise ValueError(f"--image-id должен однозначно задавать снимок VAL · {image_id}")
        return matches[0]
    # Exercise the largest native grid without selecting by labels or predictions.
    return max(val, key=lambda r: (r.get("metadata_status") == "reviewed",
                                   r["height"] * r["width"], str(r["image_id"])))


def automatic_support(data, head, *, visual):
    """Fixed TRAIN selection. The support resolver checks lineage against every requested VAL image."""
    by_class = defaultdict(lambda: defaultdict(float))
    for key in data.image_ids("train"):
        row = data.images[key]
        if (row.get("metadata_status") != "reviewed" or not row.get("building_id")
                or row.get("training_role") == "auxiliary_semantic_train" or row.get("identity_review_pending")
                or row.get("physical_disjointness_verified") is False):
            continue
        for ann in data.annotations_by_image[key]:
            if not ann.get("iscrowd") and not ann.get("ignore"):
                by_class[ann["category_id"]][key] += float(ann.get("area") or 0) / (row["width"] * row["height"])
    candidates = {}
    method = "YOLOE Visual" if visual else "Retrieve-and-Segment"
    limit = 5 if visual else 1
    classes = tqdm(head, desc=f"{method} · подбор TRAIN", unit="класс", dynamic_ncols=True)
    for channel in classes:
        category = channel["category_id"]
        ids = candidates[category] = []
        bit = 1 << data.category_to_channel[category]
        areas = by_class[category]
        for i, key in enumerate(sorted(areas, key=lambda k: (-areas[k], str(k))), 1):
            classes.set_postfix_str(f"{channel['name']} · фото {i}/{len(areas)} · выбрано {len(ids)}/{limit}")
            rgb, packed, opaque, valid = data.supervised_image(key)
            mask = opaque & valid & ((packed & bit) != 0)
            if not mask.any() or (not visual and not (mask & (packed == bit)).any()):
                continue
            if visual:
                try:
                    s1.visual.yoloe.visual_inputs(rgb, mask)
                except ValueError:
                    continue
            ids.append(key)
            if len(ids) == limit:
                break
        classes.set_postfix_str(f"{channel['name']} · выбрано {len(ids)}/{limit}", refresh=False)
    print(f"{method} · отобрано примеров {sum(map(len, candidates.values()))}", flush=True)
    return s1.visual.freeze(data, head, candidates, visual=visual)


def support_set(data, head, image, out, path, *, visual):
    if path:
        path = path.expanduser().resolve(strict=True)
    else:
        path = out / ("2026-12-29-yoloe-train.json" if visual else "2026-12-29-rns-train.json")
        write_json(path, automatic_support(data, head, visual=visual))
    manifest = dict(path=str(path), sha256=sha256(path))
    loader = s1.visual.SupportBank if visual else s1.rns.Support
    return loader(data, head, image if isinstance(image, list) else [image], manifest)


def resume_support(args, names):
    """Reuse the previous selection only. SupportBank still rechecks the TRAIN data and masks."""
    config = args.resume_from / CONFIG
    if not config.is_file():
        return
    selection = read_json(config).get("selection", {})
    for key, selected in (("yoloe_visual_support", "yoloe_visual_sam3" in names),
                          ("rns_support", bool(set(names).intersection(RNS)))):
        if not selected or getattr(args, key) or not selection.get(key):
            continue
        previous = selection[key]
        path = Path(previous["path"]).resolve(strict=True)
        cd.check(sha256(path) == previous["sha256"], f"Изменились примеры TRAIN · {path}")
        setattr(args, key, path)
        print(f"Примеры TRAIN · повторная проверка · {path}", flush=True)


def verify_fit(folder, name, data, aug_hash, smoke):
    run = read_json(folder / "run.json")
    status = "completed_smoke" if smoke else "completed_exploratory"
    cfg = run["config"]
    cd.check(run.get("status") == status and cfg["smoke"] is smoke and cfg.get("coco_background")
             and cfg["architecture"] == model_recipe(*HEADS[name])
             and cfg["dataset_provenance"]["sha256"] == data.metadata["sha256"]
             and cfg["augmentations"]["run_sha256"] == aug_hash and cfg["categories"] == data.categories,
             f"Несовместимые веса, данные или режим обучения · {folder}")
    for filename in ("config.json", "summary.json", "best.pth"):
        cd.artifact(folder, run, filename, {})
    cd.check(not read_json(folder / "summary.json")["test_evaluated"], f"В обучении использован TEST · {folder}")
    return dict(training_run=str(folder), checkpoint_sha256=run["artifact_sha256"]["best.pth"],
                status=run["status"], train_samples=cfg["training_samples"], epochs=cfg["epochs"])


def setup_mask2former(worker):
    """Keep the decoder packages private to this training worker. Reuse its PyTorch and CUDA."""
    prefix = [worker, "-s", "-B"]
    path = subprocess.check_output([*prefix, "-c", "from facade_change.segmentation import mask2former_cache; "
                                    "print(mask2former_cache())"], cwd=cd.REPO, text=True)
    target = Path(path.strip())
    if target.is_dir():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    packages = ["huggingface-hub==0.26.5", "tokenizers==0.20.3", "safetensors==0.5.3",
                "regex==2024.11.6", "PyYAML==6.0.2"]
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / "packages"
        # Keep the worker's NumPy ABI. Resolve Hub's own dependencies, including YAML.
        install = [*prefix, "-m", "pip", "install", "--only-binary=:all:", "--target", str(staged)]
        subprocess.run([*install, *packages], cwd=cd.REPO, check=True)
        subprocess.run([*install, "--no-deps", "transformers==4.46.3"], cwd=cd.REPO, check=True)
        probe = ("import sys; sys.path.insert(0,sys.argv[1]); import yaml; "
                 "from transformers.models.mask2former.modeling_mask2former import "
                 "Mask2FormerPixelDecoder, Mask2FormerTransformerModule")
        subprocess.run([*prefix, "-c", probe, str(staged)], cwd=cd.REPO, check=True)
        staged.rename(target)


def prepare_heads(root, data, out, config, names, args, fits, *, timer=None):
    shared = root / "pipeline_full/cd/training/shared"
    aug = shared / "augmentations"
    dino = None
    dino_error = None
    setup_error = None
    stock = config["segmenters"]["lposs_stock"]
    previous = read_json(args.resume_from / TRAINING) if args.resume_from else {}
    save = out / "2026-12-29-training.local.json"
    write_json(save, config)
    for name in tqdm([n for n in names if n in HEADS], desc="Обучение или проверка весов", unit="мод."):
        started = time.monotonic()
        print(f"\n{name} · проверка весов", flush=True)
        try:
            if timer:
                timer.start_fit(name)
            aug_hash = sha256(aug / "run.json")
            cd.check(read_json(shared / base.INPUTS)["shared/augmentations"] == aug_hash,
                     "Аугментации не совпадают с cd-base")
            head, rank = HEADS[name]
            folder = out / "training" / name
            estimate = getattr(args, "estimate", False)
            smoke = args.smoke or estimate
            old = previous.get(name, {})
            from_previous = old.get("status") == ("completed_smoke" if smoke else "completed_exploratory")
            if from_previous:
                folder = Path(old["training_run"]).resolve(strict=True)
                allowed = (root / "pipeline_full", out.parent)
                cd.check(folder.name == name and any(folder.is_relative_to(base_dir) for base_dir in allowed),
                         f"Другая папка обучения · {folder}")
            elif name in base.DINO:
                for candidate, partial in ((shared / name, False),
                                           (shared.parents[1] / base.EPOCH_DIR / "training/shared" / name, True)):
                    if partial and not args.smoke:
                        continue
                    status = "completed_smoke" if partial else "completed_exploratory"
                    if (candidate / "run.json").is_file() and read_json(candidate / "run.json").get("status") == status:
                        folder, smoke = candidate, partial
                        break
            if head in CLIP_HEADS:
                worker = stock["worker_python"]
                options = ["--methods-config", str(save)]
            else:
                if dino is None and not dino_error:
                    try:
                        sources = cd.config_sources(root, args.methods_config)
                        dino = cd.options_for("dinov2", sources, data.dataset_path, None)
                    except Exception as exc:
                        dino_error = str(exc)
                if dino_error:
                    raise ValueError(dino_error)
                worker = dino["worker_python"]
                options = ["--source-root", dino["source_root"], "--checkpoint", dino["checkpoint_path"]]
            reused = folder != out / "training" / name
            if head.endswith("_m2f") and args.setup_mask2former:
                if setup_error:
                    raise ValueError(setup_error)
                try:
                    setup_mask2former(worker)
                except Exception as exc:
                    setup_error = str(exc)
                    raise
            if not reused:
                folder.parent.mkdir(exist_ok=True)
                rate = .001 if head.startswith("linear") or head == "cnn" else .0001
                cmd = [worker, "-s", "-B", "-u", "-m", "facade_change", "workflow", "train", "segmentation",
                       "--dataset", str(data.dataset_path), "--augmentations", str(aug), "--coco-background",
                       "--device", cd.DEVICE, "--head", head, "--lora-rank", str(rank),
                       "--batch-size", "2" if head.endswith("_m2f") else "4",
                       "--learning-rate", str(rate), "--out", str(folder), *options]
                if timer:
                    cmd.extend(["--epochs", str(timer.epochs)])
                if smoke:
                    cmd.append("--timing-sample" if estimate else "--smoke")
                print(f"{name} · {'1 короткая эпоха' if smoke else 'TRAIN'} · {worker}", flush=True)
                if timer:
                    timer.train(name, folder, cmd)
                else:
                    subprocess.run(cmd, check=True, cwd=cd.REPO)
            fit = verify_fit(folder, name, data, aug_hash, smoke)
            if timer and not smoke:
                cd.check(fit["epochs"] == timer.epochs, f"Другое число эпох · {folder}")
            if from_previous:
                cd.check(fit["checkpoint_sha256"] == old["checkpoint_sha256"],
                         f"Изменились веса после прошлого запуска · {folder}")
            fits[name] = dict(fit, reused=reused, worker_python=worker)
            action = "из прошлого запуска" if from_previous else "из CD" if reused else "обучено"
            print(f"{name} · {action} · {folder}", flush=True)
            if name not in CLIP_HEADS:
                config["segmenters"][name] = dict(kind=s1.DINO, training_run=str(folder), confidence=.5,
                                                   worker_python=worker, device=cd.DEVICE, variants=["fixed"])
                if head.endswith("_m2f"):
                    config["segmenters"][name]["batch_size"] = 2
        except Exception as exc:
            detail = f"{type(exc).__name__} · {exc}"
            print(name, detail, flush=True)
            fits[name] = dict(status="failed", reason=detail)
        fits[name]["seconds"] = round(time.monotonic() - started, 2)
        write_json(out / TRAINING, fits)
        if timer:
            timer.finish_fit(name, fits[name])
    for key, parent in ABLATIONS.items():
        if key in names and parent in config["segmenters"]:
            config["segmenters"][key] = dict(config["segmenters"][parent], disable_set_ao=True)


def frame_checks(data, image, out, config, names, args, fits, *, targets=None):
    head = s1._project_head(config["vocabularies"]["domain"], data.categories)
    selection = config["selection"] = dict(
        dataset=str(data.dataset_path), split="val", image_id=str(image["image_id"]) if image else None, valid_mask=None,
        coco_background=True, include_lposs_plus="lposs_plus" in names, include_gla_clip="gla_clip" in names,
        lposs_ft_run=fits.get("maskclip_ft", {}).get("training_run", str(out / "training/maskclip_ft")))
    if "maskclip_ft_depth1" in names:
        selection["lposs_ft_depth1_run"] = fits.get("maskclip_ft_depth1", {}).get(
            "training_run", str(out / "training/maskclip_ft_depth1"))
    if "lposs_sam3" in names:
        selection["refine_lposs"] = s1.refinement_policy(2)
    if "yoloe_sam3" in names:
        selection["refine_yoloe"] = s1.refinement_policy(2, source="yoloe")
    methods = [("S1", n, s1.DINO) for n in names if n in (*HEADS, *ABLATIONS) and n not in CLIP_HEADS]
    methods.extend(row for row in s1._comparison_methods(selection) if row[1] in names)
    print("S1 · проверка моделей в их окружениях", flush=True)
    with tqdm(methods, desc="S1 · проверка окружений", unit="мод.") as progress:
        checks = s1._frame_checks(config, data.categories, data.metadata, routes.variants,
                                 routes.vocabulary_key, methods=progress)
    for name in checks:
        parent = s1.adapters.clip_head(name) if name in s1.adapters.FITTED_CLIP else ABLATIONS.get(name, name)
        fit = fits.get(parent, {})
        if fit.get("reason"):
            checks[name].update(status="unavailable", reason=fit["reason"])

    bank = support = None
    if "yoloe_visual_sam3" in names:
        try:
            bank = support_set(data, head, targets or image, out, args.yoloe_visual_support, visual=True)
            selection["yoloe_visual_support"] = bank.plan["manifest"]
            write_json(out / "2026-12-29-yoloe-support.json", bank.plan)
            for name, condition in bank.conditions.items():
                checks[name] = dict(checks[s1.YOLOE_REFINED], visual=condition)
                if not condition["active_channels"]:
                    checks[name].update(status="unavailable", reason="Недостаточно проверенных примеров TRAIN")
        except Exception as exc:
            for name in s1.visual.MODES:
                checks[name] = dict(plan="S1.9", kind="sam3", status="unavailable", reason=str(exc))

    if set(RNS).intersection(names):
        try:
            support = support_set(data, head, targets or image, out, args.rns_support, visual=False)
            selection["rns_support"] = support.plan["manifest"]
            write_json(out / "2026-12-29-rns-support.json", support.plan)
        except Exception as exc:
            error = str(exc)
        env = {}
        for name, variant in RNS.items():
            if name not in names:
                continue
            try:
                if support is None:
                    raise ValueError(error)
                spec = settings.rns_spec(config, variant, env)
                config["rns_variants"][variant] = spec
                checks[name] = s1.rns.check({"segmenters": {"rns": spec}}, head, support)
            except Exception as exc:
                checks[name] = dict(plan="S1.8", kind="rns", status="unavailable", reason=str(exc))
    return checks, bank, support


def scan_yoloe(data, out, check, run):
    """Scan text proposals with one worker. Only the configured cutoff can qualify a smoke frame."""
    if check["status"] != "resources_checked":
        raise ValueError(f"YOLOE → SAM3 · {check['reason']}")
    detector = check["detector"]
    checked = detector["preflight"]
    bound = s1.adapters.asset_fingerprint(checked)
    options = dict(checked["config"], s1_assets_sha256=bound)
    threshold = detector["confidence"]
    cap = check["policy"]["max_per_class"]
    levels = sorted({.01, .05, .1, .15, .2, .25, threshold})
    images, outputs = [], []
    selected = None
    ids = sorted(data.image_ids("val"), key=str)
    if not ids:
        raise ValueError("Нет снимков VAL для проверки YOLOE")
    print(f"YOLOE · {len(ids)} фото VAL · порог {threshold:g} · до {cap} рамок на класс", flush=True)
    run["dataset_provenance"] = data.metadata
    with s1.remote.SemanticPool(log_dir=out / "logs") as pool:
        for key in tqdm(ids, desc="YOLOE · текст · VAL", unit="фото"):
            image = data.images[key]
            rgb = data.load_image(key)[0]
            arrays, meta = pool.detect_boxes(options, check["vocabulary"], rgb.copy())
            run["inference_performed"] = True
            info = meta["method_metadata"]
            if s1.adapters.asset_fingerprint(info["provenance"]) != bound:
                raise ValueError(f"YOLOE · изменились ресурсы модели · {key}")
            # SemanticPool has validated the detections and RGB. Use the same selection as S1.
            det = arrays["detections"]
            raw, boxes, classes, unions = s1.adapters.yoloe.select(
                det, rgb.shape[:2], check["head"], check["vocabulary"], threshold, cap)
            del arrays, unions
            best = max(raw, key=lambda x: x["score"], default={})
            row = dict(image_id=key, building_id=s1._building(image), candidates=len(raw),
                       max_score=best.get("score"), top_class=best.get("name"), selected=len(boxes),
                       **{f"at_{t}": int((det[:, 4] >= det.dtype.type(t)).sum()) for t in levels})
            images.append(row)
            outputs.append(dict(**row, rgb_sha256=info["rgb_sha256"], raw=raw, classes=classes))
            if selected is None and boxes:
                selected = key
            s1._event(out, "yoloe_scan_image", **row)
    summary = []
    proposed = sum(r["candidates"] > 0 for r in images)
    print(f"До отбора · {sum(r['candidates'] for r in images)} кандидатов на {proposed}/{len(images)} фото")
    print("Порог     Фото с рамками    Рамок до лимита")
    for level in levels:
        counts = [r[f"at_{level}"] for r in images]
        hits = sum(n > 0 for n in counts)
        summary.append(dict(confidence=level, images=hits, proposals=sum(counts)))
        marker = "  ← рабочий" if level == threshold else ""
        print(f"{level:>6g}    {hits:>5}/{len(images):<5}       {sum(counts):>7}{marker}")
    top = max(images, key=lambda r: r["max_score"] if r["candidates"] else -1)
    if top["candidates"]:
        print(f"Максимум · {top['max_score']:.6g} · {top['top_class']} · фото {top['image_id']}")
    else:
        print("YOLOE не вернул ни одного кандидата до отбора")
    print("Класс                    Фото с рамками    Выбрано рамок    Макс. оценка")
    class_rows = []
    for channel, head in enumerate(check["head"]):
        counts = [r["classes"][channel]["selected"] for r in outputs]
        peak = max((x["score"] for r in outputs for x in r["raw"] if x["channel"] == channel), default=None)
        hits = sum(n > 0 for n in counts)
        class_rows.append(dict(**head, images_with_boxes=hits, selected=sum(counts), max_score=peak))
        value = "—" if peak is None else f"{peak:.6g}"
        print(f"{head['name']:<24} {hits:>5}/{len(images):<5}      {sum(counts):>6}          {value:>10}")
    report = dict(split="val", diagnostic_only=True, images=len(images), confidence=threshold,
                  max_per_class=cap, images_with_boxes=sum(r["selected"] > 0 for r in images),
                  images_with_candidates=proposed, selected_image_id=selected, thresholds=summary, classes=class_rows)
    s1.report._write_csv(out / f"{YOLOE_SCAN}.csv", images)
    write_json(out / f"{YOLOE_SCAN}.json", dict(**report, detector=detector, detections=outputs))
    print("Диагностика", out / f"{YOLOE_SCAN}.csv", flush=True)
    run["yoloe_scan"] = report
    return selected


def results(out, names, fits):
    metrics = read_json(out / "metrics.json")
    rows = {r["segmenter"]: r for r in metrics["methods"]}
    by_method = {}
    for name in names:
        keys = tuple(s1.visual.MODES) if name == "yoloe_visual_sam3" else (name,)
        errors = []
        seconds = fits.get(name, {}).get("seconds", 0)
        for key in keys:
            row = rows[key]
            seconds += row.get("wall_seconds") or 0
            if key in s1.YOLOE_METHODS:
                seconds += row.get("proposal_seconds") or 0
            if row["status"] != "completed":
                errors.append(f"{key} · {row.get('reason') or row['status']}")
            elif row.get("selected_proposals") == 0:
                hint = "Проверьте --smoke --yoloe-scan" if key == s1.YOLOE_REFINED else "Смените --image-id"
                errors.append(f"{key} · нет рамок, вызов SAM3 с рамкой не проверен. {hint}")
            elif not any(c["segmenter"] == key and c["status"] == "evaluated" for c in metrics["classes"]):
                errors.append(f"{key} · нет оценённых классов на VAL")
        by_method[name] = dict(status="incomplete" if errors else "completed", seconds=round(seconds, 2),
                               reason=" | ".join(errors), outputs=list(keys))
    return by_method


def clip_split(root, out, args):
    """Train once per depth on TRAIN or use the frozen VAL pair for TEST. Replays never fit."""
    origin = args.clip_rescore or args.clip_test
    replay = bool(args.clip_rescore)
    old = read_json(origin / "run.json") if origin else None
    if old and old["kind"] == "segmentation_estimate":
        raise ValueError("Замер времени не подходит для пересчёта CLIP или оценки TEST")
    split = old["clip_split"] if replay else "test" if args.clip_test else "val"
    smoke = bool(replay and old["kind"] == "segmentation_smoke")
    locked = previous = None
    if split == "test":
        val = Path(old["clip_val_run"]) if replay else origin
        locked = clip_study.read_lock(val)
    data = PreparedData(root / "pipeline_full/crops", splits=(split,), allow_test=split == "test",
                        coco_background=True)
    if origin:
        if sha256(origin / CONFIG) != old["input_config"]["sha256"]:
            raise ValueError(f"Изменилась конфигурация · {origin}")
        config, fits = read_json(origin / CONFIG), old["training"]
        if replay:
            name = clip_study.PREFIX + "-comparison.json"
            if old["artifact_sha256"].get(name) != sha256(origin / name):
                raise ValueError("Повреждён индекс исходных оценок CLIP")
            previous = read_json(origin / name)
        write_json(out / TRAINING, fits)
    else:
        config = settings.resolve(root, data, args.config)
        settings.stock_source(config["segmenters"]["lposs_stock"], setup=args.setup_lposs, plus=False)
        fits = {}
        prepare_heads(root, data, out, config, CLIP_HEADS, args, fits)
    if smoke:
        image = image_for(data, config["selection"]["image_id"])
    else:
        image = data.images[data.image_ids(split)[0]]
    checks, _, _ = frame_checks(data, image, out, config, clip_study.METHODS, args, fits)
    write_json(out / CONFIG, config)
    run = run_record("clip_rescore" if replay else "clip_comparison", config)
    code = [s1, s1.adapters, s1.worker, s1.remote, routes, clip_study]
    sources = {Path(m.__file__).name: sha256(Path(m.__file__)) for m in code}
    run.update(clip_split=split, categories=data.categories, category_to_channel=data.metadata["category_to_channel"],
               dataset_provenance=data.metadata, training=fits, diagnostic_only=smoke, inference_performed=False,
               input_config=dict(path=str(out / CONFIG), sha256=sha256(out / CONFIG)),
               source_sha256=old["source_sha256"] if replay else sources)
    if replay:
        run.update(clip_parent=str(origin), rescore_source_sha256=sources)
        if old.get("native_clip_frames"):
            run["native_clip_frames"] = old["native_clip_frames"]
    if split == "test":
        run.update(clip_val_run=str(val), frozen_thresholds_sha256=sha256(val / clip_study.LOCK))
    write_json(out / "run.json", run)
    try:
        cache = None if run.get("native_clip_frames") else s1.Cache((origin if replay else out) / "cache")
        clip_study.compare(out, run, data, checks, cache=cache, smoke=smoke, locked=locked, previous=previous)
    except BaseException as exc:
        finish_record(out, run, "failed", error=str(exc))
        raise
    finish_record(out, run, "completed")
    return 0


def execute(root, out, names, args):
    started = time.monotonic()
    splits = ("val",) if args.yoloe_scan else ("train", "val")
    data = PreparedData(root / "pipeline_full/crops", splits=splits, coco_background=True)
    image = None if args.yoloe_scan else image_for(data, args.image_id)
    if image is not None:
        print(f"VAL · {image['image_id']} · {image['width']}×{image['height']} · {out}", flush=True)
    config = settings.resolve(root, data, args.config)
    dependencies = requested(names)
    if args.setup_sources or args.setup_workers:
        settings.setup_sources(config, dependencies, s1, setup_workers=args.setup_workers)
    if args.resume_from:
        resume_support(args, names)
    out = new_directory(out)
    if set(names).intersection((*clip_study.METHODS, "lposs_plus")):
        try:
            settings.stock_source(config["segmenters"]["lposs_stock"], setup=args.setup_lposs,
                                  plus="lposs_plus" in names)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(f"LPOSS · {exc}", flush=True)
    fits = {}
    if not args.yoloe_scan:
        prepare_heads(root, data, out, config, names, args, fits)
    checks, bank, support = frame_checks(data, image, out, config, dependencies, args, fits)
    if args.yoloe_scan:
        checks = {s1.YOLOE_REFINED: checks[s1.YOLOE_REFINED]}
        config["selection"]["yoloe_scan"] = "first nonempty VAL by string image ID at configured confidence"
    config_path = out / CONFIG
    write_json(config_path, config)
    run = run_record("segmentation_smoke", config)
    files = [Path(m.__file__) for m in (s1, s1.visual, s1.rns, routes, s1.adapters, s1.worker,
                                       s1.remote, s1.adapters.yoloe, s1.adapters.gla_clip, settings)]
    if args.setup_workers:
        files.append(Path(__file__).with_name("2026-12-29_seg_workers.py"))
    run.update(run_id=out.name, source_sha256={p.name: sha256(p) for p in [*files, Path(__file__)]},
               input_config=dict(path=str(config_path), sha256=sha256(config_path)),
               inference_performed=False, diagnostic_only=True, records=0, training=fits)
    write_json(out / "run.json", run)

    def event(kind, **fields):
        s1._event(out, kind, **fields)
        if kind in ("method_started", "method_failed", "method_blocked"):
            print(f"{kind} · {fields['segmenter']} {fields.get('reason', '')}", flush=True)

    for name, check in checks.items():
        if check["status"] != "resources_checked":
            print(f"{name} · недоступно · {check['reason']}", flush=True)
    state = "failed"
    try:
        if args.yoloe_scan:
            target = scan_yoloe(data, out, checks[s1.YOLOE_REFINED], run)
            if target is None:
                reason = "На VAL нет рамок при рабочем пороге. SAM3 с рамкой не проверен."
                run["reason"] = reason
                report = dict(status="incomplete", requested=1, completed=0, image_id=None,
                              methods={s1.YOLOE_REFINED: dict(status="incomplete", reason=reason)},
                              seconds=round(time.monotonic() - started, 2), test_used=False,
                              yoloe_scan=run["yoloe_scan"])
                write_json(out / REPORT, report)
                state = "incomplete"
                print(reason, "\nОтчёт", out / REPORT)
                return 1
            image = data.images[target]
            print(f"Проверяю всю цепочку YOLOE → SAM3 на снимке VAL · {target}", flush=True)
            config["selection"]["image_id"] = str(target)
            write_json(config_path, config)
            run["input_config"]["sha256"] = sha256(config_path)
            run["config_sha256"] = run_record(run["kind"], config)["config_sha256"]
            write_json(out / "run.json", run)
        cache = s1.Cache(out / "cache", event=event)
        status, _ = s1.compare_frame(out, cache, run, event, routes.variants, routes.vocabulary_key,
                                     data=data, checks=checks, bank=bank, support=support)
        for pool in (bank, support):
            if pool:
                pool.fingerprints.verify()
        rows = results(out, names, fits)
        complete = sum(r["status"] == "completed" for r in rows.values())
        if all(rows.get(m, {}).get("status") == "completed" for m in clip_study.METHODS):
            run["clip_split"] = "val"
            clip_study.compare(out, run, data, checks, cache=cache, smoke=True)
        # A single successful method cannot form a cross-method comparison in S1.
        passed = complete == len(names) and (len(checks) == 1 or status == "completed")
        state = "completed_smoke" if passed else "incomplete"
        if passed and len(checks) == 1:
            run.pop("reason", None)
        report = dict(status=state, methods=rows, completed=complete, requested=len(names),
                      image_id=image["image_id"], seconds=round(time.monotonic() - started, 2),
                      free_gib=round(shutil.disk_usage(out).free / 2**30, 2), test_used=False)
        if args.yoloe_scan:
            report["yoloe_scan"] = run["yoloe_scan"]
            result, = read_json(out / "metrics.json")["methods"]
            if result["status"] == "completed":
                report["yoloe_scan"]["smoke"] = {k: result[k] for k in (
                    "selected_proposals", "accepted_masks", "rejected_prompts")}
                print(f"YOLOE → SAM3 · рамок {result['selected_proposals']} · "
                      f"принято масок {result['accepted_masks']} · отклонено рамок {result['rejected_prompts']}")
        write_json(out / REPORT, report)
        print(f"\nСегментация · {complete}/{len(names)} · {report['seconds']} с · свободно {report['free_gib']} ГиБ")
        for name, row in rows.items():
            print(f"{name:<22} {row['status']:<12} {row['seconds']:>7.1f} с  {row['reason']}")
        print("Отчёт", out / REPORT, "\nКонфигурация", config_path)
        if status != "completed" and isinstance(run.get("reason"), str):
            print("S1 ·", run["reason"])
        return int(state != "completed_smoke")
    except KeyboardInterrupt:
        state = "interrupted"
        raise
    finally:
        finish_record(out, run, state)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--full", action="store_true", help="Full training and all VAL images. No TEST.")
    mode.add_argument("--estimate", action="store_true", help="Measure training and inference on a fixed subset")
    mode.add_argument("--smoke", action="store_true", help="Short TRAIN fit, native VAL prediction, no TEST")
    mode.add_argument("--clip-val", action="store_true", help="Fit two CLIP depths and calibrate all six on VAL")
    mode.add_argument("--clip-test", type=Path, metavar="VAL_DIR", help="Apply a frozen full VAL run on TEST")
    mode.add_argument("--clip-rescore", type=Path, metavar="DIR", help="Read verified raw scores, no inference")
    cli.add_argument("--clip-only", action="store_true", help="Smoke or list just the six CLIP variants")
    mode.add_argument("--plan-only", action="store_true", help="List methods without reading local data")
    cli.add_argument("--root", type=Path, default=cd.crops_all.DEFAULT_ROOT)
    cli.add_argument("--config", type=Path, help="Local S1 segmenters, detectors, prompts and RNS variants")
    cli.add_argument("--methods-config", type=Path, help="Local CD methods config for the DINOv2 backbone")
    cli.add_argument("--methods", nargs="+", choices=METHODS)
    cli.add_argument("--setup-mask2former", action="store_true",
                     help="Install optional decoder packages into an isolated cache for the DINO worker")
    cli.add_argument("--setup-lposs", action="store_true",
                     help="Fetch pinned stock LPOSS sources into an isolated cache if missing")
    cli.add_argument("--setup-sources", action="store_true",
                     help="Prepare pinned GLA-CLIP, DINO, SAM3, YOLOE and RNS code and check worker modules")
    cli.add_argument("--setup-workers", action="store_true",
                     help="Includes --setup-sources. Add missing packages in private worker environments "
                          "and check imports. May install third-party GPU FAISS wheels for RNS.")
    cli.add_argument("--resume-from", type=Path,
                     help="Reuse verified training checkpoints and completed full VAL frames from a previous run")
    cli.add_argument("--image-id", help="One VAL image ID, default largest reviewed native grid")
    cli.add_argument("--yoloe-scan", action="store_true",
                     help="Smoke only. Inspect text YOLOE on VAL and test SAM3 on the first frame with boxes")
    cli.add_argument("--yoloe-visual-support", type=Path)
    cli.add_argument("--rns-support", type=Path)
    args = cli.parse_args(argv)
    if args.yoloe_scan and (not args.smoke or args.methods or args.image_id is not None
                           or args.clip_only or args.resume_from):
        cli.error("--yoloe-scan требует --smoke без --methods, --image-id, --clip-only и --resume-from")
    queue = args.full or args.estimate
    if (args.setup_sources or args.setup_workers) and not (args.smoke or queue):
        cli.error("--setup-sources и --setup-workers доступны с --smoke, --estimate и --full")
    if queue and args.image_id is not None:
        cli.error("--image-id доступен только с --smoke")
    if args.estimate and args.resume_from:
        cli.error("--estimate не переиспользует короткие обучения, уберите --resume-from")
    full_clip = args.clip_val or args.clip_test or args.clip_rescore
    if (args.clip_only or full_clip) and args.methods:
        cli.error("Для общего протокола нужны все шесть вариантов. Уберите --methods.")
    if full_clip and (args.image_id or args.clip_only):
        cli.error("--image-id и --clip-only несовместимы с отдельными режимами сравнения CLIP")
    if (args.clip_test or args.clip_rescore) and (args.config or args.resume_from or args.setup_lposs):
        cli.error("Для TEST и пересчёта используются сохранённые настройки и веса.")
    names = requested(clip_study.METHODS if args.clip_only or full_clip else args.methods)
    label = "сохранённые карты" if args.clip_rescore else "TRAIN и VAL · без TEST"
    if args.yoloe_scan:
        names = [s1.YOLOE_REFINED]
        label = "диагностика YOLOE на VAL · без обучения и TEST"
    if args.clip_test:
        label = "TEST · пороги VAL"
    if args.estimate:
        label = "замер времени на части TRAIN и VAL · без TEST"
    print(f"Сегментация · вариантов {len(names)} · {label}")
    print(", ".join(names))
    if args.plan_only:
        return 0
    root = args.root.expanduser().resolve()
    try:
        with cache_lock(root / "pipeline_full/segmentation") as parent:
            if queue:
                runner = importlib.import_module(".2026-12-29_seg_full", __package__)
                return runner.execute(root, names, args)
            if args.resume_from:
                folder = args.resume_from.expanduser()
                folder = (parent / folder if len(folder.parts) == 1 else folder).resolve(strict=True)
                cd.check(folder.parent == parent and (folder / TRAINING).is_file(),
                         f"Укажите предыдущую папку с {TRAINING} внутри {parent}")
                args.resume_from = folder
            if full_clip:
                for key in ("clip_test", "clip_rescore"):
                    folder = getattr(args, key)
                    if folder:
                        folder = folder.expanduser()
                        if len(folder.parts) == 1 and (parent / folder).is_dir():
                            folder = parent / folder
                        if folder.parent != parent:
                            target = cd.gate.storage.full_root(root / "pipeline_full") / "segmentation"
                            folder = (target / folder if len(folder.parts) == 1 else folder).resolve(strict=True)
                            if folder.parent != target:
                                raise ValueError(f"Укажите папку запуска в {parent} или {target}")
                        setattr(args, key, folder)
                stage = "test" if args.clip_test else "val" if args.clip_val else "rescore"
                target = cd.gate.storage.full_root(root / "pipeline_full") / "segmentation"
                cd.gate.storage.check_output(target, probe=True)
                out = new_directory(target / datetime.now().strftime(f"%Y-%m-%d-%H%M%S-%f-clip-{stage}"))
                return clip_split(root, out, args)
            out = parent / datetime.now().strftime("%Y-%m-%d-%H%M%S-%f-smoke")
            return execute(root, out, names, args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        cli.error(str(exc))
