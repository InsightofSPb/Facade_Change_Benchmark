"""Full S1 queue on the original VAL grid, with an independent, bounded timing run."""
from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime
import importlib
from pathlib import Path
import time

from tqdm import tqdm

from .io import finish_record, new_directory, read_json, run_record, sha256, write_json

seg = importlib.import_module(".2026-12-29_seg_all", __package__)
timing = importlib.import_module(".2026-12-29_seg_time", __package__)
s1 = seg.s1
REPORT = "2026-12-29-seg-full.json"
PROGRESS = "2026-12-29-frames.json"
SUMMARY = "2026-12-29-seg-summary.csv"


def sample_images(images):
    """One deterministic image per size tertile, without consulting predictions or annotations."""
    ordered = sorted(images, key=lambda x: (x["width"] * x["height"], str(x["image_id"])))
    count = min(len(images), 3)
    return [ordered[(2 * i + 1) * len(images) // (2 * count)] for i in range(count)]


def batches(names):
    # S1's prompt chains share the same frame, LPOSS evidence and SAM3 session.
    together = {"sam3", "lposs_sam3", "yoloe_sam3", "yoloe_visual_sam3"}
    if "lposs_sam3" in names:
        together.add("lposs_stock")
    groups = {name: [name] for name in names if name not in together}
    if together.intersection(names):
        groups["sam3"] = [name for name in names if name in together]
    return groups


def outputs(name):
    return list(s1.visual.MODES) if name == "yoloe_visual_sam3" else [name]


def report(out, entries, rows, names, data, images, diagnostic):
    """Use the verified S1 confusion counts. Empty proposals are ordinary empty predictions."""
    methods = [key for name in names for key in outputs(name)]
    indexed = defaultdict(list)
    for row in rows:
        if row["status"] == "evaluated" and row["building_id"] is not None:
            indexed[row["segmenter"], row["class_id"]].append(row)
    buildings, classes, table = [], [], []
    for key in methods:
        scores = []
        for category in data.categories:
            header = dict(segmenter=key, class_id=category["id"], class_name=category["name"])
            detail, result = s1._class_results(header, indexed[key, category["id"]])
            buildings.extend(detail)
            scores.append(result)
        classes.extend(scores)
        jobs = [e["methods"][key] for e in entries if key in e["methods"]]
        done = [j for j in jobs if j["status"] == "completed" and j.get("cache_key")]
        ok = len(done) == len(images) and any(r["frame_count"] for r in scores)
        errors = [str(j.get("reason") or j["status"]) for j in jobs if j["status"] != "completed"]
        fresh = [j for j in done if not j.get("reused")]
        seconds = sum((j.get("wall_seconds") or 0) +
                      ((j.get("proposal_seconds") or 0) if key in s1.YOLOE_METHODS else 0) for j in fresh)
        table.append(dict(method=key, status="completed" if ok else "incomplete", images=len(done),
                          reused=len(done) - len(fresh), seconds=round(seconds, 3),
                          images_without_boxes=sum(j.get("selected_proposals") == 0 for j in done),
                          classes=sum(r["iou"] is not None for r in scores),
                          miou=s1.report._mean(r["iou"] for r in scores) if ok else None,
                          f1=s1.report._mean(r["f1"] for r in scores) if ok else None,
                          diagnostic_only=diagnostic or any(r["diagnostic_only"] for r in scores),
                          reason=errors[0] if errors else "" if ok else "Нет оценки по всей выборке"))
    for suffix, items in (("classes", classes), ("buildings", buildings), ("images", rows)):
        s1.report._write_csv(out / f"2026-12-29-seg-{suffix}.csv", items)
    s1.report._write_csv(out / SUMMARY, table)
    completed = {r["method"] for r in table if r["status"] == "completed"}
    return table, [name for name in names if not completed.issuperset(outputs(name))]


def process_frame(out, batch, data, checks, image, old, pool, bank, support):
    key = image["image_id"]
    cfg = s1._single_config(batch["config"], key)
    child = None
    if old and old["status"] == "completed":
        try:
            child = s1._verified_frame(old, batch, cfg, data, None, checks)
        except (KeyError, OSError, TypeError, ValueError) as error:
            print(f"VAL {key} · пересчёт · {error}", flush=True)
    if child is None:
        child = s1._attempt_frame(out, batch, cfg, data, checks, None, seg.routes.variants,
                                  seg.routes.vocabulary_key, bank=bank, support=support, pool=pool)
        committed = sha256(out / "run.json")
        batch["inference_performed"] |= child["inference_performed"]
        reused = False
    else:
        out = Path(old["run_path"]).parent
        committed, reused = old["run_sha256"], True
    if child["exit_code"] == 130:
        raise KeyboardInterrupt
    return s1._frame_result(out, child, image, reused, committed)


def infer(out, run, data, checks, bank, support, groups, images, total, timer, parent):
    entries, rows, links, inputs = [], [], {}, {}
    old = read_json(parent / PROGRESS) if parent and (parent / PROGRESS).is_file() else {}
    for group, names in groups.items():
        keys = [k for name in names for k in outputs(name)]
        current = {k: checks[k] for k in keys}
        run["preflight_sha256"] = s1.digest(current)
        job = timer.jobs["val/" + group]
        job.update(status="running", images=0)
        started = time.monotonic()
        walls, startup, failed = [], 0., False
        keep = len(current) == 1
        context = s1.remote.SemanticPool(log_dir=out / "logs") if keep else nullcontext()
        progress = tqdm(images, desc=f"VAL · {group}", unit="фото", dynamic_ncols=True)
        with context as pool, progress:
            for index, image in enumerate(progress, 1):
                path = out / "frames" / group / f"{index:06d}"
                label = f"{group}/{index}"
                previous = old.get(label)
                if previous and previous["image_id"] != image["image_id"]:
                    previous = None
                tick = time.monotonic()
                entry, scores = process_frame(path, run, data, current, image, previous, pool, bank, support)
                fingerprint = entry.get("input_cache_key")
                if fingerprint and inputs.setdefault(entry["image_id"], fingerprint) != fingerprint:
                    raise ValueError(f"Между методами изменились RGB или маски VAL · {entry['image_id']}")
                links[label] = {k: entry[k] for k in ("image_id", "status", "run_path", "run_sha256")}
                if s1.GLA in entry["methods"]:
                    links[label]["methods"] = {s1.GLA: {"cache_key": entry["methods"][s1.GLA].get("cache_key")}}
                entries.append(entry)
                rows.extend(scores)
                write_json(out / PROGRESS, links)
                s1._event(out, "frame_linked", group=group, image_id=image["image_id"],
                          status=entry["status"], run_path=entry["run_path"], run_sha256=entry["run_sha256"])
                failed |= entry["status"] != "completed"
                if entry["status"] != "completed":
                    print(f"{group} · кадр {image['image_id']} · {entry['reason']}", flush=True)
                if not entry["reused"]:
                    walls.append(time.monotonic() - tick)
                    if keep and len(walls) == 1:
                        startup = entry["methods"][keys[0]].get("init_seconds") or 0.
                job.update(images=index, seconds=time.monotonic() - started, reused=index - len(walls))
                if walls:
                    projected = timing.image_projection(walls, total - job["reused"], startup)
                    job.update(projected_seconds=projected + job["seconds"] - sum(walls),
                               seconds_per_image=sum(walls) / len(walls), startup_seconds=startup)
                result = timer.save()
                if result["eta_seconds"] is not None:
                    progress.set_postfix_str("очередь ~" + timing.clock.duration(result["eta_seconds"]))
        job.update(status="failed" if failed else "completed", seconds=time.monotonic() - started)
        if not timer.estimate:
            job["projected_seconds"] = job["seconds"]
        forecast = f" · на весь VAL ~{timing.clock.duration(job.get('projected_seconds'))}" if timer.estimate else ""
        timer.save(f"VAL · {group} · {job['status']} · {timing.clock.duration(job['seconds'])}{forecast}")
    for source in (bank, support):
        if source:
            source.fingerprints.verify()
    return entries, rows


def matched_clip(out, run, data, checks, entries, timer, images, total):
    """Read the exact raw S1 archives. No second CLIP forward pass."""
    started = time.monotonic()
    frames = {name: {} for name in seg.clip_study.METHODS}
    for entry in entries:
        for name in frames.keys() & entry["methods"].keys():
            frames[name][str(entry["image_id"])] = dict(
                path=str(Path(entry["run_path"]).parent), sha256=entry["run_sha256"],
                archive_sha256=entry["methods"][name]["artifact_sha256"])
    run.update(native_clip_frames=frames, clip_split="val")
    if timer.estimate:
        run["timing_image_ids"] = [r["image_id"] for r in images]
    seg.clip_study.compare(out, run, data, checks, cache=None, smoke=timer.estimate)
    elapsed = time.monotonic() - started
    timer.jobs["clip"].update(status="completed", seconds=elapsed,
                              projected_seconds=elapsed * total / len(images))
    timer.save("Сравнение CLIP")


def execute(root, names, args):
    started = time.monotonic()
    source = root / "pipeline_full"
    target = seg.cd.gate.storage.full_root(source) / "segmentation"
    if target.is_symlink():
        raise ValueError(f"Путь к результатам перенаправлен · {target}")
    seg.cd.gate.storage.check_output(target, probe=True)
    data = seg.PreparedData(source / "crops", splits=("train", "val"), coco_background=True)
    images = [data.images[key] for key in data.image_ids("val")]
    total = len(images)
    if not total or not all(s1._building(image) for image in images):
        raise ValueError("Для оценки по зданиям нужны проверенные building_id всех снимков VAL")
    config = seg.settings.resolve(root, data, args.config)
    if args.setup_sources or args.setup_workers:
        seg.settings.setup_sources(config, names, s1, setup_workers=args.setup_workers)
    if set(names).intersection((*seg.clip_study.METHODS, "lposs_plus")):
        seg.settings.stock_source(config["segmenters"]["lposs_stock"], setup=args.setup_lposs,
                                  plus="lposs_plus" in names)
    if args.resume_from:
        folder = args.resume_from.expanduser()
        folder = (target / folder if len(folder.parts) == 1 else folder).resolve(strict=True)
        if folder.parent != target or read_json(folder / "run.json").get("kind") != "segmentation_full":
            raise ValueError(f"--resume-from ожидает предыдущий --full в {target}")
        args.resume_from = folder
        seg.resume_support(args, names)
    estimate = args.estimate
    if estimate:
        images = sample_images(images)
    mode = "estimate" if estimate else "full"
    out = new_directory(target / datetime.now().strftime(f"%Y-%m-%d-%H%M%S-%f-{mode}"))
    print(f"Seg · {mode} · VAL {len(images)}/{total} · {out}", flush=True)
    groups = batches(names)
    matched = set(names).issuperset(seg.clip_study.METHODS)
    jobs = ["train/" + n for n in names if n in seg.HEADS] + ["val/" + g for g in groups]
    if matched:
        jobs.append("clip")
    aug = source / "cd/training/shared/augmentations"
    size = read_json(aug / "summary.json") if any(n in seg.HEADS for n in names) else {}
    code = [seg, seg.settings, s1, s1.adapters, s1.remote, s1.worker, s1.adapters.gla_clip, s1.visual,
            s1.rns, s1.adapters.yoloe, seg.routes, seg.clip_study, timing]
    files = [Path(m.__file__) for m in code] + [Path(__file__)]
    sources = {p.name: sha256(p) for p in files}
    support_hashes = [sha256(p.expanduser()) if p else None
                      for p in (args.methods_config, args.yoloe_visual_support, args.rns_support)]
    signature = s1.digest([data.metadata["sha256"], size, names, config, sources, timing.Timer.epochs, support_hashes])
    timer = timing.Timer(out, signature, jobs, estimate, size, started)
    fits = {}
    run = run_record("segmentation_" + mode, config)
    run.update(run_id=out.name, schema=seg.routes.SCHEMA, source_sha256=sources, training=fits, test_used=False,
               categories=data.categories, category_to_channel=data.metadata["category_to_channel"],
               dataset_provenance=data.metadata, inference_performed=False, diagnostic_only=estimate,
               methods=names, records=0, resume_from=str(args.resume_from) if args.resume_from else None)
    write_json(out / "run.json", run)
    write_json(out / seg.TRAINING, fits)
    state = "failed"
    try:
        seg.prepare_heads(root, data, out, config, names, args, fits, timer=timer)
        checks, bank, support = seg.frame_checks(data, None, out, config, names, args, fits, targets=images)
        for key, check in checks.items():
            if check["status"] != "resources_checked":
                print(f"{key} · {check.get('reason')}", flush=True)
        selection = config["selection"]
        selection.pop("image_id")
        selection.pop("valid_mask")
        if "maskclip_ft" not in names:
            selection.pop("lposs_ft_run", None)
        selection.update(image_ids=[str(r["image_id"]) for r in images], valid_masks={})
        write_json(out / seg.CONFIG, config)
        run.update(config_sha256=run_record(run["kind"], config)["config_sha256"],
                   input_config=dict(path=str(out / seg.CONFIG), sha256=sha256(out / seg.CONFIG)))
        write_json(out / "run.json", run)
        entries, rows = infer(out, run, data, checks, bank, support, groups, images, total, timer, args.resume_from)
        diagnostic = estimate or not data.metadata.get("leakage_check", {}).get("physical_disjointness_verified")
        table, missing = report(out, entries, rows, names, data, images, diagnostic)
        if matched and not set(missing).intersection(seg.clip_study.METHODS):
            matched_clip(out, run, data, checks, entries, timer, images, total)
        elif matched:
            timer.jobs["clip"].update(status="failed")
        if any(e["status"] != "completed" for e in entries) and not missing:
            raise ValueError("Не все кадры прошли проверку целостности")
        state = "incomplete" if missing else "completed"
        summary = dict(status=state, requested=len(names), completed=len(names) - len(missing), missing=missing,
                       images=len(images), full_val=total, test_used=False, diagnostic_only=diagnostic,
                       timing_sample=estimate, methods=table)
        run.update(records=len(entries), summary=summary)
        write_json(out / REPORT, summary)
        print(f"Seg · {summary['completed']}/{len(names)} · {out / SUMMARY}")
        if diagnostic:
            print("Независимость всех зданий TRAIN не подтверждена." if not estimate else
                  "Сокращённая выборка используется только для оценки времени.")
        if not estimate:
            print(f"{'Метод':27} {'VAL':>5} {'mIoU':>9} {'F1':>9} {'сек.':>10}")
            for item in sorted(table, key=lambda x: -1 if x["miou"] is None else x["miou"], reverse=True):
                scores = ["—" if item[k] is None else f"{item[k]:.5f}" for k in ("miou", "f1")]
                print(f"{item['method']:27} {item['images']:5d} {scores[0]:>9} {scores[1]:>9} "
                      f"{item['seconds']:10.1f}")
        if missing:
            print("Не завершено ·", ", ".join(missing))
        return int(bool(missing))
    except KeyboardInterrupt:
        state = "interrupted"
        raise
    except Exception as exc:
        run["error"] = str(exc)
        raise
    finally:
        result = timer.save("Завершение")
        s1.report._write_csv(out / "2026-12-29-seg-time.csv",
                             [dict(stage=k, **v) for k, v in timer.jobs.items()])
        if result["estimated_full_seconds"] is not None:
            print(f"Прогноз Seg TRAIN/VAL · {result['estimated_full_seconds'] / 3600:.2f} ч")
        print("Замеры ·", out / timing.TIMING, flush=True)
        finish_record(out, run, state, progress_desc="Проверка артефактов Seg")
