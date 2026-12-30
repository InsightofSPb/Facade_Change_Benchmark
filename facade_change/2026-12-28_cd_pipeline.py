"""Run the full CD workflow or time a bounded TRAIN/VAL pass on the same inputs."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import importlib
import os
from pathlib import Path
import subprocess
import sys
import time

from . import cd_dino_variants_and_rscd_finetuning as base
from .history_features import cache_lock, digest
from .io import read_json, sha256, write_json

cd, clock = base.cd, base.clock
history = importlib.import_module(".2026-12-28_cd_history", __package__)
TIME_FILE = "2026-12-28-pipeline-time.json"
PAIR_LIMIT, TRACK_LIMIT = 4, 2
SEMANTIC = {"semantic_dino": "dino_linear", "semantic_dino_cnn": "dino_cnn",
            "semantic_dino_lora": "dino_lora"}
TRAINED = {**SEMANTIC, **{m: m for m in (*base.MSD, *base.RSCD)}}


def needs_base(method, stage):
    # A common preparation failure blocks all heads. A worker failure affects only its own map.
    return "failed_models" not in stage or TRAINED[method] in stage["failed_models"]


def trained_options(folder, method, smoke):
    """Use only the checkpoint selected in this queue, never a legacy local head."""
    job = TRAINED[method]
    timing = read_json(folder / (clock.REPORT + ".json"))
    row = timing["models"][job]
    if method in base.MSD and not smoke:
        # A standalone real-pair fit can follow --prepare-only without a DINO/RSCD config.
        options = {}
        cd.msdzip_options(method, options, folder.parents[3], False)
        path = Path(options["checkpoint_path"])
        cd.check(row["status"] == "completed" and row.get("pair_policy") == base.msd.REAL_PAIR_POLICY
                 and row["checkpoint"] == str(path) and row["sha256"] == sha256(path),
                 f"Нужны актуальные веса {method} на реальных парах · {folder}")
        return options
    if method in base.MSD:
        cd.check(row.get("pair_policy") == base.msd.REAL_PAIR_POLICY,
                 f"Smoke требует MSDZip на реальных парах · {folder}")
    config = read_json(folder / base.CONFIG)
    path = Path(row["checkpoint"])
    crop_run = Path(config["data_root"]) / "crops/run.json" if smoke else folder.parents[2] / "crops/run.json"
    cd.check(bool(config.get("smoke_epoch")) == smoke and config.get("coco_background")
             and config["input_sha256"][str(crop_run)] == sha256(crop_run)
             and row["status"] == "completed" and path.parent.parent == folder
             and row["sha256"] == sha256(path), f"Нужны актуальные веса {method} · {folder}")
    worker = config["worker_python"]
    if method in SEMANTIC:
        return dict(training_run=str(path.parent), worker_python=worker)
    if method in base.MSD:
        return dict(checkpoint_path=str(path), layout="blocks9", worker_python=worker)
    return dict(config["paths"], checkpoint_path=str(path), worker_python=worker)


def comparison_sample(rows):
    return [row for part in ("train", "val")
            for row in sorted((r for r in rows if r["split"] == part),
                              key=lambda r: digest(r["dataset_crop_id"]))[:PAIR_LIMIT]]


def forecast(name, folder, wall, result, sampled, full, counts, output):
    """Return two runtime scenarios and their inputs, never a quality prediction."""
    if name == "cd-base":
        return clock.base_epoch_projection(folder, base)
    if name == "dinomaly2_b-fit":
        elapsed = result["epochs"][0]["seconds"]
        epochs = result["full_epochs"]
        # A prefix cannot predict normal prevalence exactly. Give the observed
        # yield and the all-candidates upper scenario, separately from CD scoring.
        used = sum(result["samples"].values())
        totals = result["candidates"]
        expected = sum(n * result["samples"][p] / result["examined"][p] for p, n in totals.items())
        fixed = max(0., wall - elapsed)
        return (fixed + elapsed * epochs * expected / used,
                fixed + elapsed * epochs * sum(totals.values()) / used, dict(candidate_counts=totals, epochs=epochs))
    if name == "anomalydino_train-fit":
        return wall, wall * max(1, 128 / result["samples"]["train"]), dict(bank_limit=128)
    if name == "targets":
        record = read_json(folder / "run.json")
        elapsed = (datetime.fromisoformat(record["finished_utc"]) -
                   datetime.fromisoformat(record["started_utc"])).total_seconds()
        return elapsed, elapsed * sum(full.values()) / (full["train"] + full["val"]), {}
    if name == "classifiers":
        sizes = read_json(folder / "models.json")["timing_counts"]
        return clock.history_epoch_projection(folder, wall, sizes["full"], sizes["sampled"], 100, 15, 12)
    total = counts["all"]["candidates"]
    selected = total
    if name == "spatial":
        info = read_json(folder / "summary.json")
        total_by_split = {p: counts[p]["candidates"] for p in clock.LIMITS}
        size = {p: info[p + "_events"] for p in clock.LIMITS}
        return clock.history_epoch_projection(folder, wall, total_by_split, size, 40, 8, 4)
    if name.endswith("-eval"):
        size = sum(min(clock.LIMITS[p], counts[p]["candidates"]) for p in clock.LIMITS)
        return wall, wall * total / size, dict(sampled_events=size, full_events=total)
    if name in ("labels", "history-scores"):
        return wall, wall * total / selected, {}
    if name in ("prepared", "history", "fusion"):
        chosen = read_json(output / "prepared/run.json")["counts"]["all"]
        events = total / chosen["candidates"]
        observations = counts["all"]["observations"] / chosen["observations"]
        if name == "prepared":
            return wall, wall * observations, {}
        if name == "history":
            return clock.map_projection(folder, wall, events)
        return clock.fusion_projection(folder, wall, events, observations)
    if folder.parent.name == "methods":
        low, high, details = clock.pair_projection(result, name, wall, sampled, full)
        if name == cd.compression.LEARNED and result["case_seconds"][name].get("fit"):
            fit = result["case_seconds"][name]["fit"]
            batch = fit["batch_size"]
            steps = (full["train"] + batch - 1) // batch
            sample_steps = (sampled["train"] + batch - 1) // batch
            # One smoke batch includes CUDA startup. Only the upper scenario repeats this cost.
            epoch = fit["epochs_seconds"][0]
            io = fit["load_seconds"] * (full["train"] / sampled["train"] - 1)
            low += io + epoch * (fit["full_epochs"] - 1)
            high += io + epoch * (fit["full_epochs"] * steps / sample_steps - 1)
            details.update(fit)
        return low, high, details
    return wall, wall, {}


def score_table(folder, name):
    """Keep event AP, spatial F1 and map fusion on separate scales."""
    if name.startswith("classifiers-eval"):
        rows = read_json(folder / "metrics.json")["splits"]
        return [("Классификаторы", split, model, "AP по зданиям", stats["building_weighted_ap"])
                for split, methods in rows.items() for model, stats in methods.items()]
    if name.startswith("spatial-eval"):
        return [("Пространственные", path.stem.split("-")[-1], model, "Бинарный F1", stats["binary"]["primary"]["f1"])
                for path in sorted(folder.glob("metrics-*.json"))
                for model, stats in read_json(path)["methods"].items()]
    if name == "fusion":
        result = read_json(next(folder.glob("*_summary.json")))
        choice = result["selection"]
        return [("Объединение по VAL", r["split"], r["method"] + " / " + r["mode"], "F1", r["f1"])
                for r in result["results"] if r["slice_type"] == "overall"
                and r["method"] == choice["method"] and r["mode"] == choice["mode"]]
    return []


def run(root, args):
    source = root / "pipeline_full"
    shared = source / "cd"
    smoke = args.smoke_epoch
    extension_smoke = getattr(args, "smoke_extensions", False)
    if smoke:
        out = shared / cd.gate.DEV / (cd.extensions.SMOKE if extension_smoke else base.EPOCH_DIR)
    else:
        out = cd.gate.development(source, writing=True)
    names = cd.methods(args.methods, args.exclude_methods, full=True)
    session = cd.crops_all.full_selection(source, None)
    all_rows = cd.crops_all.crop_rows(source, session)
    rows = comparison_sample(all_rows) if smoke else all_rows
    sampled = Counter(r["split"] for r in rows)
    full = Counter(r["split"] for r in all_rows)
    manifest = source / "crops/manifest.json"
    data = cd.canonical.data_module
    counts = data.counts([t for t in data.select_tracks(read_json(manifest)) if t['split'] in cd.gate.parts()])
    print("Замер на одной сокращённой эпохе · без TEST" if smoke else "Полный прогон · TRAIN → VAL")
    print("Парные методы", ", ".join(names))
    print("Пары кропов", dict(sampled), "· все части", dict(full))
    if not args.pairs_only:
        print("Истории · 12 классификаторов · 4 пространственные модели · PREVIOUS / EARLIEST / HISTORY · fusion")
        classifier_dir = out / "classifiers" if smoke else history.selected_classifiers(shared)
        print("Классификаторы · 5% известных пикселей ·", classifier_dir)
    if args.plan_only:
        return 0
    sources = cd.config_sources(root, args.methods_config)
    driver = cd.choose_python([*cd.workers(), sys.executable],
                              "import numpy, cv2, PIL, pycocotools.mask, tqdm, facade_change.crop_benchmark")
    authors = [m for m in names if m in cd.rscd.HEADS]
    if args.setup_rscd and not args.no_training and "rscd_pscd" not in authors:
        authors.append("rscd_pscd")
    if authors:
        cd.rscd.prepare(sources, cd.REPO, cd.PRIOR, cd.DRIVE, cd.checkpoint,
                        setup=args.setup_rscd, methods=authors)
    parts = cd.gate.parts()
    targets = shared / "training/targets"
    training = (shared / base.EPOCH_DIR if smoke else shared) / "training/shared"
    limit = ["--max-pairs-per-split", str(PAIR_LIMIT)] if smoke else []
    stages, results, times, scores = {}, [], {}, []
    pair_seconds = {}
    started = time.monotonic()
    covered = len({r["pair_id"] for r in rows})

    def save():
        failed = [k for k, stage in stages.items() if stage["status"] != "completed"]
        reused = [k for k, s in stages.items() if s["folder"] == "methods/" + k and k not in names]
        summary = dict(smoke_epoch=smoke, elapsed_seconds=time.monotonic() - started,
                       pair_sample=sampled, pair_full=full, history_full=counts, stages=times,
                       incomplete=failed, methods=names + reused,
                       missing_estimates=[k for k, item in times.items() if "forecast_error" in item])
        if smoke:
            for bound in ("low", "high"):
                key = "estimated_seconds_" + bound
                summary["estimated_hours_" + bound] = sum(t[key] for t in times.values() if key in t) / 3600
        else:
            # Do not lose earlier measurements if the retry stops before reaching those methods.
            summary["pair_seconds"] = pair_seconds
        write_json(out / TIME_FILE, summary)
        cd.report(out, stages, results, len(session.selected), covered, len(rows),
                  no_training=args.no_training, epoch=smoke, model_scores=scores)
        return summary

    def step(name, folder, action, requires=()):
        missing = [k for k in requires if stages[k]["status"] != "completed"]
        stage = stages[name] = dict(folder=os.path.relpath(folder, out), status="running", detail="")
        print(f"\n[{len(stages)}] {name}", flush=True)
        start = time.monotonic()
        result = None
        try:
            if missing:
                stage.update(status="blocked", detail="Не завершено · " + ", ".join(missing))
                if "cd-base" in missing and stages["cd-base"].get("failed_models"):
                    stage["detail"] += " · " + TRAINED[name]
                return
            pair = folder.parent.name == "methods" and not smoke
            record = folder / "run.json"
            ready = pair and record.is_file() and read_json(record).get("status") == "completed"
            if pair and not ready and (folder / "request.json").is_file():
                print("Продолжаю · проверяю сохранённые карты пар", flush=True)
            result = action()
            wall = time.monotonic() - start
            entry = times[name] = dict(seconds=wall, folder=stage["folder"])
            stage["timing"] = clock.duration(wall)
            if name in cd.ALIGNED_METHODS or name in {m + "-fit" for m in cd.extensions.FITTED}:
                peak = result.get("peak_gib", result.get("case_seconds", {}).get(name, {}).get("peak_gib"))
                if peak is not None:
                    entry["peak_gib"] = peak
                    stage["timing"] += f" · пик {peak:.2f} GiB"
            if smoke:
                try:
                    # Recompute the base forecast from saved epochs and the current full byte budgets.
                    if name != "cd-base" and name in previous and previous[name]["folder"] == stage["folder"]:
                        entry.update(previous[name])
                        entry["reused_timing"] = True
                    else:
                        low, high, details = forecast(name, folder, wall, result, sampled, full, counts, out)
                        entry.update(estimated_seconds_low=low, estimated_seconds_high=high, details=details)
                    a, b = (clock.duration(entry["estimated_seconds_" + k]) for k in ("low", "high"))
                    stage["timing"] += " · полный ~" + (a if a == b else f"{a}–{b}")
                except (KeyError, OSError, ValueError, ZeroDivisionError, StopIteration, ImportError) as exc:
                    entry["forecast_error"] = str(exc)
                    stage["timing"] += f" · нет прогноза ({exc})"
            scores.extend(score_table(folder, name))
            stage.update(status="completed", detail=result if isinstance(result, str) else "")
            if folder.parent.name == "methods":
                for values in result["overall_by_split"].values():
                    results.extend(values)
                if name in base.MSD:
                    stage["detail"] = cd.block_detail(result["msdzip_blocks"][name])
                if name == "anomalydino_train" and result.get("unavailable_train_pairs"):
                    total = result["selected_by_split"]["train"]
                    missing = result["unavailable_train_pairs"]
                    stage["detail"] = f"TRAIN оценено {total - missing}/{total} · без эталона {missing}"
                if pair:
                    entry["reused_result"] = ready
                    if not ready:
                        pair_seconds[name] = wall
                    message = "Проверен готовый результат" if ready else f"Новых карт {result['computed_maps']}"
                    stage["detail"] = " · ".join(filter(None, (message, stage["detail"])))
        except KeyboardInterrupt:
            stage.update(status="interrupted", detail="Прервано пользователем")
            raise
        except (ValueError, KeyError, OSError, RuntimeError, StopIteration, subprocess.SubprocessError) as exc:
            stage.update(status="failed", detail=str(exc))
            if isinstance(exc, base.IncompleteTraining):
                stage["failed_models"] = exc.models
        finally:
            print(name, stage["status"], stage.get("timing", ""), stage["detail"], flush=True)
            save()

    def compare(method):
        if method == cd.compression.LEARNED and args.no_training:
            saved = out / "methods" / method / "run.json"
            cd.check(saved.is_file() and read_json(saved)["status"] == "completed",
                     "Нет обученной головы DINOv2. Уберите --no-training или исключите dinov2_learned.")
        if method in TRAINED:
            sources[0][method] = trained_options(training, method, smoke)
            saved = out / "methods" / method / "run.json"
            if saved.is_file() and read_json(saved)["status"] == "completed":
                previous = read_json(out / "configs" / f"2026-12-28-{method}.local.json")["methods"][method]
                field = "training_run" if method in SEMANTIC else "checkpoint_path"
                cd.check(previous[field] == sources[0][method][field],
                         f"Карты {method} относятся к другим весам · {saved.parent}")
        return cd.evaluate(source, rows, driver, parts, targets, method, sources, limit, output=out)

    def prepare_targets():
        expected = [r for r in all_rows if r["split"] in parts]
        cd.prepare_cd(source, expected, driver, parts, targets, [])

    with cache_lock(shared):
        if not smoke:
            cd.gate.storage.check_output(out, probe=True)
        out.mkdir(parents=True, exist_ok=True)
        cd.write_settings(out / "2026-12-28-pipeline.json", dict(
            smoke_epoch=smoke, crops=sha256(source / "crops/run.json"), manifest=sha256(manifest),
            limits=clock.LIMITS if smoke else {}, pair_limit=PAIR_LIMIT if smoke else 0,
            track_limit=TRACK_LIMIT if smoke else 0, coco_background=True))
        previous = {}
        if (out / TIME_FILE).exists():
            saved = read_json(out / TIME_FILE)
            if smoke:
                previous = {k: v for k, v in saved["stages"].items()
                            if k not in saved["incomplete"] and "estimated_seconds_high" in v}
            else:
                pair_seconds.update(saved.get("pair_seconds", {
                    k: v["seconds"] for k, v in saved["stages"].items()
                    if k not in saved["incomplete"] and v.get("folder") == "methods/" + k and "seconds" in v}))
        if (not smoke or extension_smoke) and (args.methods or args.exclude_methods):
            for method in cd.methods(["*"], full=True):
                record = out / "methods" / method / "run.json"
                if method in names or not record.is_file() or read_json(record)["status"] != "completed":
                    continue
                saved = cd.pair_summary(out, method, len(rows), False, crops=source / "crops", targets=targets)
                stages[method] = dict(folder="methods/" + method, status="completed", detail="Из предыдущего запуска")
                if extension_smoke:
                    for key in (method + "-fit", method):
                        if key in previous:
                            times[key] = dict(previous[key], reused_timing=True)
                            stages.setdefault(key, dict(folder=previous[key]["folder"], status="completed",
                                                        detail="Из предыдущего запуска"))
                for values in saved["overall_by_split"].values():
                    results.extend(values)
        if not args.no_training and (set(names).intersection(TRAINED) or not args.pairs_only):
            step("cd-base", training, lambda: history.train_base(
                root, args.methods_config, smoke_epoch=smoke, with_mod256="msdzip_mod256" in names))
        if not args.pairs_only:
            steps = {k: (mod, argv) for k, _, mod, argv in cd.history_steps(shared, ("train", "val"))}
            for name in ("features", "labels", "classifiers", "spatial"):
                module, argv = steps[name]
                fit = name in ("classifiers", "spatial")
                if name == "classifiers":
                    argv[3:3] = ["--area-per-mille", "50"]
                if fit and smoke:
                    argv[3:3] = ["--epochs", "1", "--timing-sample"]
                folder = out if fit and smoke else shared
                required = ("labels",) if fit else ("features",) if name == "labels" else ()
                if name == "classifiers" and (classifier_dir / "models.json").is_file():
                    step(name, classifier_dir, lambda: history.check_models(
                        folder, name, argv, inputs=shared, folder=classifier_dir), required)
                elif fit and args.no_training:
                    step(name, folder / name, lambda: history.check_models(folder, name, argv, inputs=shared), required)
                else:
                    step(name, folder / name, lambda: history.history_stage(
                        folder, name, module, argv, args.methods_config, inputs=shared), required)
        step("targets", targets, prepare_targets)
        for name in names:
            required = ["targets", *cd.compression.FUSIONS.get(name, ())]
            if name in cd.extensions.FITTED:
                prepare = name + "-fit"
                step(prepare, out / "training" / name, lambda: cd.extensions.fit(
                    cd, source, out, name, smoke, args.no_training), ("targets",))
                required.append(prepare)
            if name in TRAINED and not args.no_training and needs_base(name, stages["cd-base"]):
                required.append("cd-base")
            step(name, out / "methods" / name, lambda: compare(name), required)
        if not args.pairs_only:
            run_histories(shared, out, driver, args, names, steps, stages, step)
        summary = save()
        cd.print_metrics(out, stages, results)
        for group, part, model, metric, value in cd.sorted_scores(scores):
            print(f"{group} · {part:5} · {model:<30} {metric} {cd._score(value)}")
        print("Время запуска", clock.duration(summary["elapsed_seconds"]))
        if smoke:
            partial = summary["incomplete"] or summary["missing_estimates"]
            label = "Частичный прогноз" if partial else "Прогноз полного прогона"
            print(f"{label} · {summary['estimated_hours_low']:.2f}–{summary['estimated_hours_high']:.2f} ч")
            longest = sorted(((t["estimated_seconds_high"], k) for k, t in times.items()
                              if "estimated_seconds_high" in t), reverse=True)
            for seconds, name in longest[:5]:
                print(f"  {name:<26} до {clock.duration(seconds)} по прогнозу")
            print("Ориентир от готовых кропов, аугментаций и признаков. Влияют ранняя остановка и длина историй.")
            print("Метрики сокращённой эпохи не используем для выбора метода.")
        print("Замеры", out / TIME_FILE, "\nОтчёт", out / "2026-12-28-report.html")
        if summary["incomplete"]:
            print("Не завершено ·", ", ".join(summary["incomplete"]), file=sys.stderr)
        if summary["missing_estimates"]:
            print("Нет прогноза ·", ", ".join(summary["missing_estimates"]), file=sys.stderr)
        if not smoke and (not summary["incomplete"] or stages.get("labels", {}).get("status") == "completed"):
            cd.gate.freeze(source, out, shared, stages, names)
        return int(bool(summary["incomplete"] or summary["missing_estimates"]))


def run_histories(shared, out, driver, args, names, steps, stages, step):
    smoke = args.smoke_epoch

    def execute(name, module, argv, requires, *, folder=None, methods=cd.canonical.METHODS):
        target = out / (folder or name)
        step(folder or name, target, lambda: cd.run_history(
            out, driver, name, module, argv, methods, destination=target), requires)

    module, argv = steps["history-scores"]
    execute("history-scores", module, argv, ("features",))
    for model in ("classifiers", "spatial"):
        name = model + "-eval"
        module, original = steps[name]
        argv = list(original)
        argv[argv.index("--training-run") + 1] = (out / stages[model]["folder"]).resolve()
        if smoke:
            argv[3:3] = ["--timing-sample"]
        execute(name, module, argv, (model,))

    requested = [m for m in cd.canonical.METHODS if m in names]
    if not requested:
        return
    ready = [m for m in requested if stages[m]["status"] == "completed"]
    if not ready:
        print("Нет готовых методов для сравнения карт историй.")
        return
    canonical = {k: (mod, argv) for k, _, mod, argv in cd.history_steps(out, cd.gate.parts(), smoke=smoke, crops=shared.parent / "crops")
                 if k in ("prepared", "history")}
    module, argv = canonical["prepared"]
    if smoke:
        argv[argv.index("--smoke-histories"):] = ["--timing-tracks", str(TRACK_LIMIT)]
    execute("prepared", module, argv, ())
    suffix = "" if tuple(ready) == cd.canonical.METHODS else "-" + digest(ready)[:10]
    module, argv = canonical["history"]
    if smoke:
        argv[argv.index("--pilot-tracks") + 1] = str(TRACK_LIMIT)
    argv[argv.index("--methods-config") + 1] = out / "configs" / f"2026-12-28-history{suffix}.local.json"
    maps = out / ("history" + suffix)
    step("history", maps, lambda: cd.run_history(out, driver, "history", module, argv,
                                                ready, destination=maps), ("prepared",))
    if len(ready) < 2:
        print("Для объединения карт требуется минимум два готовых метода.")
        return
    module, argv = steps["fusion"]
    argv[argv.index("--run") + 1] = maps
    if suffix:
        argv.append("--allow-subset")
    if smoke:
        argv.append("--timing-pilot")
    if args.no_training or "semantic_dino" not in ready:
        argv.append("--fixed-only")
        suffix += "-fixed"
    fusion = out / ("fusion" + suffix)
    step("fusion", fusion, lambda: cd.run_history(out, driver, "fusion", module, argv,
                                                 destination=fusion), ("history",))

