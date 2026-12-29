"""Inspect CD artifacts locally, or compare the saved H0 encoder with real-pair MSDZip."""
from __future__ import annotations

import csv
import importlib
from pathlib import Path
import shutil
import sys

from .io import read_json, sha256, write_json

pipeline = importlib.import_module(".2026-12-28_cd_pipeline", __package__)
cd, history, base = pipeline.cd, pipeline.history, pipeline.base
COMPARE = "2026-12-29-msdzip-h0-vs-real"


def h0_checkpoint(shared):
    folder = shared / "msdzip-9x9"
    run = read_json(folder / "run.json")
    config = run["config"]
    result = run["summary"]["results"]["abs"]
    path = folder / result["checkpoint_path"]
    cd.check(run["status"] == "completed_exploratory" and config["protocol"] == base.msd.BLOCK_PROTOCOL
             and config["pair_policy"].startswith("TRAIN same-anchor H0")
             and config["input_sha256"]["parent_run"] == sha256(shared / "pairs/run.json")
             and not config.get("timing_sample") and sha256(path) == result["checkpoint_sha256"],
             f"Нужны исходные веса H0 9×9 для тех же пар · {folder}")
    return path


def audit(root, explicit):
    """No downloads, model loads, cleanup, scoring or changes to the chosen split."""
    source = root / "pipeline_full"
    folder = source / "cd"
    shared = folder / "training/shared"
    smoke_root = folder / cd.gate.DEV
    dev = cd.gate.development(source, writing=True)
    names = cd.methods(full=True)
    total = len(names) + len(cd.LAYER_MAPS) + int("dinomaly2_b" in names)
    print(f"CD · TRAIN/VAL · запусков {len(names)} · карт {total} · без инференса")
    cd.check(source.is_dir(), f"Нет {source}")
    print(f"Свободно {shutil.disk_usage(source).free / 2**30:.1f} ГиБ · {source}")
    cd.gate.storage.check_output(dev)
    errors = []

    def inspect(name, action):
        try:
            action()
            print("OK ·", name)
        except (KeyError, OSError, ValueError, RuntimeError, TypeError, ImportError) as exc:
            print(f"ПРОВЕРИТЬ · {name} · {exc}")
            errors.append(name)

    def inputs():
        index = read_json(shared / base.INPUTS)
        for key in ("targets", "shared/pairs", "shared/augmentations"):
            path = folder / "training" / key / "run.json"
            cd.check(index[key] == sha256(path) and read_json(path)["status"] == "completed", f"Изменён {path}")
        run = read_json(shared / "pairs/run.json")
        cd.check(run["config"]["input_sha256"]["crops"] == sha256(source / "crops/run.json")
                 and run["config"]["input_sha256"]["targets"] == index["targets"], "Другая нарезка или маски")
        print("Пары с аугментациями", read_json(shared / "pairs/summary.json")["rscd_pairs"])

    inspect("Маски и общие аугментации", inputs)
    inspect("DINOv2 для историй", lambda: history.check_features(folder))

    def histories():
        steps = {k: argv for k, _, _, argv in cd.history_steps(folder, cd.gate.parts())}
        selected = history.selected_classifiers(folder)
        argv = ["--area-per-mille", "50", *steps["classifiers"]]
        history.check_models(folder, "classifiers", argv, folder=selected)

    inspect("12 классификаторов · 5%", histories)
    inspect("4 пространственные модели", lambda: history.check_models(folder, "spatial", []))
    legacy = shared / "msdzip-9x9"
    if legacy.exists():
        inspect("MSDZip Synthetic H0 · контроль", lambda: h0_checkpoint(shared))
    else:
        print("Нет исходных весов H0 для отдельного сравнения ·", legacy)
    timing = shared / (base.clock.REPORT + ".json")
    jobs = {}
    if timing.exists():
        inspect("Журнал обучения CD", lambda: jobs.update(read_json(timing)["models"]))
    for method, job in pipeline.TRAINED.items():
        if method not in names:
            continue
        row = jobs.get(job, {})
        if method == "msdzip_abs" and row.get("pair_policy") != base.msd.REAL_PAIR_POLICY:
            print("К обучению · MSDZip ABS 9×9 · реальные пары")
        elif row.get("status") == "completed":
            inspect(job, lambda: pipeline.trained_options(shared, method, False))
        else:
            print("К обучению ·", job, "·", row.get("status", "не запускали"))

    def rscd():
        missing = cd.rscd.prepare(cd.config_sources(root, explicit), cd.REPO, cd.PRIOR, cd.DRIVE, cd.checkpoint)
        cd.check(not missing, f"Нет ресурсов для {sorted(missing)}")

    inspect("Ресурсы RSCD", rscd)
    for name in cd.extensions.WEIGHTS:
        inspect(name, lambda: cd.extensions.verify(cd.extensions.options(root, name)))
    for name in cd.extensions.FITTED:
        if (dev / "training" / name / "run.json").is_file():
            def verify_fit():
                opts = cd.extensions.inference(root, dev, name)
                cd.check(sha256(opts["head_checkpoint"]) == opts["head_sha256"], f"Изменены веса {name}")
            inspect(name + " · полный запуск", verify_fit)
        else:
            print("К подготовке ·", name)
    for name, run in (("Smoke расширений", smoke_root / cd.extensions.SMOKE),
                      ("Общий smoke", smoke_root / base.EPOCH_DIR), ("Полный CD", dev)):
        path = run / "2026-12-28-status.json"
        if not path.is_file():
            print(name, "· нет отчёта")
            continue
        try:
            saved = read_json(path)
            stages = saved["stages"]
            count = saved["crop_pairs"]
        except (OSError, KeyError, TypeError, ValueError) as exc:
            print(f"ПРОВЕРИТЬ · {path} · {exc}")
            errors.append(name)
            continue
        expected = [*cd.ALIGNED_METHODS, "anychange"] if run.name == cd.extensions.SMOKE else names
        done = [m for m in expected if stages.get(m, {}).get("status") == "completed"]
        print(f"{name} · по отчёту {len(done)}/{len(expected)} запусков · {count} пар кропов")
        missing = [m for m in expected if m not in done]
        if missing:
            print("Нет готового результата ·", ", ".join(missing))
        if "msdzip_abs" in done:
            def policy_check():
                config = read_json(run / "configs/2026-12-28-msdzip_abs.local.json")
                checkpoint = Path(config["methods"]["msdzip_abs"]["checkpoint_path"])
                policy = read_json(checkpoint.parent / "run.json")["config"]["pair_policy"]
                cd.check(policy == base.msd.REAL_PAIR_POLICY, f"Другое обучение MSDZip · {policy}")
                cd.check(checkpoint.is_file(), f"Нет весов · {checkpoint}")
            inspect(name + " · MSDZip на реальных парах", policy_check)
        if run.name != cd.extensions.SMOKE:
            for step in ("classifiers-eval", "spatial-eval", "history", "fusion"):
                print(" ", step, stages.get(step, {}).get("status", "нет"))
    if (dev / cd.gate.LOCK).is_file():
        inspect("Зафиксированные входы", lambda: cd.gate.locked(source))
    for label, file in (("Выбор", "selection"), ("Устойчивость", "robust"), ("История", "past")):
        path = dev / "2026-12-29-study" / f"2026-12-29-{file}.json"
        print(label, "·", "есть отчёт" if path.is_file() else "нет отчёта")
    print("Ошибок проверки", len(errors), "· это проверка файлов, доступность GPU проверяет --smoke-epoch")
    return int(bool(errors))


def compare(root, explicit):
    """Keep the original real-pair maps; evaluate just the old H0 checkpoint on the same ROI IDs."""
    source = root / "pipeline_full"
    dev = cd.gate.development(source)
    shared = source / "cd/training/shared"
    method = "msdzip_abs"
    with cd.cache_lock(source / "cd"):
        old = h0_checkpoint(shared)
        real = Path(pipeline.trained_options(shared, method, False)["checkpoint_path"])
        rows = cd.crops_all.crop_rows(source, cd.crops_all.full_selection(source, None))
        targets = shared.parent / "targets"
        driver = cd.choose_python([sys.executable, *cd.workers()],
                                  "import numpy, cv2, PIL, pycocotools.mask, tqdm, facade_change.crop_benchmark")
        control = dev / COMPARE
        summary = {}
        cohort = {r["dataset_crop_id"]: r["split"] for r in rows}
        for tag, folder, weights in (("real", dev, real), ("synthetic_h0", control, old)):
            if folder == control:
                sources = cd.config_sources(root, explicit)
                sources[0][method] = dict(layout="blocks9", checkpoint_path=str(old))
                cd.evaluate(source, rows, driver, cd.gate.parts(), targets, method, sources, output=control)
            result = cd.pair_summary(folder, method, len(rows), False, crops=source / "crops", targets=targets)
            maps = folder / "methods" / method
            run = read_json(maps / "run.json")
            contract = read_json(cd.artifact(maps, run, f"method_contracts/{method}.json", {}))
            cd.check(contract["checkpoint_sha256"] == sha256(weights), f"Другие веса · {maps}")
            with (maps / "cases.csv").open(encoding="utf-8-sig", newline="") as stream:
                cases = list(csv.DictReader(stream))
            cd.check(len(cases) == len(cohort) and {r["dataset_crop_id"]: r["split"] for r in cases} == cohort,
                     f"Разный набор пар · {maps}")
            threshold = read_json(cd.artifact(maps, run, "threshold_selection.json", {}))["methods"][method]["real"]
            cd.check(threshold["selection_split"] == "val" and threshold.get("local_step") == .001,
                     f"Нужна единая сетка калибровки VAL · {maps}")
            metrics = result["overall_by_split"]["val"][0]
            summary[tag] = dict(checkpoint=str(weights), sha256=sha256(weights), threshold=threshold["threshold"],
                                run_sha256=sha256(maps / "run.json"), metrics=metrics)
            print(f"{tag:<16} VAL · F1 {cd._score(metrics['f1'])} · IoU {cd._score(metrics['iou'])}"
                  f" · FPR {cd._score(metrics['fpr'])}")
        path = control / (COMPARE + ".json")
        write_json(path, dict(test_used=False, pairs=len(cohort), results=summary))
        print("Сравнение MSDZip", path)
    return 0
