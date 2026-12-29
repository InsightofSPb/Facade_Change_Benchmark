"""One inherited split policy for cd-all and its subprocesses."""
from __future__ import annotations

import importlib
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .io import read_json, sha256, write_json

storage = importlib.import_module(".2026-12-29_results", __package__)
DEV = "2026-12-29-train-val"
LOCK = "2026-12-29-frozen.json"
FUSION = "2026-12-29-fusion.json"
SCOPE = "FACADE_CD_PARTS"
PARENT = "FACADE_CD_FROZEN"


def development(source, *, writing=False):
    local = source / "cd" / DEV
    target = storage.full_root(source) / "cd" / DEV
    if target != local:
        # The two local smoke subdirectories can coexist with a new full run on D.
        if (local / "2026-12-28-pipeline.json").exists():
            if writing or (target / "2026-12-28-pipeline.json").exists():
                raise ValueError(f"Найден прежний полный CD · {local}. Сохраните его отдельно перед запуском в {target}.")
            return local
        if target.resolve() != target:
            raise ValueError(f"Путь CD перенаправлен · {target}")
    return target


def parts():
    # Standalone commands outside cd-all retain their own CLI defaults.
    return tuple(os.environ.get(SCOPE, "train,val,test").split(","))


@contextmanager
def policy(test=False, parent=None):
    old = {key: os.environ.pop(key, None) for key in (SCOPE, PARENT)}
    os.environ[SCOPE] = "test" if test else "train,val"
    if parent:
        os.environ[PARENT] = str(parent)
    try:
        yield
    finally:
        for key, value in old.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value


def prior():
    path = os.environ.get(PARENT)
    return Path(path) if path and parts() == ("test",) else None


def freeze(source, out, shared, stages, names):
    """Pin completed development stages. Incomplete queues cannot open TEST."""
    files = {}

    def add(path):
        files[str(path)] = sha256(path)

    folders = {k: v["folder"] for k, v in stages.items() if v["status"] == "completed"}
    missing = [k for k in stages if k not in folders]
    names = [name for name in names if name in folders]
    for key in ("run.json", "manifest.json"):
        add(source / "crops" / key)
    for name in names:
        folder = out / "methods" / name
        add(out / "configs" / f"2026-12-28-{name}.local.json")
        for file in ("run.json", "threshold_selection.json", "method_contracts/" + name + ".json"):
            add(folder / file)
        for key, fingerprint in read_json(folder / "verified_inputs.json").items():
            if Path(key).suffix in {".pth", ".pt", ".ckpt", ".bin", ".safetensors"}:
                files[key] = fingerprint
    history = {}
    for key, rel in folders.items():
        folder = out / rel
        if key == "history" or key.startswith("history-parts/"):
            add(folder / "run.json")
            add(folder / "thresholds.json")
            history[rel] = read_json(folder / "run.json")["methods"]
            for name in history[rel]:
                add(folder / "method_contracts" / (name + ".json"))
        if key in ("fusion", "fusion-fixed"):
            add(folder / FUSION)
        if key in ("classifiers", "spatial"):
            add(folder / "run.json")
            add(folder / "models.json")
            for pattern in ("*.pt", "*.pth", "*.npz"):
                for file in folder.rglob(pattern):
                    add(file)
    if "features" in folders:
        add(shared / "features/index.json")
        config = shared / "configs/2026-12-28-dinov2.local.json"
        if not config.is_file():
            config = out / "configs/2026-12-28-dinov2.local.json"
        if config.is_file():
            add(config)
    write_json(out / LOCK, dict(parts=list(parts()), methods=names, shared=str(shared),
                                stages=folders, history=history, files=files, incomplete=missing))


def feature_dir(root):
    marker = root / "2026-12-29-features.json"
    if parts() == ("test",) and marker.is_file():
        return Path(read_json(marker)["path"])
    return root / "features"


def locked(source):
    path = development(source) / LOCK
    flags = " --full" if source.name == "pipeline_full" else ""
    hint = f"Сначала workflow benchmark cd-all{flags} на TRAIN/VAL"
    if not path.is_file():
        raise ValueError(f"Нет {path}. {hint}")
    record = read_json(path)
    if record["parts"] != ["train", "val"]:
        raise ValueError(f"Другой протокол · {path}. {hint}")
    if parts() == ("test",) and record.get("incomplete"):
        raise ValueError(f"Не завершено · {', '.join(record['incomplete'])}. {hint}")
    for key, expected in record["files"].items():
        if not Path(key).is_file() or sha256(key) != expected:
            raise ValueError(f"Нет или изменился {key}. {hint}")
    return record, path.parent.with_name("2026-12-29-test-" + sha256(path)[:12])


def holdout(cd, root, args):
    source = root / ("pipeline_full" if args.full else "pipeline_full_tests")
    clean = development(source)
    with cd.cache_lock(source / "cd"):
        plan, out = locked(source)
        shared = Path(plan["shared"])
        names = plan["methods"]
        if args.methods or args.exclude_methods or args.methods_config:
            raise ValueError("--test использует сохранённый состав и настройки VAL. Уберите фильтры.")
        out.mkdir(exist_ok=True)
        cd.write_settings(out / LOCK, plan)
        audit = out / "2026-12-29-access.json"
        access = read_json(audit) if audit.exists() else dict(test_accessed=True, frozen=str(clean / LOCK), runs=[])
        access["runs"].append(dict(utc=datetime.now(timezone.utc).isoformat(), pairs_only=args.pairs_only))
        write_json(audit, access)
        index = read_json(source / "crops" / read_json(source / "crops/summary.json")["index_path"])
        rows = [r for r in index["crops"] if r["split"] == "test"]
        cd.check(rows, "В нарезке нет TEST")
        driver = cd.choose_python([*cd.workers(), sys.executable],
                                  "import numpy, cv2, PIL, pycocotools.mask, tqdm, facade_change.crop_benchmark")
        targets = cd.prepare_cd(source, rows, driver, parts(), out / "targets", [])
        stages, results, scores = {}, [], []
        pipeline = importlib.import_module(".2026-12-28_cd_pipeline", __package__)
        n = len({r["pair_id"] for r in rows})

        def done(name, folder):
            stages[name] = dict(folder=folder, status="completed", detail="TEST · параметры VAL")
            stage = "fusion" if folder.startswith("fusion") else name
            scores.extend(pipeline.score_table(out / folder, stage))
            cd.report(out, stages, results, n, n, len(rows), no_training=True, model_scores=scores)

        for name in names:
            with policy(True, clean / "methods" / name):
                result = cd.evaluate(source, rows, driver, parts(), targets, name, None, output=out)
            results.extend(result["overall_by_split"]["test"])
            done(name, "methods/" + name)
        if not args.pairs_only:
            steps = {k: (mod, argv) for k, _, mod, argv in cd.history_steps(out, parts(), crops=source / "crops")}

            features = out / "features"

            def execute(key, folder, parent=None, methods=(), extra=()):
                module, argv = steps[key]
                argv = [*argv, *extra]
                if "--features" in argv:
                    argv[argv.index("--features") + 1] = features
                if key == "history":
                    argv[argv.index("--methods-config") + 1] = out / "configs" / (Path(folder).name + ".json")
                if key == "fusion":
                    argv[argv.index("--run") + 1] = out / plan["stages"]["history"]
                if key in ("classifiers-eval", "spatial-eval"):
                    argv[argv.index("--training-run") + 1] = (clean / plan["stages"][key.split("-")[0]]).resolve()
                    if "--baselines" in argv:
                        argv.remove("--baselines")
                with policy(True, parent):
                    cd.run_history(out, driver, key, module, argv, methods, destination=out / folder)
                done("history" if key == "history" and not folder.startswith("history-parts/") else folder, folder)

            if plan["history"]:
                execute("prepared", "prepared")
                for folder, methods in plan["history"].items():
                    execute("history", folder, clean / folder, methods)
                fusion = plan["stages"].get("fusion", plan["stages"].get("fusion-fixed"))
                if fusion:
                    state = read_json(clean / fusion / FUSION)
                    extra = ["--allow-subset"] + (["--fixed-only"] if state["fixed"] else [])
                    execute("fusion", fusion, clean / fusion, extra=extra)
            if "features" in plan["stages"]:
                config = "configs/2026-12-28-dinov2.local.json"
                old_index = read_json(shared / "features/index.json")
                expected = {r["track_id"] for r in read_json(source / "crops/manifest.json")["tracks"]
                            if r["split"] == "test" and r["distinct_years"] >= 3}
                cached = {r["track_id"] for r in old_index["sequences"] if r["split"] == "test"}
                if expected and expected <= cached:
                    features = shared / "features"
                    print("Используем существующие признаки только для последовательностей TEST")
                else:
                    file = shared / config if (shared / config).is_file() else clean / config
                    if not file.exists():
                        raise ValueError(f"Нет {file} · workflow benchmark cd-all --full --methods dinov2")
                    cd.write_settings(out / config, read_json(file))
                    execute("features", "features")
                cd.write_settings(out / "2026-12-29-features.json", dict(path=str(features)))
                for key in ("history-scores", "labels", "classifiers-eval", "spatial-eval"):
                    if key in plan["stages"]:
                        execute(key, key)
        cd.print_metrics(out, stages, results)
        print("Отдельный отчёт TEST", out / "2026-12-28-report.html")
    return 0
