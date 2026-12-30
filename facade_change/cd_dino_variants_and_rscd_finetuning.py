"""Train the base models sequentially on the reviewed full export."""
from __future__ import annotations

import argparse
import importlib
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .history_features import cache_lock
from .io import finish_record, load_rgb, new_directory, read_json, run_record, sha256, write_json

cd = importlib.import_module(".2026-12-28_cd_all", __package__)
clock = importlib.import_module(".2026-12-28_training_time", __package__)
msd = importlib.import_module(".2026-10-04_msdzip_h0", __package__)
H0 = cd.REPO / "configs/2026-12-28_msdzip_h0.json"
EPOCH_DIR = "2026-12-28-smoke-epoch"
CONFIG = "2026-12-28-config.json"
INPUTS = "2026-12-28-inputs.json"
DINO = {"dino_linear": ("linear", 0), "dino_cnn": ("cnn", 0), "dino_lora": ("linear", 8)}
RSCD = {"rscd_facade": False, "rscd_facade_finetuned": True}
REPS = ("abs", "mod256")
MSD = tuple("msdzip_" + rep for rep in REPS)
JOBS = {
    **{m: dict(epochs=5, metric="val_bpb", unit="байт", peer=MSD[0]) for m in MSD},
    **{m: dict(epochs=20, metric="val_miou", unit="кропов") for m in DINO},
    **{m: dict(epochs=10, metric="val_f1", unit="пар", peer="rscd_facade") for m in RSCD},
}
DEFAULT_JOBS = {name: job for name, job in JOBS.items() if name not in cd.OPT_IN}
BATCH = 4
TRAIN_BYTES, VAL_BYTES = 10_000_000, 1_000_000


class IncompleteTraining(RuntimeError):
    """Preparation succeeded. Only the listed model jobs are unavailable."""

    def __init__(self, models):
        self.models = models
        super().__init__("Не завершено обучение · " + ", ".join(models))


def prepare_pairs(crops, targets, out, policy):
    """Freeze real pairs for both models. Retain the legacy H0 field for old readers."""
    import numpy as np
    from tqdm import tqdm

    from .augmentations import training_variants, transform_training_crop
    from .crop_benchmark import ExportCrops

    data = ExportCrops(crops, targets, ("train", "val"), 0)
    out = new_directory(out)
    (out / "samples").mkdir()
    write_json(out / "split.json", data.split)
    write_json(out / "config.json", policy)
    inputs = dict(crops=sha256(crops / "run.json"), targets=sha256(targets / "run.json"),
                  config=sha256(out / "config.json"))
    run = run_record("shared_cd_augmentations", dict(input_sha256=inputs, policy=policy))
    cases = []
    usable = dict(train=0, val=0)
    for case in tqdm(data.cases, desc="Общие пары MSDZip и RSCD", unit="пар"):
        key, part = case["parent_dataset_crop_id"], case["split"]
        row = data.pairs[key]
        before, after, support, target, _ = data.inputs(case)
        recipes = [None]
        if part == "train":
            recipes += training_variants(policy, row["source_image_sha256"]["reference"],
                                         *row["bbox_canvas_xyxy"][:2])
        for variant, recipe in enumerate(recipes):
            if recipe is None:
                a, b, visible, labels = before, after, support, target
                extra = {}
            else:
                a, h0, b, visible, labels = transform_training_crop(before, support, target, recipe, later=after)
                extra = dict(h0=h0)
            path = f"samples/{len(cases):06d}.npz"
            np.savez_compressed(out / path, before=a, after=b, support=visible, target=labels, **extra)
            usable[part] += int(np.any(labels != 255))
            cases.append(dict(base_id=key, case_id=f"{key}/{variant}", split=part, building_id=case["building_id"],
                              variant=variant, recipe=recipe, path=path,
                              scenario_id=recipe["scenario"]["id"] if recipe else "clean"))
    data.fp.verify()
    write_json(out / "index.json", dict(cases=cases, split=data.split))
    write_json(out / "summary.json", dict(case_count=len(cases), index_path="index.json",
                                          rscd_pairs=usable, original_coverage=data.coverage))
    finish_record(out, run, "completed")


def prepare(base, folder, driver):
    """Share the reviewed labels and freeze TRAIN views once for all seven jobs."""
    from .augmentations import training_policy
    from .segmentation.data import PreparedData
    from .segmentation.prepared import PreparedAugmentations, prepare_augmentations

    crops = base / "crops"
    rows = cd.crops_all.crop_rows(base, cd.crops_all.full_selection(base, None))
    parts = ["train", "val"]
    rows = [r for r in rows if r["split"] in parts]
    targets = folder.parent / "targets"
    pairs, aug = folder / "pairs", folder / "augmentations"
    snapshots = {str(p.relative_to(folder.parent)): p / "run.json" for p in (pairs, aug, targets)}
    manifest = folder / INPUTS
    if manifest.is_file():
        # A published set must be reused intact, even if a directory went missing.
        saved = read_json(manifest)
        for key, path in snapshots.items():
            cd.check(path.is_file() and sha256(path) == saved.get(key)
                     and read_json(path).get("status") == "completed",
                     f"Подготовленные данные отсутствуют или изменились · {path}")
        print("Используем сохранённые маски, пары и аугментации TRAIN/VAL.", flush=True)
    cd.prepare_cd(base, rows, driver, parts, targets, [])
    data = PreparedData(crops, coco_background=True)
    policy = training_policy(read_json(H0)["scenarios"])
    # Publish only complete exports. Failed preparations leave the original data intact.
    with tempfile.TemporaryDirectory(dir=folder, prefix=".2026-12-28-") as temp:
        if not pairs.exists():
            staged = Path(temp) / pairs.name
            prepare_pairs(crops, targets, staged, policy)
            staged.rename(pairs)
        record = read_json(pairs / "run.json")
        inputs = record["config"]["input_sha256"]
        cd.check(record.get("status") == "completed" and record["config"]["policy"] == policy
                 and inputs["crops"] == sha256(crops / "run.json")
                 and inputs["targets"] == sha256(targets / "run.json"),
                 f"Изменились входы или аугментации · {pairs}")
        counts = read_json(cd.artifact(pairs, record, "summary.json", {}))["rscd_pairs"]
        if not aug.exists():
            staged = Path(temp) / aug.name
            summary = prepare_augmentations(data, staged, shared=policy)
            write_json(staged / "summary.json", dict(summary, out=str(aug)))
            record = read_json(staged / "run.json")
            record["artifact_sha256"]["summary.json"] = sha256(staged / "summary.json")
            write_json(staged / "run.json", record)
            staged.rename(aug)
    prepared = PreparedAugmentations(aug, data)
    cd.check(prepared.config["policy"].get("shared") == policy, f"Другие аугментации DINOv2 · {aug}")
    cd.write_settings(manifest, {key: sha256(path) for key, path in snapshots.items()})
    stats = read_json(aug / "summary.json")
    print(f"DINOv2 · TRAIN {stats['train_originals']} исходных + {stats['train_augmented']} с аугментациями "
          f"· VAL {stats['val_originals']} исходных", flush=True)
    print("RSCD · пары с разметкой", counts, flush=True)
    return counts, data, prepared


def forecast(timer, options, counts, data, prepared):
    """Use actual batch shapes, then substitute measured epoch times as they arrive."""
    import torch

    from .methods.rscd import build_rscd
    from .segmentation.model import load_model
    from .segmentation.train import train_evaluation_epochs

    device = torch.device(timer.device)
    pending = {name for name, row in timer.rows.items()
               if row["status"] == "pending" and not row["history"] and "probe_epoch_seconds" not in row}
    if not pending:
        return
    print("Короткий замер GPU на синтетических батчах без обновления весов.", flush=True)
    torch.manual_seed(42)
    if pending.intersection(MSD):
        model = msd._new_model(msd._model_args(32, 32, 256, 4096, 16), device)
        tokens = torch.randint(256, (16, 32, 32), device=device)
        with msd._numerics(device):
            estimate = clock.measure(device, model, lambda m: msd.blocks.predict_groups(m, tokens),
                                     math.ceil(TRAIN_BYTES / 512), math.ceil(VAL_BYTES / 512))
        del model
        for name in pending.intersection(MSD):
            timer.rows[name]["probe_epoch_seconds"] = estimate

    def semantic(model):
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            return model(rgb)

    num_train = sum(r["split"] == "train" and r["valid_pixels"] > 0 for r in prepared.records)
    stats = read_json(prepared.path / "summary.json")
    cd.check(num_train and stats["val_originals"], "Нет размеченных кропов TRAIN или снимков VAL.")
    for name, (head, rank) in DINO.items():
        if name not in pending:
            continue
        model, _ = load_model(options["dino_root"], options["dino_checkpoint"], len(data.categories),
                              device, head=head, lora_rank=rank)
        rgb = torch.rand(BATCH, 3, data.crop_size, data.crop_size, device=device)
        epochs = JOBS[name]["epochs"]
        extra = len(train_evaluation_epochs(epochs, .2)) * stats["train_originals"] / epochs
        timer.rows[name]["probe_epoch_seconds"] = clock.measure(
            device, model, semantic, math.ceil(num_train / BATCH), math.ceil((stats["val_originals"] + extra) / BATCH))
        del model
    if pending.intersection(RSCD):
        wrapped, _, _ = build_rscd(options)
        model = wrapped.module.to(device)
        model.upsample.size = (224, 224)
        pair = torch.rand(2, BATCH, 3, 224, 224, device=device)
        steps = [math.ceil(counts[s] / BATCH) for s in ("train", "val")]
        estimate = clock.measure(device, model, lambda m: m(*pair), *steps)
        for name in pending.intersection(RSCD):
            timer.rows[name]["probe_epoch_seconds"] = estimate
    print("Первый прогноз учитывает проходы сети. Чтение данных, оптимизатор и отчёты добавят время.")


def inference_speed(crops, checkpoint, rep, device):
    """Warm up once, then measure up to three real TRAIN pairs without reading TEST."""
    import torch

    from .crop_benchmark import _mask, crop_files

    parent = read_json(crops / "run.json")
    index = read_json(crops / read_json(crops / "summary.json")["index_path"])
    rows = sorted((r for r in index["crops"] if r["split"] == "train"), key=lambda r: r["dataset_crop_id"])
    scorer = msd.MSDZipScorer(checkpoint, device=device, representation=rep, layout="blocks9")
    elapsed, ids = 0., []
    for row in rows[:3]:
        files = {k: cd.artifact(crops, parent, v, {}) for k, v in crop_files(row, parent).items()}
        before, _ = load_rgb(files["reference_rgb"])
        after, _ = load_rgb(files["source_rgb"])
        support = (_mask(files["reference_support"], before.shape[:2])
                   & _mask(files["source_support"], before.shape[:2]))
        if not ids:
            scorer(before, after, support)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        scorer(before, after, support)
        torch.cuda.synchronize(device)
        elapsed += time.perf_counter() - start
        ids.append(row["dataset_crop_id"])
    print(f"MSDZip 9×9 {rep} · {elapsed / len(ids):.3f} с/пару на {len(ids)} парах TRAIN без чтения файлов.")
    return dict(inference_seconds_per_pair=elapsed / len(ids), inference_train_ids=ids)


def run_msd(crops, folder, timer, config, rep):
    pairs = crops.parent / "cd/training/shared/pairs"
    train_bytes, val_bytes = config["msdzip_bytes"]
    resample_train = config.get("msdzip_resample_train", False)
    name = "msdzip_" + rep
    out = folder / cd.MSD_REAL[rep]
    row = timer.rows[name]
    if row.get("pair_policy") != msd.REAL_PAIR_POLICY and (row.get("checkpoint") or row["history"]):
        # Keep the synthetic run's own weights, history and timing for comparison.
        timer.data.setdefault("previous_msdzip", {})[name] = row
        print("Прежний запуск сохранён ·", folder / "msdzip-9x9", flush=True)
        timer.rows[name] = row = dict(model=name, status="pending", history=[], **timer.jobs[name])
    if row.get("pair_policy") != msd.REAL_PAIR_POLICY:
        row["pair_policy"] = msd.REAL_PAIR_POLICY
        timer.save()
    record = read_json(out / "run.json") if out.is_dir() else {}
    if record.get("status") == "completed_exploratory":
        summary = record["summary"]
        params = record["config"]
        sampling = read_json(cd.artifact(out, record, "2026-10-04_sampling.json", {}))
        cd.check(summary["input_sha256"]["parent_run"] == sha256(pairs / "run.json")
                 and params["epochs"] == timer.jobs[name]["epochs"] and params["seed"] == 42
                 and params["representations"] == [rep] and params["pair_policy"] == msd.REAL_PAIR_POLICY
                 and sampling.get("train_draws", 1) == (params["epochs"] if resample_train else 1)
                 and sampling["requested_bytes"] == {"train": train_bytes, "val": val_bytes}
                 and summary["protocol"] == msd.BLOCK_PROTOCOL, f"Другое обучение MSDZip · {out}")
    else:
        def update(rep, history, size):
            timer.epoch("msdzip_" + rep, history, size)

        summary = msd.train_msdzip_h0(
            pairs, out, representations=[rep], layout="blocks9", device=timer.device,
            epochs=timer.jobs[name]["epochs"], max_train_bytes=train_bytes, max_val_bytes=val_bytes,
            timing_sample=config.get("smoke_epoch", False), resample_train=resample_train,
            resume=bool(record), checkpoint_every_steps=record.get("config", {}).get("checkpoint_every_steps", 1000),
            on_epoch=update)
    result = summary["results"][rep]
    checkpoint = out / result["checkpoint_path"]
    cd.check(sha256(checkpoint) == result["checkpoint_sha256"], f"Изменены веса · {checkpoint}")
    if len(row["history"]) != len(result["history"]):
        timer.epoch(name, result["history"], summary["sampled_bytes"]["train"])
    if "inference_seconds_per_pair" not in row:
        row.update(inference_speed(crops, checkpoint, rep, timer.device))
    row.update(status="completed", best_epoch=result["best_epoch"], best_value=result["best_val_bpb"],
               checkpoint=str(checkpoint), sha256=result["checkpoint_sha256"])
    timer.save()
    print(f"{name} · лучшая эпоха {row['best_epoch']} · VAL {row['best_value']:.5f} бит/байт · {checkpoint}")


def run_network(name, crops, folder, timer, options):
    shared = crops.parent / "cd/training/shared"
    out = folder / name
    record = read_json(out / "run.json") if out.is_dir() else {}
    smoke = read_json(folder / CONFIG).get("smoke_epoch", False)
    expected_status = "completed_smoke" if smoke and name in DINO else "completed_exploratory"
    if record.get("status") != expected_status:
        def update(history, size):
            timer.epoch(name, history, size)

        args = dict(device=timer.device, epochs=timer.jobs[name]["epochs"], batch_size=BATCH, seed=42,
                    on_epoch=update, timing_sample=smoke)
        if name in DINO:
            from .segmentation.train import train

            head, rank = DINO[name]
            train(crops, out, augmentations=shared / "augmentations", head=head, lora_rank=rank, coco_background=True,
                  source_root=options["dino_root"], checkpoint=options["dino_checkpoint"], resume=True, **args)
        else:
            rscd = importlib.import_module(".2026-12-28_rscd_training", __package__)
            rscd.train(crops, shared / "pairs", out, options, transfer=RSCD[name], **args)
        record = read_json(out / "run.json")
    summary = read_json(cd.artifact(out, record, "summary.json", {}))
    checkpoint = cd.artifact(out, record, "best.pth", {})
    cd.check(record["status"] == expected_status and summary["test_evaluated"] is False,
             f"Обучение не завершилось · {name}")
    row = timer.rows[name]
    if len(row["history"]) != timer.jobs[name]["epochs"]:
        history = read_json(cd.artifact(out, record, "history.json", {}))
        timer.epoch(name, history, summary["training_samples_per_epoch" if name in DINO else "train_pairs"])
    row.update(status="completed", best_epoch=summary["best_epoch"], best_value=summary["best_" + row["metric"]],
               checkpoint=str(checkpoint), sha256=record["artifact_sha256"]["best.pth"])
    timer.save()


def worker(folder, stage, device=None):
    """One fresh interpreter per stage releases CUDA state before the next job."""
    base = folder.parents[2]
    if stage == "prepare-only":
        balance = importlib.import_module(".2026-12-28_class_balance", __package__)
        prepare(base, folder, sys.executable)
        balance.report(base, *balance.collect(base))
        print("Данные и статистика готовы. Для обучения запустите workflow train cd-base.", flush=True)
        return

    import torch

    from .segmentation.train import gpu_preflight

    if stage == "msdzip-only":
        config = read_json(folder / CONFIG) if (folder / CONFIG).is_file() else dict(
            device=device, jobs={MSD[0]: JOBS[MSD[0]]}, msdzip_bytes=[TRAIN_BYTES, VAL_BYTES],
            msdzip_resample_train=True, coco_background=True)
        cd.check(config.get("coco_background") and config["device"] == device and not config.get("smoke_epoch"),
                 "Нужны полная очередь с масками COCO и то же устройство.")
        hashes = read_json(folder / INPUTS)
        pairs = folder / "pairs"
        targets = folder.parent / "targets"
        inputs = read_json(pairs / "run.json")["config"]["input_sha256"]
        target_index = cd.artifact(targets, read_json(targets / "run.json"), "index.json", {})
        cd.check(read_json(target_index)["contract"].get("coco_background") is True
                 and hashes["shared/pairs"] == sha256(pairs / "run.json")
                 and hashes["targets"] == inputs["targets"] == sha256(targets / "run.json")
                 and inputs["crops"] == sha256(base / "crops/run.json")
                 and read_json(pairs / "split.json") == read_json(base / "crops/split.json"),
                 "Изменились готовые пары, маски или разбивка TRAIN/VAL.")
        timer = clock.Timing(folder, config["jobs"], device)
        timer.data["gpu"] = gpu_preflight(device)["name"]
        run_msd(base / "crops", folder, timer, config, "abs")
        return

    config = read_json(folder / CONFIG)
    for path, digest in config["input_sha256"].items():
        cd.check(sha256(path) == digest, f"Изменён вход во время обучения · {path}")
    base = Path(config.get("data_root", base))
    timer = clock.Timing(folder, config["jobs"], config["device"])
    options = config["paths"]
    if stage == "prepare":
        timer.data["gpu"] = gpu_preflight(timer.device)["name"]
        counts, data, prepared = prepare(base, base / "cd/training/shared", sys.executable)
        if not config.get("smoke_epoch"):
            try:
                forecast(timer, options, counts, data, prepared)
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                print(f"Прогноз до обучения недоступен · {error}", flush=True)
        timer.show()
        return
    torch.cuda.set_device(timer.device)
    if stage == "msdzip":
        for rep in REPS:
            if "msdzip_" + rep in timer.jobs:
                run_msd(base / "crops", folder, timer, config, rep)
    else:
        run_network(stage, base / "crops", folder, timer, options)


def replace_old_labels(root, folder):
    """Under the queue lock, remove only the legacy seven-job outputs for these crops."""
    config_path = folder / CONFIG
    if not config_path.exists():
        return
    config = read_json(config_path)
    if config.get("coco_background") is True:
        return
    crops = root / "pipeline_full/crops"
    targets = folder.parent / "targets"
    cd.check(folder.resolve() == root / "pipeline_full/cd/training/shared"
             and config.get("jobs") == JOBS and "coco_background" not in config
             and config.get("input_sha256", {}).get(str(crops / "run.json")) == sha256(crops / "run.json"),
             f"Не удалось подтвердить старый запуск для этой нарезки · {folder}")
    inputs = folder / INPUTS
    directories = [folder / name for name in ("pairs", "augmentations", "msdzip-9x9", *DINO, *RSCD)]
    reports = [folder / (clock.REPORT + ext) for ext in (".json", ".csv", ".html")]
    if targets.exists():
        run = read_json(targets / "run.json")
        index = read_json(cd.artifact(targets, run, "index.json", {}))
        cd.check(run.get("kind") == "crop_annotation_targets" and run.get("status") == "completed"
                 and not index["contract"].get("coco_background")
                 and index["crop_index_sha256"] == sha256(crops / read_json(crops / "summary.json")["index_path"])
                 and (not inputs.exists() or read_json(inputs)["targets"] == sha256(targets / "run.json")),
                 f"Не удалось подтвердить старые маски CD · {targets}")
    directories.append(targets)
    files = [*reports, inputs, config_path]
    cd.check(all(not path.is_symlink() and (not path.exists() or path.is_dir()) for path in directories)
             and all(not path.is_symlink() and (not path.exists() or path.is_file()) for path in files),
             "Неожиданный тип файла или ссылка в результатах обучения. Удаление отменено.")
    for path in directories:
        if path.exists():
            shutil.rmtree(path)
    for path in files:
        path.unlink(missing_ok=True)
    print("Старые маски CD и результаты очереди удалены. Нарезка сохранена.", flush=True)


def launch(root, folder, options, driver, device, smoke_epoch=False, *, jobs=DEFAULT_JOBS, defer_dino=False):
    if smoke_epoch:
        jobs = {k: dict(v, epochs=1) for k, v in jobs.items()}
    crops = root / "pipeline_full/crops"
    paths = {k: options[k] for k in ("checkpoint_path", "dino_checkpoint", "source_root", "py_utils_root", "dino_root")}
    files = [crops / p for p in ("run.json", "dataset.json", "split.json", "manifest.json")]
    files += [H0, Path(paths["checkpoint_path"]), Path(paths["dino_checkpoint"])]
    config = dict(device=device, jobs=jobs, batch_size=BATCH, seed=42, paths=paths, worker_python=driver,
                  dino={k: list(v) for k, v in DINO.items()}, rscd_transfer=RSCD,
                  msdzip_bytes=[TRAIN_BYTES, VAL_BYTES], coco_background=True,
                  input_sha256={str(p): sha256(p) for p in files})
    if smoke_epoch:
        config.update(smoke_epoch=True, data_root=str(crops.parent), msdzip_bytes=[100_000, 10_000],
                      crop_limits=clock.LIMITS)
    else:
        config["msdzip_resample_train"] = True
    cd.write_settings(folder / CONFIG, config)
    print("Python для обучения", driver, "\nРезультаты", folder, flush=True)
    # Deferral changes only the schedule. The same config and checkpoints serve both runs.
    timer = clock.Timing(folder, jobs, device)
    for name in jobs:
        row = timer.rows[name]
        if row["status"] == "failed" or (name in DINO and row["status"] in {"pending", "deferred"}):
            row["status"] = "deferred" if defer_dino and name in DINO else "pending"
    timer.save()
    active = [name for name in jobs if not defer_dino or name not in DINO]
    failures = []
    for stage in ("prepare", "msdzip", *(m for m in active if m not in MSD)):
        timer = clock.Timing(folder, jobs, device)
        names = [m for m in MSD if m in jobs] if stage == "msdzip" else [stage]
        started = time.monotonic()
        if stage != "prepare":
            label = "1–2" if len(names) == 2 else str(active.index(names[0]) + 1)
            print(f"\n[{label}/{len(active)}] {', '.join(names)}", flush=True)
        else:
            print("Проверка TRAIN и VAL" if (folder / INPUTS).is_file() else "Подготовка TRAIN и VAL", flush=True)
        try:
            if stage != "prepare" and all(
                    timer.rows[m]["status"] == "completed"
                    and (m not in MSD or timer.rows[m].get("pair_policy") == msd.REAL_PAIR_POLICY) for m in names):
                for name in names:
                    row = timer.rows[name]
                    path = Path(row["checkpoint"])
                    record = read_json(path.parent / "run.json")
                    status = "completed_smoke" if smoke_epoch and name in DINO else "completed_exploratory"
                    cd.check(record.get("status") == status and
                             record["artifact_sha256"][path.name] == row["sha256"] == sha256(path),
                             f"Изменены веса или статус обучения · {name}")
                print("Уже обучено, веса проверены.", flush=True)
                continue
            subprocess.run([driver, "-s", "-B", "-u", "-m", __spec__.name, "--worker", str(folder), stage],
                           cwd=cd.REPO, check=True)
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
            if stage == "prepare":
                raise
            if isinstance(error, subprocess.CalledProcessError) and error.returncode in (-2, 130):
                raise KeyboardInterrupt from error
            timer = clock.Timing(folder, jobs, device)
            for name in names:
                timer.rows[name].update(status="failed", error=str(error))
                failures.append(name)
            timer.save()
            print(f"{stage} · ошибка · {error} · продолжаю остальные модели", flush=True)
        finally:
            timer = clock.Timing(folder, jobs, device)
            for name in names:
                if name in timer.rows and timer.rows[name]["status"] == "completed":
                    timer.rows[name].pop("error", None)
            walls = timer.data.setdefault("wall_seconds", {})
            walls[stage] = walls.get(stage, 0.) + time.monotonic() - started
            timer.save()
    timer.show()
    if failures:
        raise IncompleteTraining(failures)
    print(f"Готово в выбранной очереди · {len(active)}. Время запусков с подготовкой",
          clock.duration(sum(timer.data["wall_seconds"].values())))
    if defer_dino:
        print("Для продолжения с Semantic DINOv2 запустите workflow train cd-base.")
    print("Отчёт", timer.path.with_suffix(".html"), "\nСкорость", timer.path.with_suffix(".csv"))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, default=Path.home() / "Facade_Change_Benchmark")
    cli.add_argument("--device", default="cuda:0", help="CUDA device, e.g. cuda:0")
    cli.add_argument("--methods-config", type=Path)
    cli.add_argument("--msdzip-only", action="store_true",
                     help="Только MSDZip ABS 9×9 на готовых реальных парах и стабильных пикселях COCO")
    cli.add_argument("--with-mod256", action="store_true", help="Дополнительно обучить MSDZip MOD256 в новой очереди")
    cli.add_argument("--defer-dino", action="store_true", help="Оставить Semantic DINOv2 на следующий запуск")
    cli.add_argument("--replace-old-labels", action="store_true",
                     help="Remove this queue's legacy targets and training outputs once, preserving current runs")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true", help="Print the queue without loading data or weights")
    mode.add_argument("--smoke-epoch", action="store_true", help="Одна эпоха в отдельном каталоге")
    mode.add_argument("--prepare-only", action="store_true",
                      help="Сохранить данные TRAIN/VAL, вывести баланс классов и остановиться до обучения")
    args = cli.parse_args(argv)
    if args.msdzip_only and (args.with_mod256 or args.defer_dino or args.replace_old_labels
                             or args.smoke_epoch or args.prepare_only):
        cli.error("--msdzip-only использует только готовые пары и обучает только ABS")
    if args.defer_dino and (args.prepare_only or args.smoke_epoch):
        cli.error("--defer-dino применяется только к очереди обучения")
    if args.smoke_epoch and args.replace_old_labels:
        cli.error("--smoke-epoch использует готовые данные без удаления")
    if not args.device.startswith("cuda:") or not args.device[5:].isdigit():
        cli.error("Обучение требует GPU, например --device cuda:0")
    root = args.root.expanduser().resolve()
    if args.msdzip_only:
        print(f"MSDZip ABS 9×9 · {args.device} · реальные пары RSCD · TRAIN с аугментациями · "
              "VAL без аугментаций · потери только по стабильным пикселям COCO", flush=True)
        if args.plan_only:
            return 0
        with cache_lock(root / "pipeline_full/cd/training/shared") as folder:
            cd.check((folder / INPUTS).is_file(), "Сначала выполните workflow train cd-base --prepare-only")
            saved = read_json(folder / CONFIG) if (folder / CONFIG).is_file() else {}
            driver = cd.choose_python([saved.get("worker_python"), sys.executable, *cd.workers()],
                                      "import torch, numpy, PIL, tqdm, facade_change.crop_benchmark")
            subprocess.run([driver, "-s", "-B", "-u", "-m", __spec__.name,
                            "--worker", str(folder), "msdzip-only", args.device], cwd=cd.REPO, check=True)
        return 0
    jobs = JOBS if args.with_mod256 else DEFAULT_JOBS
    if args.prepare_only:
        print("Подготовка TRAIN и VAL и расчёт баланса классов без обучения")
    else:
        print(f"Очередь · {args.device} · один запуск на модель · TRAIN → VAL")
        active = [name for name in jobs if not args.defer_dino or name not in DINO]
        for i, name in enumerate(active, 1):
            spec = jobs[name]
            print(f"[{i}/{len(active)}] {name:24} {1 if args.smoke_epoch else spec['epochs']:2} эпох · {spec['metric']}")
    if args.smoke_epoch:
        print("Замер · до 64 оригиналов TRAIN с аугментациями и 32 оригиналов VAL · MSDZip 100 000 / 10 000 байт")
    elif not args.prepare_only:
        print(f"MSDZip · до {TRAIN_BYTES:,} новых позиций TRAIN за эпоху · до {VAL_BYTES:,} фиксированных на VAL")
    print("TRAIN · оригинал и две фиксированные аугментации · seed 42. VAL · только оригиналы.")
    print("COCO · на валидной области отсутствие полигонов означает отсутствие всех целевых классов.")
    if args.plan_only:
        return 0
    sources = cd.config_sources(root, args.methods_config)
    probe = "import cv2, pycocotools.mask, torch, tqdm, PIL, facade_change.crop_benchmark"
    if args.prepare_only:
        opt = sources[0].get("rscd_pscd", {})
    else:
        missing = cd.rscd.prepare(sources, cd.REPO, cd.PRIOR, cd.DRIVE, cd.checkpoint, methods=["rscd_pscd"])
        cd.check(not missing, "Не найдены локальные файлы RSCD PSCD или DINOv2. Проверьте --methods-config.")
        opt = sources[0]["rscd_pscd"]
        probe += ("; from facade_change.methods.rscd import _local_imports; "
                  f"_local_imports({opt['source_root']!r}, {opt['py_utils_root']!r}); "
                  f"torch.cuda.set_device({args.device!r})")
    driver = cd.choose_python([opt.get("worker_python"), *cd.workers(), sys.executable], probe)
    with cache_lock(root / "pipeline_full/cd/training/shared") as folder:
        if args.smoke_epoch:
            cd.check((folder / INPUTS).is_file(), "Сначала завершите workflow train cd-base --prepare-only")
            folder = folder.parents[1] / EPOCH_DIR / "training/shared"
            folder.mkdir(parents=True, exist_ok=True)
        if args.replace_old_labels:
            replace_old_labels(root, folder)
        if (folder / CONFIG).is_file():
            saved = read_json(folder / CONFIG)
            cd.check(saved.get("coco_background") is True,
                     "Обнаружена старая разметка CD. Для замены результатов укажите --replace-old-labels.")
            if not args.prepare_only and "msdzip_mod256" in saved["jobs"] and not args.with_mod256:
                # Preserve old completed seven-model runs without starting an unwanted fit.
                report = folder / (clock.REPORT + ".json")
                cd.check(report.is_file() and read_json(report)["models"]["msdzip_mod256"]["status"] == "completed",
                         "У сохранённой очереди остался MOD256. Для продолжения укажите --with-mod256.")
                jobs = JOBS
        else:
            cd.check(not any((folder / m).exists() for m in (*DINO, *RSCD, "msdzip-9x9")),
                     f"Есть результаты без конфигурации очереди · {folder}")
        if args.prepare_only:
            if driver == sys.executable:
                worker(folder, "prepare-only")
            else:
                subprocess.run([driver, "-s", "-B", "-u", "-m", __spec__.name,
                                "--worker", str(folder), "prepare-only"], cwd=cd.REPO, check=True)
            return 0
        launch(root, folder, opt, driver, args.device, args.smoke_epoch, jobs=jobs, defer_dino=args.defer_dino)
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]), *sys.argv[3:])
    else:
        raise SystemExit(main())
