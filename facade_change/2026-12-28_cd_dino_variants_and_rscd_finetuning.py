"""Train the seven base models sequentially on the reviewed full export."""
from __future__ import annotations

import argparse
import importlib
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .history_features import cache_lock
from .io import load_rgb, read_json, sha256, write_json

cd = importlib.import_module(".2026-12-28_cd_all", __package__)
clock = importlib.import_module(".2026-12-28_training_time", __package__)
msd = importlib.import_module(".2026-10-04_msdzip_h0", __package__)
H0 = cd.REPO / "configs/2026-12-28_msdzip_h0.json"
CONFIG = "2026-12-28-config.json"
DINO = {"dino_linear": ("linear", 0), "dino_cnn": ("cnn", 0), "dino_lora": ("linear", 8)}
RSCD = {"rscd_facade": False, "rscd_facade_finetuned": True}
REPS = ("abs", "mod256")
MSD = tuple("msdzip_" + rep for rep in REPS)
JOBS = {
    **{m: dict(epochs=5, metric="val_bpb", unit="байт", peer=MSD[0]) for m in MSD},
    **{m: dict(epochs=20, metric="val_miou", unit="кропов") for m in DINO},
    **{m: dict(epochs=10, metric="val_f1", unit="пар", peer="rscd_facade") for m in RSCD},
}
BATCH = 4
TRAIN_BYTES, VAL_BYTES = 2_000_000, 200_000


def prepare(base, folder, driver):
    """Reuse the reviewed export and create only the three shared training inputs."""
    from .hypothesis_dataset import prepare_hypothesis_dataset
    from .segmentation.data import PreparedData
    from .segmentation.prepared import PreparedAugmentations, prepare_augmentations

    crops = base / "crops"
    rows = cd.crops_all.crop_rows(base, cd.crops_all.full_selection(base, None))
    parts = ["train", "val"]
    rows = [r for r in rows if r["split"] in parts]
    cd.prepare_cd(base, rows, driver, parts, folder / "targets", [])
    data = PreparedData(crops)
    h0, aug = folder.parent / "h0", folder / "augmentations"
    # Publish only complete exports. Failed preparations leave the original data intact.
    with tempfile.TemporaryDirectory(dir=folder, prefix=".2026-12-28-") as temp:
        if not h0.exists():
            staged = Path(temp) / h0.name
            prepare_hypothesis_dataset(crops, H0, staged)
            staged.rename(h0)
        inputs = read_json(h0 / "run.json")["config"]["input_sha256"]
        cd.check(inputs["parent_run"] == sha256(crops / "run.json") and inputs["config"] == sha256(H0),
                 f"H0 не соответствует текущей нарезке или настройкам · {h0}")
        if not aug.exists():
            staged = Path(temp) / aug.name
            summary = prepare_augmentations(data, staged)
            write_json(staged / "summary.json", dict(summary, out=str(aug)))
            record = read_json(staged / "run.json")
            record["artifact_sha256"]["summary.json"] = sha256(staged / "summary.json")
            write_json(staged / "run.json", record)
            staged.rename(aug)
    prepared = PreparedAugmentations(aug, data)
    cd.write_settings(folder / "2026-12-28-inputs.json", {
        str(path.relative_to(folder.parent)): sha256(path / "run.json")
        for path in (h0, aug, folder / "targets")})
    return rows, data, prepared


def forecast(timer, options, rows, data, prepared):
    """Use actual batch shapes, then substitute measured epoch times as they arrive."""
    import torch

    from .methods.rscd import build_rscd
    from .segmentation.model import load_model
    from .segmentation.train import train_evaluation_epochs

    device = torch.device(timer.device)
    pending = {name for name, row in timer.rows.items()
               if row["status"] != "completed" and not row["history"] and "probe_epoch_seconds" not in row}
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
        steps = [math.ceil(sum(r["split"] == s for r in rows) / BATCH) for s in ("train", "val")]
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


def run_msd(crops, folder, timer):
    out = folder.parent / "msdzip-9x9"
    record = read_json(out / "run.json") if out.is_dir() else {}
    if record.get("status") == "completed_exploratory":
        summary = record["summary"]
        params = record["config"]
        sampling = read_json(cd.artifact(out, record, "2026-10-04_sampling.json", {}))
        cd.check(summary["input_sha256"]["parent_run"] == sha256(folder.parent / "h0/run.json")
                 and params["epochs"] == JOBS[MSD[0]]["epochs"] and params["seed"] == 42
                 and params["representations"] == list(REPS)
                 and sampling["requested_bytes"] == {"train": TRAIN_BYTES, "val": VAL_BYTES}
                 and summary["protocol"] == msd.BLOCK_PROTOCOL, f"Другое обучение MSDZip · {out}")
    else:
        def update(rep, history, size):
            timer.epoch("msdzip_" + rep, history, size)

        summary = msd.train_msdzip_h0(
            folder.parent / "h0", out, representations=REPS, layout="blocks9", device=timer.device,
            epochs=JOBS[MSD[0]]["epochs"], max_train_bytes=TRAIN_BYTES, max_val_bytes=VAL_BYTES,
            resume=bool(record), checkpoint_every_steps=record.get("config", {}).get("checkpoint_every_steps", 1000),
            on_epoch=update)
    for rep, name in zip(REPS, MSD):
        result = summary["results"][rep]
        checkpoint = out / result["checkpoint_path"]
        cd.check(sha256(checkpoint) == result["checkpoint_sha256"], f"Изменены веса · {checkpoint}")
        row = timer.rows[name]
        if len(row["history"]) != len(result["history"]):
            timer.epoch(name, result["history"], summary["sampled_bytes"]["train"])
        if "inference_seconds_per_pair" not in row:
            row.update(inference_speed(crops, checkpoint, rep, timer.device))
        row.update(status="completed", best_epoch=result["best_epoch"], best_value=result["best_val_bpb"],
                   checkpoint=str(checkpoint), sha256=result["checkpoint_sha256"])
        timer.save()


def run_network(name, crops, folder, timer, options):
    out = folder / name
    record = read_json(out / "run.json") if out.is_dir() else {}
    if record.get("status") != "completed_exploratory":
        def update(history, size):
            timer.epoch(name, history, size)

        args = dict(device=timer.device, epochs=JOBS[name]["epochs"], batch_size=BATCH, seed=42, on_epoch=update)
        if name in DINO:
            from .segmentation.train import train

            head, rank = DINO[name]
            train(crops, out, augmentations=folder / "augmentations", head=head, lora_rank=rank,
                  source_root=options["dino_root"], checkpoint=options["dino_checkpoint"], resume=True, **args)
        else:
            rscd = importlib.import_module(".2026-12-28_rscd_training", __package__)
            rscd.train(crops, folder / "targets", out, options, transfer=RSCD[name], **args)
        record = read_json(out / "run.json")
    summary = read_json(cd.artifact(out, record, "summary.json", {}))
    checkpoint = cd.artifact(out, record, "best.pth", {})
    cd.check(record["status"] == "completed_exploratory" and summary["test_evaluated"] is False,
             f"Обучение не завершилось · {name}")
    row = timer.rows[name]
    if len(row["history"]) != JOBS[name]["epochs"]:
        history = read_json(cd.artifact(out, record, "history.json", {}))
        timer.epoch(name, history, summary["training_samples_per_epoch" if name in DINO else "train_pairs"])
    row.update(status="completed", best_epoch=summary["best_epoch"], best_value=summary["best_" + row["metric"]],
               checkpoint=str(checkpoint), sha256=record["artifact_sha256"]["best.pth"])
    timer.save()


def worker(folder, stage):
    """One fresh interpreter per stage releases CUDA state before the next job."""
    import torch

    from .segmentation.train import gpu_preflight

    config = read_json(folder / CONFIG)
    for path, digest in config["input_sha256"].items():
        cd.check(sha256(path) == digest, f"Изменён вход во время обучения · {path}")
    base = folder.parent.parent
    timer = clock.Timing(folder, JOBS, config["device"])
    options = config["paths"]
    if stage == "prepare":
        timer.data["gpu"] = gpu_preflight(timer.device)["name"]
        rows, data, prepared = prepare(base, folder, sys.executable)
        forecast(timer, options, rows, data, prepared)
        timer.show()
        return
    torch.cuda.set_device(timer.device)
    if stage == "msdzip":
        run_msd(base / "crops", folder, timer)
    else:
        run_network(stage, base / "crops", folder, timer, options)


def launch(root, folder, options, driver, device):
    crops = root / "pipeline_full/crops"
    paths = {k: options[k] for k in ("checkpoint_path", "dino_checkpoint", "source_root", "py_utils_root", "dino_root")}
    files = [crops / p for p in ("run.json", "dataset.json", "split.json", "manifest.json")]
    files += [H0, Path(paths["checkpoint_path"]), Path(paths["dino_checkpoint"])]
    config = dict(device=device, jobs=JOBS, batch_size=BATCH, seed=42, paths=paths, worker_python=driver,
                  dino={k: list(v) for k, v in DINO.items()}, rscd_transfer=RSCD,
                  msdzip_bytes=[TRAIN_BYTES, VAL_BYTES],
                  input_sha256={str(p): sha256(p) for p in files})
    if not (folder / CONFIG).is_file():
        cd.check(not any((folder / m).exists() for m in (*DINO, *RSCD)),
                 f"Есть результаты без конфигурации очереди · {folder}")
    cd.write_settings(folder / CONFIG, config)
    print("Python для обучения", driver, "\nРезультаты", folder, flush=True)
    for stage in ("prepare", "msdzip", *DINO, *RSCD):
        timer = clock.Timing(folder, JOBS, device)
        names = MSD if stage == "msdzip" else (stage,)
        if stage != "prepare":
            label = "1–2" if stage == "msdzip" else str(list(JOBS).index(stage) + 1)
            print(f"\n[{label}/7] {', '.join(names)}", flush=True)
            if all(timer.rows[m]["status"] == "completed" for m in names):
                for name in names:
                    row = timer.rows[name]
                    path = Path(row["checkpoint"])
                    record = read_json(path.parent / "run.json")
                    cd.check(record.get("status") == "completed_exploratory" and
                             record["artifact_sha256"][path.name] == row["sha256"] == sha256(path),
                             f"Изменены веса или статус обучения · {name}")
                print("Уже обучено, веса проверены.", flush=True)
                continue
        else:
            print("Подготовка TRAIN и VAL · полный набор", flush=True)
        started = time.monotonic()
        try:
            subprocess.run([driver, "-s", "-B", "-u", "-m", __spec__.name, "--worker", str(folder), stage],
                           cwd=cd.REPO, check=True)
        finally:
            timer = clock.Timing(folder, JOBS, device)
            walls = timer.data.setdefault("wall_seconds", {})
            walls[stage] = walls.get(stage, 0.) + time.monotonic() - started
            timer.save()
    timer.show()
    print("Все семь моделей готовы. Время запусков с подготовкой",
          clock.duration(sum(timer.data["wall_seconds"].values())))
    print("Отчёт", timer.path.with_suffix(".html"), "\nСкорость", timer.path.with_suffix(".csv"))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, default=Path.home() / "Facade_Change_Benchmark")
    cli.add_argument("--device", default="cuda:0", help="CUDA device, e.g. cuda:0")
    cli.add_argument("--methods-config", type=Path)
    cli.add_argument("--plan-only", action="store_true", help="Print the queue without loading data or weights")
    args = cli.parse_args(argv)
    if not args.device.startswith("cuda:") or not args.device[5:].isdigit():
        cli.error("Обучение требует GPU, например --device cuda:0")
    root = args.root.expanduser().resolve()
    print(f"Очередь · {args.device} · один запуск на модель · TRAIN → VAL")
    for i, (name, spec) in enumerate(JOBS.items(), 1):
        print(f"[{i}/7] {name:24} {spec['epochs']:2} эпох · {spec['metric']}")
    if args.plan_only:
        return 0
    sources = cd.config_sources(root, args.methods_config)
    missing = cd.rscd.prepare(sources, cd.REPO, cd.PRIOR, cd.DRIVE, cd.checkpoint, methods=["rscd_pscd"])
    cd.check(not missing, "Не найдены локальные файлы RSCD PSCD или DINOv2. Проверьте --methods-config.")
    opt = sources[0]["rscd_pscd"]
    probe = ("import cv2, pycocotools.mask, torch, tqdm, PIL, facade_change.crop_benchmark; "
             "from facade_change.methods.rscd import _local_imports; "
             f"_local_imports({opt['source_root']!r}, {opt['py_utils_root']!r}); "
             f"torch.cuda.set_device({args.device!r})")
    driver = cd.choose_python([opt.get("worker_python"), *cd.workers(), sys.executable], probe)
    with cache_lock(root / "pipeline_full/cd/training") as folder:
        launch(root, folder, opt, driver, args.device)
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]), sys.argv[3])
    else:
        raise SystemExit(main())
