"""Train the history models on pipeline_full, sharing one frozen DINOv2 export."""
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
import time
from pathlib import Path

from . import cd_dino_variants_and_rscd_finetuning as base
from .history_features import _inside, cache_lock
from .io import read_json, sha256

cd = importlib.import_module(".2026-12-28_cd_all", __package__)


def check_features(out):
    path = out / "features/index.json"
    index = read_json(path)
    record = read_json(_inside(path.parent, index["report"]) / "run.json")
    manifest = out.parent / "crops/manifest.json"
    encoder = index["encoder"]
    expected = {t["track_id"] for t in read_json(manifest)["tracks"] if t["distinct_years"] >= 3
                and t["split"] in cd.gate.parts()}
    cd.check(record["status"] == "completed" and record["index_sha256"] == sha256(path)
             and index["history_manifest_sha256"] == sha256(manifest)
             and not index.get("smoke_histories") and encoder.get("save_patch_tokens")
             and encoder.get("weights_frozen") and encoder["backbone"] == "dinov2_vits14"
             and expected and expected <= {s["track_id"] for s in index["sequences"]},
             f"Нужны признаки текущих историй от трёх лет с --save-patch-tokens · {path}")
    print(f"DINOv2 · {len(expected)} историй от трёх лет · {path}")


def selected_classifiers(shared):
    """Prefer the active 5% fit, or a unique verified threshold study. Never remove the baseline."""
    folder = shared / "classifiers"
    if folder.is_symlink() or ((folder / "models.json").is_file()
                               and read_json(folder / "models.json").get("area_per_mille") == 50):
        return folder.resolve(strict=True)
    if any(shared.glob("2026-12-29-classifier-thresholds-fit-*/models/5pct/models.json")):
        results = importlib.import_module(".2026-12-29_cd_results", __package__)
        fit, _ = results.comparison(shared, None)
        return fit / "models/5pct"
    return folder


def history_stage(out, name, module, args, explicit, *, inputs=None):
    if name == "classifiers" and (out / name).is_symlink():
        check_models(out, name, args, inputs=inputs)
        return
    if name == "features":
        if (out / "features/index.json").exists():
            return check_features(out)
        sources = cd.config_sources(out.parents[1], explicit)
        options = cd.options_for("dinov2", sources, out.parent / "crops/manifest.json", sys.executable)
        config = args[args.index("--methods-config") + 1]
        cd.write_settings(config, {"methods": {"dinov2": options}})
    driver = sys.executable
    if name == "labels":
        driver = cd.choose_python([driver, *cd.workers()], "import numpy, cv2, PIL, pycocotools.mask, tqdm")
    print(cd.run_history(out, driver, name, module, args))
    folder = out / name
    if name == "features":
        check_features(out)
    elif name == "labels":
        run = read_json(folder / "run.json")
        index = read_json(cd.artifact(folder, run, "index.json", {}))
        cd.artifact(folder, run, "labels.csv", {})
        counts = run["summary"]["by_split"]
        cd.check(set(counts) == {"train", "val"} and index["contract"].get("coco_background")
                 and index["feature_index_sha256"] == sha256(out / "features/index.json"),
                 f"Другие признаки, разметка или части выборки · {folder}")
        print("Разметка историй по COCO", counts)
    else:
        check_models(out, name, args, inputs=inputs)


def check_models(out, name, args, *, inputs=None, folder=None):
    inputs = inputs or out
    folder = folder or out / name
    run = read_json(folder / "run.json")
    cd.check(run.get("status") == "completed" and
             bool(run["config"].get("timing_sample")) == ("--timing-sample" in args),
             f"Другой режим обучения или неполный результат · {folder}")
    features = inputs / "features/index.json"
    if name == "classifiers":
        source = "2026-10-25_temporal_networks.py"
        bundle = read_json(cd.artifact(folder, run, "models.json", {}))
        cd.check(bundle["feature_index_sha256"] == sha256(features)
                 and bundle["labels_sha256"] == sha256(inputs / "labels/labels.csv") and not bundle["test_used"],
                 "Классификаторы обучены с другими входными данными")
        expected = {f"{m}_{mode}" for m in args[args.index("--models") + 1:] for mode in ("none", "gaps")}
        models = bundle["models"]
        if folder.is_symlink() or "--area-per-mille" in args:
            cd.check(bundle.get("area_per_mille") == 50 and bundle.get("event_labels_sha256"),
                     f"Нужны классификаторы для 5% известных пикселей · {folder}. "
                     "Проверьте workflow train classifier-thresholds")
    else:
        source = "2026-10-25_spatial_change_model.py"
        inputs_file = folder / "inputs.json"
        cd.check(sha256(inputs_file) == run["inputs_sha256"], "Изменён список входов spatial")
        hashes = read_json(inputs_file)
        cd.check(all(hashes.get(str(p)) == sha256(p) for p in (features, inputs / "labels/index.json")),
                 "Пространственные модели обучены с другими входными данными")
        expected = set(importlib.import_module(".research.2026-10-25_spatial_change", __package__).MODES)
        bundle = read_json(folder / "models.json")
        models = {m["name"]: m for m in bundle["models"]}
    cd.check(bundle.get("networks_sha256") == sha256(Path(__file__).parent / "research" / source),
             f"Другая версия архитектуры · {folder}. Сохраните прежний каталог отдельно перед новым обучением.")
    cd.check(set(models) == expected, f"Неполный набор моделей · {folder}")
    for item in models.values():
        spec = item["spec"]
        cd.check(spec.get("width") == 128 if name == "classifiers" else spec.get("hidden") == 64,
                 f"Другая ширина модели · {folder}")
        cd.check(sha256(_inside(folder, item["checkpoint"])) == item["checkpoint_sha256"],
                 f"Изменены веса · {item['checkpoint']}")
    print(f"{name} · готово {len(models)}/{len(expected)} · {folder}")
    return bundle


def train_base(root, explicit, *, smoke_epoch=False, with_mod256=False, defer_dino=False):
    import fcntl

    folder = root / "pipeline_full/cd/training/shared"
    # cd-base --prepare-only owns this lock through publication and the balance report.
    lock = folder / ".history-features.lock"
    if lock.exists():
        with lock.open("rb") as stream:
            print("Ожидаем освобождения данных cd-base…", flush=True)
            fcntl.flock(stream, fcntl.LOCK_SH)
    cd.check((folder / base.INPUTS).is_file(), "Сначала завершите workflow train cd-base --prepare-only")
    args = ["--root", str(root), "--device", cd.DEVICE]
    if smoke_epoch:
        args.append("--smoke-epoch")
    if with_mod256:
        args.append("--with-mod256")
    if defer_dino:
        args.append("--defer-dino")
    if explicit:
        args += ["--methods-config", str(explicit)]
    cd.check(base.main(args) == 0, "Не завершено обучение cd-base")


def run(root, explicit=None, with_base=False, defer_dino=False):
    full = root / "pipeline_full"
    out = full / "cd"
    cd.crops_all.crop_rows(full, cd.crops_all.full_selection(full, None))
    steps = {name: (module, args) for name, _, module, args in cd.history_steps(out, ("train", "val"))
             if name in {"features", "labels", "classifiers", "spatial"}}
    order = list(steps)
    if with_base:
        # While the CPU prepares augmentations, the independent history jobs can use the GPU.
        ready = (out / "training/shared" / base.INPUTS).is_file()
        order.insert(0 if ready and not defer_dino else len(order), "cd-base")
        models = "MSDZip ABS и две RSCD" if defer_dino else "6 базовых моделей"
        print(f"{models} с аугментациями TRAIN · 12 классификаторов и 4 пространственные без аугментаций")
    print("GRU ×2 · Transformer ×4 · Pooled 768/2048 · Spatial 64 · два остаточных блока")
    failed = []
    with cache_lock(out):
        for number, name in enumerate(order, 1):
            device = "CPU" if name == "labels" else cd.DEVICE
            print(f"\n[{number}/{len(order)}] {name} · {device}", flush=True)
            start = time.monotonic()
            try:
                if name == "cd-base":
                    train_base(root, explicit, defer_dino=defer_dino)
                elif "features" in failed or "labels" in failed:
                    print("Пропуск из-за незавершённой подготовки историй")
                    continue
                else:
                    history_stage(out, name, *steps[name], explicit)
            except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                failed.append(name)
                print(f"Ошибка · {name} · {exc}", file=sys.stderr)
            finally:
                print(f"{name} · {base.clock.duration(time.monotonic() - start)}", flush=True)
    if failed:
        print("Не завершено · " + ", ".join(failed), file=sys.stderr)
    return int(bool(failed))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=cd.crops_all.DEFAULT_ROOT)
    parser.add_argument("--methods-config", type=Path)
    parser.add_argument("--with-base", action="store_true", help="Also train the prepared cd-base models")
    parser.add_argument("--defer-dino", action="store_true",
                        help="С --with-base обучить после историй только MSDZip и RSCD")
    args = parser.parse_args(argv)
    if args.defer_dino and not args.with_base:
        parser.error("--defer-dino требует --with-base")
    return run(args.root.expanduser().resolve(), args.methods_config, args.with_base, args.defer_dino)
