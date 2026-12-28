"""Report TRAIN/VAL class balance using saved cd-base masks or the original crops."""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .alignment_session import artifact
from .annotation_targets import COCO_SCOPE
from .history_features import Fingerprints, digest
from .io import read_json, sha256
from .segmentation.data import PreparedData
from .segmentation.prepared import PreparedAugmentations


def percent(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def semantic_pixels(labels, valid):
    # Independent class masks may overlap. Only the complement of the union is background.
    counts = np.count_nonzero(labels, axis=(1, 2))
    n = np.count_nonzero(valid)
    return np.r_[n, n - np.count_nonzero(labels.any(axis=0)), counts]


def semantic_rows(prepared):
    from .segmentation.train import ownership_masks

    data = prepared.data
    by_image = defaultdict(list)
    for record in prepared.records:
        by_image[record["image_id"]].append(record)
    groups = defaultdict(list)
    with tqdm(total=len(prepared.records), desc="Маски сегментации", unit="кроп") as bar:
        for image_id, image in data.images.items():
            split = image["split"]
            owners = ownership_masks(data.crops_by_image[image_id], image["width"], image["height"], data.crop_size)
            native = np.zeros(len(data.categories) + 2, np.int64)
            for record in by_image[image_id]:
                _, labels, valid = prepared.load(record)
                counts = semantic_pixels(labels, valid)
                stage = "augmented" if record["variant"] else "original"
                groups[split, stage].append(counts)
                if split == "train" and counts[0]:
                    groups[split, "epoch"].append(counts)
                if not record["variant"]:
                    owner = owners[record["crop_id"]]
                    native += semantic_pixels(labels & owner, valid & owner)
                bar.update()
            groups[split, "native"].append(native)

    categories = [{"id": None, "name": "Фон"}, *data.categories]
    rows = []
    for (split, stage), samples in groups.items():
        matrix = np.stack(samples)
        total = int(matrix[:, 0].sum())
        usable = int(np.count_nonzero(matrix[:, 0]))
        empty = int(np.count_nonzero((matrix[:, 0] > 0) & (matrix[:, 0] == matrix[:, 1])))
        for col, category in enumerate(categories, 1):
            pixels = int(matrix[:, col].sum())
            hits = int(np.count_nonzero(matrix[:, col]))
            rows.append(dict(split=split, stage=stage, category_id=category["id"], name=category["name"],
                             positive_pixels=pixels, valid_pixels=total, pixel_pct=percent(pixels, total),
                             samples=len(samples), usable_samples=usable, samples_with_class=hits,
                             sample_pct=percent(hits, usable), background_only_samples=empty))
    return rows


def pair_rows(folder, run, index, summary):
    groups = defaultdict(list)
    variants = defaultdict(set)
    for case in tqdm(index["cases"], desc="Маски изменений", unit="пар"):
        split, variant, key = case["split"], case["variant"], case["base_id"]
        if (split not in ("train", "val") or (split == "val" and variant)
                or index["split"]["building_assignments"].get(case["building_id"]) != split
                or variant in variants[split, key]):
            raise ValueError(f"Недопустимая пара или разбивка · {case['case_id']}")
        variants[split, key].add(variant)
        with np.load(artifact(folder, run, case["path"], {}), allow_pickle=False) as arrays:
            target = arrays["target"]
            support = arrays["support"]
            if (target.ndim != 2 or target.dtype != np.uint8 or not np.isin(target, (0, 1, 255)).all()
                    or support.dtype != bool or support.shape != target.shape or np.any((target != 255) & ~support)):
                raise ValueError(f"Неверная маска изменений · {case['path']}")
            counts = np.bincount(target.ravel(), minlength=256)[[0, 1, 255]]
        groups[split, "augmented" if variant else "original"].append(counts)
        if counts[0] + counts[1]:
            groups[split, "epoch" if split == "train" else "validation"].append(counts)

    if any(v != ({0, 1, 2} if s == "train" else {0}) for (s, _), v in variants.items()):
        raise ValueError("Неполный набор вариантов пар cd-base")
    rows = []
    for (split, stage), samples in groups.items():
        matrix = np.stack(samples)
        stable, changed, unknown = map(int, matrix.sum(axis=0))
        known = stable + changed
        total = known + unknown
        usable = int(np.count_nonzero(matrix[:, :2].sum(axis=1)))
        hits = int(np.count_nonzero(matrix[:, 1]))
        pixels = dict(stable_pixels=stable, changed_pixels=changed, unknown_pixels=unknown)
        if stage == "original" and pixels != summary["pixels_by_split"][split]:
            raise ValueError(f"Сохранённые пары не совпадают с исходными масками CD · {split}")
        rows.append(dict(split=split, stage=stage, samples=len(samples), usable_samples=usable,
                         samples_with_change=hits, sample_pct=percent(hits, usable), **pixels,
                         stable_pct=percent(stable, total), changed_pct=percent(changed, total),
                         unknown_pct=percent(unknown, total), changed_known_pct=percent(changed, known),
                         stable_to_changed=stable / changed if changed else None))
    return rows


def collect(base, training=None):
    crops = base / "crops"
    if training is None:
        training = base / "cd/training"
    shared = training / "shared"
    inputs = shared / "2026-12-28-inputs.json"
    if not inputs.is_file():
        raise ValueError(f"Нет готовых пар и аугментаций cd-base · {inputs}. "
                         "Для расчёта до обучения добавьте --from-crops.")
    fp = Fingerprints()
    fp.add(inputs)
    hashes = read_json(inputs)
    for key in ("targets", "shared/augmentations", "shared/pairs"):
        fp.add(training / key / "run.json", hashes[key])
    targets = training / "targets"
    target_run = read_json(targets / "run.json")
    summary = read_json(artifact(targets, target_run, "summary.json", {}))
    if (target_run["kind"] != "crop_annotation_targets" or target_run["status"] != "completed"
            or summary.get("scope") != COCO_SCOPE):
        raise ValueError("Старые маски CD. Для расчёта с учётом фона COCO добавьте --from-crops.")

    folder = shared / "pairs"
    run = read_json(folder / "run.json")
    index = read_json(artifact(folder, run, "index.json", {}))
    split = read_json(artifact(folder, run, "split.json", {}))
    if (run["kind"] != "shared_cd_augmentations" or run["status"] != "completed"
            or split != read_json(crops / "split.json") or index["split"] != split
            or split.get("mode") != "reviewed" or split.get("development_only") is not False):
        raise ValueError("Разбивка пар отличается от разбивки исходных данных")
    linked = run["config"]["input_sha256"]
    fp.add(crops / "run.json", linked["crops"])
    if linked["targets"] != hashes["targets"]:
        raise ValueError("Маски и пары CD относятся к разным запускам")
    data = PreparedData(crops, coco_background=True)
    prepared = PreparedAugmentations(shared / "augmentations", data)
    if prepared.config["policy"].get("shared") != run["config"]["policy"]:
        raise ValueError("Для сегментации и CD использованы разные правила аугментаций")

    cd = pair_rows(folder, run, index, summary)
    sizes = {row["split"]: row["samples"] for row in cd if row["stage"] in ("epoch", "validation")}
    if sizes != read_json(artifact(folder, run, "summary.json", {}))["rscd_pairs"]:
        raise ValueError("Число пригодных пар отличается от числа пар для RSCD")
    segmentation = semantic_rows(prepared)
    fp.verify()
    # Temporary run records include paths and timestamps. Identify the data and recipes instead.
    inputs_hash = digest([linked["crops"], prepared.config["policy"], data.metadata["sha256"], summary["scope"],
                          [run["artifact_sha256"][case["path"]] for case in index["cases"]],
                          [record["labels_sha256"] for record in prepared.records]])
    return dict(cd=cd, segmentation=segmentation), dict(
        inputs_sha256=inputs_hash, split_sha256=sha256(crops / "split.json"), script_sha256=sha256(__file__))


def pct(value):
    return "—" if value is None else f"{value:.4f}%"


def tables(result):
    stages = {"original": "Кропы", "augmented": "Аугм.", "epoch": "Эпоха", "validation": "Оценка"}
    cd = {(r["split"], r["stage"]): r for r in result["cd"]}
    pairs = [["CD", "Выборка", "Пар", "Пропуск", "Стаб.", "Изм.", "Неизв.", "Изм./изв.", "Пары с изм."]]
    for split, stage in (("train", "original"), ("train", "augmented"), ("train", "epoch"),
                         ("val", "original"), ("val", "validation")):
        row = cd[split, stage]
        pairs.append([split.upper(), stages[stage], str(row["samples"]), str(row["samples"] - row["usable_samples"]),
                      *[pct(row[k]) for k in ("stable_pct", "changed_pct", "unknown_pct",
                                             "changed_known_pct", "sample_pct")]])
    yield "Изменения по разметке COCO · RSCD", pairs, (
        "Первые три доли рассчитаны по всем пикселям строки. Изм./изв. исключает метку 255. "
        "Пара с изменением содержит хотя бы один пиксель с меткой 1. "
        "Для эпохи и оценки исключены пары без известных пикселей.")

    sem = {(r["split"], r["stage"], r["category_id"]): r for r in result["segmentation"]}
    keys = [("train", "native"), ("val", "native"), ("train", "original"), ("val", "original"),
            ("train", "augmented"), ("train", "epoch")]
    headers = ["TRAIN фото", "VAL фото", "TRAIN кропы", "VAL кропы", "TRAIN аугм.", "TRAIN эпоха"]
    classes = [["Класс", *headers, "В кропах¹"]]
    ordered = sorted((r for r in result["segmentation"] if r["stage"] == "epoch"),
                     key=lambda r: (r["category_id"] is None, r["positive_pixels"]))
    for row in ordered:
        classes.append([row["name"], *[pct(sem[s, v, row["category_id"]]["pixel_pct"]) for s, v in keys],
                        pct(row["sample_pct"])])
    yield "Доля валидных пикселей по классам · Semantic DINOv2", classes, (
        "На фото пиксель учтён один раз. В кропах перекрытия учитываются повторно. "
        "Аугм. включает только преобразованные кропы. Эпоха объединяет их с оригиналами. "
        "Классы могут пересекаться. Фон означает отсутствие всех классов. "
        "¹ Доля кропов эпохи хотя бы с одним пикселем класса, включая фон для последней строки.")

    sizes = [["Выборка", "Всего", "Пригодно", "Только фон", "Доля фона²", "Валидных пикс."]]
    for name, key in zip(headers, keys):
        row = sem[key[0], key[1], None]
        empty, usable = row["background_only_samples"], row["usable_samples"]
        sizes.append([name, str(row["samples"]), str(usable), str(empty), pct(percent(empty, usable)),
                      f'{row["valid_pixels"]:,}'.replace(",", " ")])
    yield "Полностью фоновые примеры", sizes, (
        "² Доля фото или кропов без целевых классов среди примеров с валидными пикселями. "
        "На VAL используются только оригиналы. Метрики сегментации на VAL учитывают каждый пиксель один раз.")


def report(base, result, metadata):
    for title, table, note in tables(result):
        print("\n" + title)
        widths = [max(map(len, column)) for column in zip(*table)]
        for row in table:
            print("  ".join(v.rjust(w) if j else v.ljust(w) for j, (v, w) in enumerate(zip(row, widths))))
        print(note)

    # Keep the two small tables outside the disposable training folder.
    tag = digest(metadata)[:12]
    prefix = f"{date.today().isoformat()}-{tag}"
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        for key, rows in result.items():
            name = f"{prefix}-{key}.csv"
            path = Path(tmp) / name
            with path.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=[*rows[0], *metadata])
                writer.writeheader()
                writer.writerows({**row, **metadata} for row in rows)
            path.replace(base / name)
            print(base / name)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, default=Path.home() / "Facade_Change_Benchmark")
    cli.add_argument("--from-crops", action="store_true",
                     help="Временно подготовить маски и аугментации из кропов без запуска обучения")
    args = cli.parse_args(argv)
    root = args.root.expanduser().resolve()
    base = root / "pipeline_full"
    try:
        if args.from_crops:
            from . import cd_dino_variants_and_rscd_finetuning as queue

            driver = queue.cd.choose_python([sys.executable, *queue.cd.workers()],
                                            "import cv2, pycocotools.mask, torch, tqdm, PIL, numpy")
            if driver != sys.executable:
                cmd = [driver, "-s", "-B", "-u", "-m", __spec__.name, "--root", str(root), "--from-crops"]
                return subprocess.run(cmd, cwd=queue.cd.REPO).returncode
            print("Расчёт из кропов · временные данные · без обучения и изменения cd/training", flush=True)
            with tempfile.TemporaryDirectory(dir=base, prefix=".2026-12-28-balance-") as tmp:
                training = Path(tmp)
                shared = training / "shared"
                shared.mkdir()
                queue.prepare(base, shared, driver)
                result, metadata = collect(base, training)
        else:
            result, metadata = collect(base)
        report(base, result, metadata)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        cli.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
