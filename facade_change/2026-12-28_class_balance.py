"""Report TRAIN/VAL class balance and browse the saved COCO change masks."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
from datetime import date
import importlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from tqdm import tqdm

from .alignment_session import artifact
from .annotation_targets import COCO_SCOPE
from .history_features import Fingerprints, digest
from .io import read_json, sha256
from .segmentation.data import PreparedData
from .segmentation.prepared import PreparedAugmentations


gallery = importlib.import_module(".gallery.2026-12-28_coco_changes", __package__)
AREA_KEYS = ("zero", "gt0_le0p1", "gt0p1_le1", "gt1_le5", "gt5_le20", "gt20")
AREA_LABELS = ("0%", "до 0,1%", "0,1–1%", "1–5%", "5–20%", ">20%")


def percent(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def area_bin(changed, known):
    """Use the unrounded fraction of known pixels. No known pixels is a separate case."""
    return bisect_left((0, .1, 1, 5, 20), percent(changed, known)) if known else None


def area_counts(matrix):
    bins = [area_bin(int(c), int(s + c)) for s, c, _ in matrix if s + c]
    result = {}
    for i, key in enumerate(AREA_KEYS):
        hits = bins.count(i)
        result[f"area_{key}_pairs"] = hits
        result[f"area_{key}_pct"] = percent(hits, len(bins))
    return result


def building_counts(images, matrix):
    """One native row per photo. Match the identity policy of audit_semantic_leakage."""
    ids = [str(row["building_id"]).strip().casefold()
           if row.get("metadata_status") == "reviewed" and row.get("building_id") is not None else ""
           for row in images]
    counts = []
    for column in matrix.T:
        hits = [ids[i] for i in np.flatnonzero(column)]
        counts.append((len(set(hits) - {""}), hits.count("")))
    total, unverified = counts[0]
    return [dict(buildings_with_class=n, reviewed_buildings=total, building_pct=percent(n, total),
                 unverified_photos_with_class=m, unverified_photos=unverified) for n, m in counts]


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
    originals = defaultdict(list)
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
            originals[split].append(image)

    categories = [{"id": None, "name": "Фон"}, *data.categories]
    rows = []
    for (split, stage), samples in groups.items():
        matrix = np.stack(samples)
        buildings = building_counts(originals[split], matrix) if stage == "native" else None
        total = int(matrix[:, 0].sum())
        usable = int(np.count_nonzero(matrix[:, 0]))
        empty = int(np.count_nonzero((matrix[:, 0] > 0) & (matrix[:, 0] == matrix[:, 1])))
        for col, category in enumerate(categories, 1):
            pixels = int(matrix[:, col].sum())
            hits = int(np.count_nonzero(matrix[:, col]))
            rows.append(dict(split=split, stage=stage, category_id=category["id"], name=category["name"],
                             positive_pixels=pixels, valid_pixels=total, pixel_pct=percent(pixels, total),
                             samples=len(samples), usable_samples=usable, samples_with_class=hits,
                             sample_pct=percent(hits, usable), background_only_samples=empty,
                             **(buildings[col] if buildings else {})))
    return rows


def pair_rows(folder, run, index, summary, events):
    groups = defaultdict(list)
    variants = defaultdict(set)
    originals = []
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
            if not variant:
                event = events.pop(key, None)
                if (not event or event["split"] != split or event["building_id"] != case["building_id"]
                        or event["known_pixels"] != counts[0] + counts[1]
                        or counts.tolist() != [event[k] for k in ("stable_pixels", "changed_pixels", "unknown_pixels")]):
                    raise ValueError(f"Маска пары не совпадает с индексом COCO · {key}")
                band = area_bin(event["changed_pixels"], event["known_pixels"])
                label = AREA_LABELS[band] if band is not None else "Нет известных пикселей"
                originals.append(gallery.example(event, target, label))
        groups[split, "augmented" if variant else "original"].append(counts)
        if counts[0] + counts[1]:
            groups[split, "epoch" if split == "train" else "validation"].append(counts)

    if events or any(v != ({0, 1, 2} if s == "train" else {0}) for (s, _), v in variants.items()):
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
                         stable_to_changed=stable / changed if changed else None, **area_counts(matrix)))
    return rows, originals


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

    events = read_json(artifact(targets, target_run, "index.json", {}))["events"]
    by_id = {row["dataset_crop_id"]: row for row in events}
    if len(by_id) != len(events) or any(row["split"] not in ("train", "val") for row in events):
        raise ValueError("Ожидались уникальные пары COCO для TRAIN и VAL")
    cd, originals = pair_rows(folder, run, index, summary, by_id)
    # The gallery links to the original RGB files, never to the temporary training directory.
    crop_run = read_json(crops / "run.json")
    for name in {row[role] for row in events for role in ("reference_rgb", "source_rgb")}:
        artifact(crops, crop_run, name, fp.files)
    sizes = {row["split"]: row["samples"] for row in cd if row["stage"] in ("epoch", "validation")}
    if sizes != read_json(artifact(folder, run, "summary.json", {}))["rscd_pairs"]:
        raise ValueError("Число пригодных пар отличается от числа пар для RSCD")
    segmentation = semantic_rows(prepared)
    fp.verify()
    # Temporary run records include paths and timestamps. Identify the data and recipes instead.
    inputs_hash = digest([linked["crops"], prepared.config["policy"], data.metadata["sha256"], summary["scope"],
                          [run["artifact_sha256"][case["path"]] for case in index["cases"]],
                          [record["labels_sha256"] for record in prepared.records]])
    return dict(cd=cd, segmentation=segmentation, gallery=originals), dict(
        inputs_sha256=inputs_hash, split_sha256=sha256(crops / "split.json"),
        script_sha256=sha256(__file__), gallery_sha256=sha256(gallery.__file__))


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

    areas = [["Доля изменений", "TRAIN", "TRAIN %", "VAL", "VAL %"]]
    for key, label in zip(AREA_KEYS, AREA_LABELS):
        cells = [label]
        for split in ("train", "val"):
            row = cd[split, "original"]
            cells.extend([str(row[f"area_{key}_pairs"]), pct(row[f"area_{key}_pct"])])
        areas.append(cells)
    yield "Распределение исходных пар кропов по площади изменений", areas, (
        "Доля для каждой пары равна числу изменившихся пикселей, делённому на число известных. "
        "Верхняя граница включена. Ноль учитывается отдельно. Пары без известных пикселей пропущены.")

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

    coverage = [["Класс", "Зданий TRAIN", "Фото без ID (TRAIN)", "Зданий VAL", "Фото без ID (VAL)"]]
    for item in ordered:
        if item["category_id"] is None:
            continue
        cells = [item["name"]]
        for split in ("train", "val"):
            row = sem[split, "native", item["category_id"]]
            cells.extend([f'{row["buildings_with_class"]}/{row["reviewed_buildings"]}',
                          f'{row["unverified_photos_with_class"]}/{row["unverified_photos"]}'
                          if row["unverified_photos"] else "—"])
        coverage.append(cells)
    yield "Уникальные здания с классом на исходных фото", coverage, (
        "Здание учитывается один раз по всем ракурсам и годам при наличии хотя бы одного пикселя класса. "
        "Фото без подтверждённого ID здания считаются отдельно. Знаменатели включают только пригодные данные.")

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

    # Keep both tables and the gallery outside the disposable training folder.
    tag = digest(metadata)[:12]
    prefix = f"{date.today().isoformat()}-{tag}"
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        for key in ("cd", "segmentation"):
            rows = result[key]
            name = f"{prefix}-{key}.csv"
            path = Path(tmp) / name
            with path.open("w", newline="", encoding="utf-8-sig") as stream:
                fields = dict.fromkeys(k for row in rows for k in row)
                writer = csv.DictWriter(stream, fieldnames=[*fields, *metadata])
                writer.writeheader()
                writer.writerows({**row, **metadata} for row in rows)
            path.replace(base / name)
            print(base / name)
        name = f"{prefix}-changes.html"
        path = Path(tmp) / name
        path.write_text(gallery.render(result["gallery"], AREA_LABELS), encoding="utf-8")
        path.replace(base / name)
        print("Галерея масок", base / name)
        return base / name


def open_gallery(path):
    """Open this exact report, even when older reports coexist in the same folder."""
    import webbrowser

    try:
        if shutil.which("wslpath") and shutil.which("explorer.exe"):
            windows_path = subprocess.check_output(["wslpath", "-w", str(path)], text=True).strip()
            subprocess.run(["explorer.exe", windows_path], check=False)
            return
        if webbrowser.open(path.as_uri()):
            return
    except (OSError, subprocess.SubprocessError, webbrowser.Error):
        pass
    print("Откройте галерею вручную", path)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, default=Path.home() / "Facade_Change_Benchmark")
    cli.add_argument("--open", action="store_true", help="Открыть готовую галерею в браузере")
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
                if args.open:
                    cmd.append("--open")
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
        path = report(base, result, metadata)
        if args.open:
            open_gallery(path)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        cli.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
