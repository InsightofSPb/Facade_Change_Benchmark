"""Audit the exact TRAIN/VAL events and saved validation probabilities of cd-history."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import importlib
from pathlib import Path

import numpy as np

from .alignment_session import artifact
from .io import read_json, sha256

history = importlib.import_module(".research.2026-10-25_history_models", __package__)


def load_events(cd, *, folder=None):
    folder = folder or cd / "classifiers"
    run = read_json(folder / "run.json")
    if run["status"] != "completed":
        raise ValueError(f"Обучение классификаторов не завершено · {folder}")
    bundle = read_json(artifact(folder, run, "models.json", {}))
    contract = read_json(artifact(folder, run, "experiment_contract.json", {}))
    labels = cd / "labels/labels.csv"
    if (bundle["test_used"] or "timing_counts" in bundle or not bundle["models"]
            or sha256(labels) != bundle["labels_sha256"]):
        raise ValueError("Нужны исходные метки и полный запуск TRAIN/VAL без TEST")

    area = bundle.get("area_per_mille")
    events, omitted = {}, Counter()
    with labels.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            part, key = row["split"], row["event_id"]
            if part not in ("train", "val"):
                continue
            if (key in events or not row["building_id"]
                    or bundle["building_splits"].get(row["building_id"]) != part):
                raise ValueError(f"Повтор события или несовместимая разбивка · {key}")
            events[key] = row
            if row["review_status"] not in ("accepted", "derived"):
                omitted[part] += 1
                continue
            if row["label"] not in ("0", "1"):
                raise ValueError(f"Нет бинарной метки · {key}")
            row["label"] = int(row["label"])
            if area is not None:
                if row["review_status"] != "derived":
                    raise ValueError(f"Порог площади применим только к разметке COCO · {key}")
                row["label"] = history.area_label(int(row["changed_pixels"]), int(row["known_pixels"]), area)

    splits = {}
    for part in ("train", "val"):
        ids = contract[part + "_event_ids"]
        expected = {key for key, row in events.items() if row["split"] == part
                    and row["review_status"] in ("accepted", "derived")}
        if len(set(ids)) != len(ids) or set(ids) != expected:
            raise ValueError(f"События {part.upper()} не совпадают с выборкой классификаторов")
        splits[part] = [events[key] for key in ids]
        if {r["label"] for r in splits[part]} != {0, 1}:
            raise ValueError(f"В {part.upper()} нет обоих классов")
    if area is not None:
        cohort = history.digest([(part, row["event_id"], row["label"])
                                 for part, rows in splits.items() for row in rows])
        if cohort != bundle["event_labels_sha256"]:
            raise ValueError("Метки порога площади не совпадают с выборкой обучения")
    return run, bundle, splits, omitted


def validated_predictions(folder, run, bundle, rows, fingerprints=None):
    ids = [r["event_id"] for r in rows]
    labels = np.array([r["label"] for r in rows])
    weights = history.building_weights(rows)
    for name, info in bundle["models"].items():
        path = artifact(folder, run, f"{name}/val_predictions.npz",
                        fingerprints if fingerprints is not None else {})
        with np.load(path, allow_pickle=False) as arrays:
            scores = arrays["probabilities"]
            if (arrays["event_ids"].tolist() != ids or scores.shape != labels.shape
                    or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))):
                raise ValueError(f"{name} · неверные события или вероятности VAL")
        threshold = history.select_threshold(rows, scores, bundle["fpr_budget"])
        metrics = history.metric_values(rows, scores, threshold, weights)
        if (threshold != info["threshold"] or any(
                not np.isclose(metrics[k], info["val"][k], atol=1e-10, rtol=0)
                for k in ("building_weighted_ap", "recall", "actual_fpr"))):
            raise ValueError(f"{name} · порог или метрики VAL не совпадают с models.json")
        yield name, scores, metrics


def validation_scores(folder, run, bundle, rows):
    results = []
    labels = np.array([r["label"] for r in rows])
    weights = history.building_weights(rows)
    for name, scores, metrics in validated_predictions(folder, run, bundle, rows):
        stable_ap = history.average_precision(1 - labels, 1 - scores.astype(float), weights)
        predicted = scores >= metrics["threshold"]
        fp = int(np.sum(predicted & (labels == 0)))
        fn = int(np.sum(~predicted & (labels == 1)))
        results.append((name, metrics["building_weighted_ap"], stable_ap, metrics["recall"],
                        metrics["actual_fpr"], fp, fn))
    return sorted(results, key=lambda row: -row[1])


def report(cd):
    run, bundle, splits, omitted = load_events(cd)
    scores = validation_scores(cd / "classifiers", run, bundle, splits["val"])
    print("Классификаторы историй · одно событие на переход между годами внутри участка")
    if "area_per_mille" in bundle:
        print(f"Метка 1 · изменилось не менее {bundle['area_per_mille']/10:g}% известных пикселей")
    print("Часть  Зданий  Событий  Пропуск  Стаб.  Изм.    Изм.%  AP константы  Зданий с обоими классами")
    for part, rows in splits.items():
        by_building = defaultdict(Counter)
        for row in rows:
            by_building[row["building_id"]][row["label"]] += 1
        positive = sum(r["label"] for r in rows)
        baseline = np.average([r["label"] for r in rows], weights=history.building_weights(rows))
        mixed = sum(len(c) == 2 for c in by_building.values())
        print(f"{part.upper():5} {len(by_building):7} {len(rows):8} {omitted[part]:8} "
              f"{len(rows)-positive:6} {positive:5} {positive / len(rows):8.2%} {baseline:13.5f} {mixed:9}")
        if part == "val":
            print("\nVAL по зданиям · стабильные / изменения")
            for building, counts in sorted(by_building.items()):
                print(f"{building:36} {counts[0]:5} / {counts[1]:5}")
            print(f"AP константы для стабильных {1 - baseline:.5f}")
    print(f"\nVAL · метрики и пороги сверены · лимит FPR {bundle['fpr_budget']:.1%}")
    print("Модель                         AP изм.  AP стаб.    Recall       FPR   FP   FN")
    for name, ap, stable_ap, recall, fpr, fp, fn in scores:
        print(f"{name:29} {ap:8.5f} {stable_ap:9.5f} {recall:9.2%} {fpr:9.2%} {fp:4} {fn:4}")
    print("AP, Recall и FPR дают каждому зданию равный вес. FP и FN приведены в событиях.")
    print("Пропуск включает события без пригодной метки. Разность COCO требует визуальной проверки.")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, default=Path.home() / "Facade_Change_Benchmark")
    args = cli.parse_args(argv)
    try:
        report(args.root.expanduser().resolve() / "pipeline_full/cd")
    except (OSError, KeyError, ValueError) as exc:
        cli.error(str(exc))
    return 0
