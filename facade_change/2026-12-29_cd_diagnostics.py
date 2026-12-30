"""CPU diagnostics for saved CD maps. VAL recalibration never edits a frozen benchmark."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import importlib
from pathlib import Path

import numpy as np
from tqdm import tqdm

from scripts.real_eval.real_gt_metrics import _metrics
from .alignment_session import artifact
from .crop_benchmark import Calibration, FULL_PROTOCOL, METRICS, calibration_grid, extensions
from .hypothesis_benchmark import _counts
from .history_features import cache_lock
from .io import read_json, sha256

report = importlib.import_module(".2026-12-29_cd_report", __package__)
gate = importlib.import_module(".2026-12-29_cd_scope", __package__)
PREFIX = "2026-12-29-cd-"
COUNTS = ("tp", "fp", "fn", "tn", "positive_pixels", "stable_pixels", "positive_units", "units")
QUANTILES = ("p05", "p50", "p95", "p99")
DISTRIBUTION = (*QUANTILES, "p50_stable", "p50_change", "predicted_pct", "target_pct", "next_pct",
                "ap", "roc_auc")


def mean(values):
    defined = [x for x in values if x is not None]
    return float(np.mean(defined)) if defined else None


class ClassReport:
    """Conditional localization: class-specific positives, identical stable negatives."""

    def __init__(self, categories):
        self.categories = categories
        self.groups = defaultdict(dict)

    def add(self, method, part, building, positives, hits, fp, tn):
        for category, total, found in zip(self.categories, positives, hits):
            key = (part, category["name"], method)
            group = self.groups[key]
            if building not in group:
                group[building] = {**dict.fromkeys(COUNTS, 0), **{m: [] for m in METRICS}}
            row = group[building]
            counts = dict(tp=int(found), fn=int(total - found), fp=int(fp), tn=int(tn))
            for k, v in counts.items():
                row[k] += v
            row["positive_pixels"] += int(total)
            row["stable_pixels"] += int(fp + tn)
            row["positive_units"] += int(total > 0)
            row["units"] += 1
            for name, value in _metrics(counts).items():
                if total or name == "fpr":
                    row[name].append(value)

    def rows(self):
        rows = []
        for (split, category, method), buildings in sorted(self.groups.items()):
            fields = dict(split=split, category=category, method=method)
            details = []
            for building, values in sorted(buildings.items()):
                row = dict(fields, building=building, positive_buildings=int(values["positive_pixels"] > 0))
                row.update({k: values[k] for k in COUNTS})
                row.update({m: mean(values[m]) for m in METRICS})
                row["fpr_buildings"] = int(row["fpr"] is not None)
                details.append(row)
            macro = dict(fields, building="ALL")
            for key in (*COUNTS, "positive_buildings", "fpr_buildings"):
                macro[key] = sum(row[key] for row in details)
            macro.update({m: mean(r[m] for r in details) for m in METRICS})
            rows.extend([macro, *details])
        return rows


def saved_cases(out, targets, parts, events, categories):
    """Match methods by crop ID. Never silently compare disjoint sets or partitions."""
    status = read_json(out / "2026-12-28-status.json")
    groups, runs, skipped = defaultdict(list), {}, []
    inventory, excluded = None, set()
    parent = sha256(targets / "run.json")
    for name, stage in status["stages"].items():
        if stage["folder"] != "methods/" + name:
            continue
        if stage["status"] != "completed":
            skipped.append(name)
            continue
        folder = out / stage["folder"]
        run = read_json(folder / "run.json")

        def saved(filename):
            return artifact(folder, run, filename, {})

        summary = read_json(saved("summary.json"))
        inputs = read_json(saved("verified_inputs.json"))
        cuts = read_json(saved("threshold_selection.json"))["methods"]
        native = read_json(saved(f"method_contracts/{name}.json")).get("output_kind") == "native_mask"
        if (run["kind"] != "crop_export_benchmark" or run["status"] != "completed"
                or summary["categories"] != categories or summary["protocol"] != FULL_PROTOCOL
                or set(summary["overall_by_split"]) != set(parts) or summary["test_used"] != ("test" in parts)
                or inputs.get(str(targets / "run.json")) != parent or set(cuts) != set(summary["methods"])):
            raise ValueError(f"Другой протокол, набор классов или масок · {folder}")
        runs[name] = (folder, run, native, cuts)
        seen = defaultdict(set)
        with saved("cases.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key, variant = row["dataset_crop_id"], row["method"]
                event = events.get(key)
                if (not event or key in seen[variant] or variant not in cuts or row["branch"] != "real"
                        or row["case_id"] != key or row["nuisance_kind"] != "identity"
                        or any(row[k] != event[k] for k in ("split", "building_id", "view_id"))):
                    raise ValueError(f"Несогласованная пара · {name} · {key}")
                seen[variant].add(key)
                groups[key].append((name, row))
        missing = set()
        if name == "anomalydino_train" and summary.get("unavailable_train_pairs"):
            scored = {key: events[key]["split"] for key in seen[name]}
            missing = extensions.train_gaps(folder, run, summary, scored)
            if any(events.get(key, {}).get("split") != "train" for key in missing):
                raise ValueError(f"Пропуск вне TRAIN · {folder}")
            excluded.update(missing)
        if inventory is None and seen:
            inventory = next(iter(seen.values())) | missing
        if (not seen or set(seen) != set(cuts) or len(inventory) != summary["selected_pair_count"]
                or any(keys | missing != inventory for keys in seen.values())):
            raise ValueError(f"Разный набор пар у методов · {folder}")
    for key in excluded:
        groups.pop(key, None)
    if not groups:
        raise ValueError(f"Нет завершённых парных методов · {out}")
    expected = sum(len(cuts) for _, _, _, cuts in runs.values())
    if any(len(rows) != expected for rows in groups.values()):
        raise ValueError("Для сравнения нужны одни и те же пары у всех методов")
    return runs, groups, skipped, len(excluded)


def ranking(scores, labels):
    """Exact PR step integral and trapezoidal ROC, counting tied pixels together."""
    order = np.argsort(scores)[::-1]
    ordered = scores[order]
    ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(order) - 1]
    tp = np.cumsum(labels[order], dtype=np.int64)[ends]
    fp = ends + 1 - tp
    recall = np.r_[0., tp / tp[-1]]
    fpr = np.r_[0., fp / fp[-1]]
    return (float(np.sum(np.diff(recall) * tp / (ends + 1))),
            float(np.sum(np.diff(fpr) * (recall[1:] + recall[:-1]) / 2)))


def score_case(row, arrays, native, rule, target, channels, pixels, positives, classes):
    method, part, building = row["method"], row["split"], row["building_id"]
    threshold = float(row["threshold"])
    if threshold != rule["threshold"] or (not native and rule["selection_split"] != "val"):
        raise ValueError(f"Не совпадает правило решения · {method}")
    score = arrays[row["score_key"]]
    known = target != 255
    values = score[known]
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError(f"Недопустимая карта · {method}")
    if native:
        prediction = arrays["native_prediction"]
        if prediction.dtype != bool or not np.array_equal(prediction[known], values):
            raise ValueError(f"Исходная бинарная маска не совпадает с картой · {method}")
    else:
        prediction = score > np.float32(threshold)
    tp = int(np.count_nonzero(prediction & (target == 1)))
    fp = int(np.count_nonzero(prediction & (target == 0)))
    changed = int((target == 1).sum())
    tn = values.size - changed - fp
    counts = dict(tp=tp, fp=fp, fn=changed - tp, tn=tn)
    if any(int(row[k]) != v for k, v in counts.items()):
        raise ValueError(f"Маска не воспроизводит cases.csv · {method} · {row['case_id']}")
    hits = np.bincount(channels[prediction.ravel()[pixels]], minlength=len(positives))
    classes.add(method, part, building, positives, hits, fp, tn)
    detail = dict(method=method, split=part, building=building, case_id=row["case_id"],
                  decision="native" if native else "score", threshold=None if native else threshold,
                  **counts, known_pixels=values.size, **_metrics(counts))
    if not changed:
        detail.update(f1=None, iou=None, precision=None, recall=None)
    detail.update(dict.fromkeys((*DISTRIBUTION, "minimum", "maximum", "next_threshold")))
    if values.size:
        detail.update(predicted_pct=100 * (tp + fp) / values.size, target_pct=100 * changed / values.size)
    if not native:
        if 0 < changed < values.size:
            detail["ap"], detail["roc_auc"] = ranking(values, target[known])
        upper = None
        if part != "test":
            upper = next((x["threshold"] for x in rule["curve"] if x["threshold"] > threshold), None)
        detail["next_threshold"] = upper
        if values.size:
            detail.update(minimum=float(values.min()), maximum=float(values.max()))
            detail.update(zip(QUANTILES, np.quantile(values, [.05, .50, .95, .99]).tolist()))
            for label, key in enumerate(("p50_stable", "p50_change")):
                subset = score[target == label]
                if subset.size:
                    detail[key] = float(np.median(subset))
            if upper is not None:
                detail["next_pct"] = 100 * float(np.mean(values > np.float32(upper)))
    return detail


def analyze(out, targets, parts, *, refine=False):
    record = read_json(targets / "run.json")
    index = read_json(artifact(targets, record, "index.json", {}))
    contract = index["contract"]
    if (not contract.get("coco_background") or record["status"] != "completed"
            or record["kind"] != "crop_annotation_targets"):
        raise ValueError(f"Нужны завершённые маски с фоном COCO · {targets}")
    categories = [contract["categories"][i] for i in contract["target_channels"]]
    events = {e["dataset_crop_id"]: e for e in index["events"] if e["split"] in parts}
    runs, groups, skipped, excluded = saved_cases(out, targets, parts, events, categories)
    classes, details = ClassReport(categories), []
    curves = defaultdict(lambda: Calibration("val"))
    for key, rows in tqdm(groups.items(), desc="Проверка сохранённых карт", unit="пар"):
        event = events[key]
        path = artifact(targets, record, event["target_path"], {})
        with np.load(path, allow_pickle=False) as arrays:
            target, layers = arrays["target"], arrays["class_targets"]
            if arrays["category_ids"].tolist() != [c["id"] for c in categories]:
                raise ValueError(f"Изменился порядок классов · {key}")
        channels, pixels = np.nonzero(layers.reshape(len(categories), -1) == 1)
        positives = np.bincount(channels, minlength=len(categories))
        by_map = defaultdict(list)
        for name, row in rows:
            by_map[name, row["score_path"]].append(row)
        for (name, relative), variants in by_map.items():
            folder, run, native, cuts = runs[name]
            path = artifact(folder, run, relative, {})
            with np.load(path, allow_pickle=False) as archive:
                for row in variants:
                    if row["score_sha256"] != run["artifact_sha256"][relative]:
                        raise ValueError(f"Не совпадает хеш карты · {path}")
                    rule = cuts[row["method"]]["real"]
                    details.append(score_case(row, archive, native, rule, target, channels,
                                              pixels, positives, classes))
                    if refine and row["split"] == "val" and not native:
                        method = row["method"]
                        counts = _counts(archive[row["score_key"]], target, calibration_grid(method))
                        curves[method].add(dict(split="val", building_id=row["building_id"],
                                                nuisance_kind="identity"), counts)
    choices = {m: values.choose(calibration_grid(m), refine=not m.startswith("rscd_"))
               for m, values in curves.items() if values.f1 and values.fpr}
    return details, classes.rows(), skipped, choices, excluded


def summarize(details):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in details:
        grouped[row["split"], row["method"]][row["building"]].append(row)
    results = []
    for (part, method), buildings in sorted(grouped.items()):
        crops = [r for rows in buildings.values() for r in rows if r["known_pixels"]]
        sample = next(iter(buildings.values()))[0]
        summary = dict(split=part, method=method, decision=sample["decision"],
                       threshold=sample["threshold"], next_threshold=sample["next_threshold"],
                       known_pairs=len(crops), pairs=sum(map(len, buildings.values())),
                       empty=sum(r["predicted_pct"] == 0 for r in crops),
                       full=sum(r["predicted_pct"] == 100 for r in crops),
                       minimum=min((r["minimum"] for r in crops if r["minimum"] is not None), default=None),
                       maximum=max((r["maximum"] for r in crops if r["maximum"] is not None), default=None))
        for key in (*DISTRIBUTION, *METRICS):
            summary[key] = mean(mean(r[key] for r in rows) for rows in buildings.values())
        results.append(summary)
    return results


def display(out, details, classes, skipped, choices, excluded, smoke):
    summary = summarize(details)
    page = [report.STYLE, "<h1>Пары с опорным снимком · диагностика CD</h1>",
            "<p>Короткий прогон для проверки расчётов. Данных недостаточно для выбора метода.</p>" if smoke else "",
            "<p>Порог и предсказания восстановлены по сохранённому запуску. "
            "Для готовых масок AnyChange и GeSCF показана одна точка Recall и FPR. "
            "Для непрерывных карт порог выбран на VAL. TEST открывается отдельно.</p>"]
    if skipped:
        page.append("<p>Не завершены · " + report.escape(", ".join(skipped)) + "</p>")
    if excluded:
        note = (f"Из общей диагностики исключено {excluded} пар TRAIN без эталона AnomalyDINO TRAIN. "
                "Оценки на VAL и исходные отчёты методов сохранены.")
        page.append(f"<p>{note}</p>")
        print(note)
    if choices:
        rows = []
        filename = PREFIX + "val-curves.csv"
        with (out / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["method", "threshold", "f1", "fpr", "selected"])
            print("\nVAL · подбор по сохранённым картам · исходные результаты сохранены")
            for name, rule in sorted(choices.items()):
                old = next(r for r in summary if r["split"] == "val" and r["method"] == name)
                for point in rule["curve"]:
                    selected = point["threshold"] == rule["threshold"]
                    writer.writerow([name, point["threshold"], point["f1"], point["fpr"], int(selected)])
                    if selected:
                        rows.append({"Метод": name, "Порог исходный": old["threshold"], "F1 исходный": old["f1"],
                                     "Порог VAL": point["threshold"], "F1 VAL": point["f1"], "FPR VAL": point["fpr"]})
                        print(f"{name:<25} {old['threshold']:.6g} → {point['threshold']:.6g} · "
                              f"F1 {old['f1']:.4f} → {point['f1']:.4f} · FPR {point['fpr']:.4f}")
        page.extend(["<h2>Проверка порогов VAL по сохранённым картам</h2>",
                     "<p>Основная сетка 0,01, уточнение с шагом 0,001 в пределах ±0,01. "
                     "У RSCD своя сетка. Пороги исходного запуска и его маски сохранены.</p>",
                     report.table(rows, list(rows[0])), f'<a href="{filename}">Кривые F1 и FPR</a><br>'])
    for label, rows in (("scores", summary), ("pairs", details), ("classes", classes)):
        filename = PREFIX + label + ".csv"
        path = out / filename
        temp = path.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)
        page.append(f'<a href="{filename}">{label}.csv</a>　')
    page.append("<p>Площади в процентах известных пикселей. Пустые и сплошные маски считаются на этой же области. "
                "Средние сначала по кропам здания, затем по зданиям. Перекрытия кропов учитываются повторно. "
                "Минимум и максимум по всем известным пикселям, процентили усреднены по кропам и зданиям. "
                "В столбце «След. %» показана площадь выше следующей точки сетки без смены решения. "
                "Для AP и ROC-AUC учитываются непрерывные карты на кропах с обоими классами пикселей.</p>")
    for part in ("val", "test", "train"):
        rows = [r for r in summary if r["split"] == part]
        if not rows:
            continue
        page.append(f"<h2>{part.upper()}</h2>")
        masks, ranges = [], []
        print(f"\n{part.upper()} · известные пиксели · среднее по зданиям")
        print("Метод                     Порог    COCO %  Прогноз %  Recall     FPR   Пусто  Всё"
              "   P50        P99       След. %")
        for r in rows:
            v = {k: ("—" if x is None else f"{x:.6g}") for k, x in r.items() if not isinstance(x, str)}
            cut = "маска" if r["decision"] == "native" else v["threshold"]
            print(f"{r['method']:24} {cut:>8} {v['target_pct']:>8} {v['predicted_pct']:>10}"
                  f" {v['recall']:>8} {v['fpr']:>8} {r['empty']:6} {r['full']:4}"
                  f" {v['p50']:>10} {v['p99']:>10} {v['next_pct']:>9}")
            masks.append({"Метод": r["method"], "Порог": cut, "С разметкой": f"{r['known_pairs']}/{r['pairs']}",
                          "COCO %": r["target_pct"], "Прогноз %": r["predicted_pct"], "Recall": r["recall"],
                          "FPR": r["fpr"], "Precision": r["precision"], "F1": r["f1"],
                          "AP": r["ap"], "ROC-AUC": r["roc_auc"], "Пусто": r["empty"], "Сплошь": r["full"]})
            if r["decision"] != "native":
                ranges.append({"Метод": r["method"], "Min": v["minimum"], "P05": v["p05"],
                               "P50": v["p50"], "P95": v["p95"], "P99": v["p99"],
                               "Max": v["maximum"], "P50 стаб.": v["p50_stable"],
                               "P50 изм.": v["p50_change"], "Порог": cut,
                               "След. порог": v["next_threshold"], "След. %": v["next_pct"]})
        page.append(report.table(masks, list(masks[0])))
        for r in rows:
            if not r["known_pairs"]:
                continue
            if r["full"] == r["known_pairs"] or r["empty"] == r["known_pairs"]:
                flag = "все известные пиксели отмечены как изменившиеся" if r["full"] else "все маски пустые"
                page.append(f"<p><b>{report.escape(r['method'])}</b> · {flag}. Пар с разметкой {r['known_pairs']}.</p>")
        if ranges:
            page.append(report.table(ranges, list(ranges[0])))
        page.append(report.class_table([r for r in classes if r["split"] == part], "кропы"))
    path = out / (PREFIX + "diagnostics.html")
    path.write_text("".join(page) + "</html>", encoding="utf-8")
    print("\nДиагностика", path)
    return path


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, default=Path.home() / "Facade_Change_Benchmark")
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--smoke-extensions", action="store_true", help="Сохранённые карты расширений")
    source.add_argument("--smoke-epoch", action="store_true", help="Сохранённые карты короткой эпохи")
    source.add_argument("--test", action="store_true", help="Только готовый TEST с зафиксированным VAL")
    cli.add_argument("--open", action="store_true", help="Открыть отчёт в браузере")
    cli.add_argument("--refine", action="store_true", help="Проверить пороги на VAL по сохранённым картам")
    args = cli.parse_args(argv)
    if args.refine and args.test:
        cli.error("--refine доступен только на VAL")
    dataset = args.root.expanduser().resolve() / "pipeline_full"
    cd = dataset / "cd"
    out, targets = cd / gate.DEV, cd / "training/targets"
    try:
        if not cd.is_dir():
            raise ValueError(f"Нет каталога CD · {cd}")
        with gate.policy(args.test), cache_lock(cd):
            if args.smoke_extensions:
                out /= importlib.import_module(".2026-12-29_cd_extensions", __package__).SMOKE
            elif args.smoke_epoch:
                from .cd_dino_variants_and_rscd_finetuning import EPOCH_DIR
                out /= EPOCH_DIR
            elif args.test:
                plan, out = gate.locked(dataset)
                if read_json(out / gate.LOCK) != plan:
                    raise ValueError("Для этого TEST сохранены другие настройки VAL")
                targets = out / "targets"
            else:
                out = gate.development(dataset)
            path = display(out, *analyze(out, targets, gate.parts(), refine=args.refine),
                           args.smoke_epoch or args.smoke_extensions)
        if args.open:
            importlib.import_module(".2026-12-28_class_balance", __package__).open_gallery(path)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        cli.error(str(exc))
    return 0
