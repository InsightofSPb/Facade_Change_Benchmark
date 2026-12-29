"""Select the 5% history classifiers, retain threshold comparisons and record current VAL results."""
from __future__ import annotations

import argparse
import csv
import importlib
import json
from pathlib import Path
import shutil
import tempfile

from .alignment_session import artifact
from .history_features import cache_lock
from .io import read_json, sha256

thresholds = importlib.import_module(".2026-12-29_classifier_thresholds", __package__)
history = importlib.import_module(".2026-12-28_cd_history", __package__)
check = history.cd.check
REPORT = "2026-12-29-history-results.md"


def comparison(cd, name):
    prefix = thresholds.PREFIX + "-fit-"
    if name and len(name) == 12:
        name = prefix + name
    choices = [p for p in cd.glob(prefix + "*") if p.is_dir() and (not name or p.name == name)]
    check(len(choices) == 1, "Укажите один каталог сравнения через --from-run ИМЯ_КАТАЛОГА")
    fit = choices[0]
    check(fit.resolve() == fit and (fit / "models/5pct").resolve() == fit / "models/5pct",
          "Ожидается локальный каталог эксперимента без перенаправлений")
    run = read_json(fit / "run.json")
    config = run["config"]
    check(run["status"] == "completed" and config["kind"] == "classifier_thresholds"
          and config["splits"] == ["train", "val"] and config["per_mille"] == list(thresholds.PER_MILLE)
          and "retrained" in config["scenarios"] and config["labels"] == sha256(cd / "labels/run.json"),
          "Нужен полный запуск шести порогов с теми же масками TRAIN и VAL")
    contract = read_json(artifact(fit, run, "experiment_contract.json", {}))
    check(contract["original_min_pixels"] == 8 and contract["test_used"] is False,
          "Исходное правило этого эксперимента отличается от 8 пикселей")
    for suffix in (".html", "-events.csv", "-balance.csv", "-val.csv"):
        artifact(fit, run, thresholds.PREFIX + suffix, {})
    for t in thresholds.PER_MILLE:
        artifact(fit, run, f"models/{t/10:g}pct/models.json", {})
    return fit, config


def trained_epochs(folder):
    epochs = {}
    log = folder / "events.jsonl"
    if log.is_file():
        with log.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event.get("event_type") in {"epoch_completed", "spatial_epoch"}:
                    name = event["model"]
                    epochs[name] = max(epochs.get(name, 0), event["epoch"])
    return epochs


def results(cd, fit):
    folder = fit / "models/5pct"
    args = ["--models", *thresholds.history.MODELS]
    models = history.check_models(cd, "classifiers", args, folder=folder)
    check(models.get("area_per_mille") == 50, "Нужны веса, обученные с порогом 5%")
    record, bundle, splits, _ = thresholds.balance.load_events(cd, folder=folder)
    scores = thresholds.balance.validation_scores(folder, record, bundle, splits["val"])
    spatial = history.check_models(cd, "spatial", [])
    metrics = read_json(cd / "spatial/metrics.json")
    run = read_json(cd / "spatial/run.json")
    lines = ["# Истории фасадов · результаты на VAL", "",
             "Все 11 классов COCO. Переходы между годами, без аугментаций. TEST не использован.",
             "Результаты после выбора эпохи и калибровки на VAL. Здания имеют равный вес.", "",
             "## Классификаторы", "",
             "Метка 1 при изменении не менее 5% известных пикселей. "
             "Метка 0 означает долю ниже порога. Разметка отражает расхождение масок COCO.", ""]
    for part, events in splits.items():
        n = len(events)
        count = sum(r["label"] for r in events)
        buildings = len({r["building_id"] for r in events})
        lines.append(f"- {part.upper()} · {buildings} зданий · {n} событий · метка 1 у {count} ({count/n:.2%})")
    lines += ["", f"Лимит FPR на VAL {bundle['fpr_budget']:.1%}. FP и FN приведены в событиях.", "",
              "| Модель | Параметры | Эпох пройдено | Выбрана эпоха | Порог модели | AP 1 | AP 0 | ROC-AUC | F1 | Recall | FPR | FP | FN |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    epochs = trained_epochs(folder)
    with (fit / (thresholds.PREFIX + "-val.csv")).open(encoding="utf-8-sig", newline="") as stream:
        saved = {r["model"]: r for r in csv.DictReader(stream)
                 if r["scenario"] == "retrained" and float(r["area_pct"]) == 5}
    for name, ap, negative, recall, fpr, fp, fn in scores:
        item, row = models["models"][name], saved[name]
        check(float(row["threshold"]) == item["threshold"] and int(row["fp"]) == fp and int(row["fn"]) == fn,
              f"Прогнозы VAL не совпадают с таблицей · {name}")
        lines.append(f"| {name} | {item['parameters']} | {epochs.get(name, '—')} "
                     f"| {item['best_epoch']} | {item['threshold']:.8f} | {ap:.5f} | {negative:.5f} "
                     f"| {float(row['roc_auc']):.5f} | {float(row['f1']):.5f} | {recall:.2%} | {fpr:.2%} | {fp} | {fn} |")
    counts = run["summary"]
    lines += ["", "## Пространственные модели", "",
              f"TRAIN · {counts['train_events']} переходов. VAL · {counts['val_events']} переходов.",
              "Попиксельные маски. Порог площади 5% к ним не применяется.", "",
              "| Модель | Параметры | Эпох пройдено | Выбрана эпоха | F1 по классам | Бинарный F1 |",
              "|---|---:|---:|---:|---:|---:|"]
    epochs = trained_epochs(cd / "spatial")
    for item in spatial["models"]:
        name = item["name"]
        values = metrics[name]
        check(item["spec"]["target_channels"] == 11 and values == read_json(cd / "spatial" / name / "val_metrics.json"),
              f"Проверьте метрики и набор классов · {name}")
        lines.append(f"| {name} | {item['parameters']} | {epochs.get(name, '—')} "
                     f"| {item['best_epoch']} | {values['classes']['primary']['f1']:.5f} "
                     f"| {values['binary']['primary']['f1']:.5f} |")
    lines += ["", "## Источники", "", f"- Сравнение порогов · {fit.name}",
              f"- Классификаторы · {record['run_id']} · models/5pct",
              f"- Пространственные модели · {run['run_id']} · spatial",
              "- Исходные прогнозы для 8 пикселей сохранены вместе со сравнением порогов.", ""]
    for path in (fit / "run.json", folder / "models.json", cd / "spatial/models.json",
                 cd / "spatial/metrics.json", cd / "features/index.json", cd / "labels/index.json"):
        lines.append(f"- {path.relative_to(cd)} · SHA-256 {sha256(path)}")
    return "\n".join(lines) + "\n"


def old_weights(folder, expected):
    check(folder.is_dir() and folder.resolve() == folder and sha256(folder / "run.json") == expected,
          f"Каталог не соответствует исходным классификаторам сравнения · {folder}")
    run = read_json(folder / "run.json")
    bundle = read_json(artifact(folder, run, "models.json", {}))
    names = {f"{model}_{mode}" for model in thresholds.history.MODELS for mode in ("none", "gaps")}
    check(run["status"] == "completed" and not bundle.get("area_per_mille") and set(bundle["models"]) == names,
          "Очистка разрешена только для исходного набора из 12 классификаторов")
    weights = []
    for name in sorted(names):
        artifact(folder, run, f"{name}/val_predictions.npz", {})
        for file in ("last.pth", "best.pth"):
            relative = f"{name}/{file}"
            path = folder / relative
            check(path.resolve() == path, f"Нельзя удалять вес по ссылке · {path}")
            if path.exists():
                artifact(folder, run, relative, {})
                weights.append(relative)
    return weights


def finalize(cd, name, apply):
    fit, config = comparison(cd, name)
    selected = fit / "models/5pct"
    current = cd / "classifiers"
    baseline = fit / thresholds.BASELINE
    if current.is_symlink():
        check(current.resolve(strict=True) == selected, "В classifiers уже выбрана другая модель")
    elif current.exists():
        check(not baseline.exists() and not baseline.is_symlink(), f"Каталог уже занят · {baseline}")
        check(not any((cd / folder).exists() for folder in ("classifiers-eval", "classifiers-eval-test")),
              "Уже есть оценка исходных классификаторов. Сначала отделите её от новой оценки.")
    original = current if current.is_dir() and not current.is_symlink() else baseline
    weights = old_weights(original, config["classifiers"])
    smoke = cd / history.base.EPOCH_DIR
    check(not smoke.is_symlink(), f"Очистка по ссылке запрещена · {smoke}")
    if smoke.exists():
        marker = smoke / "2026-12-28-pipeline.json"
        check(smoke.is_dir() and not smoke.is_mount() and marker.is_file() and not marker.is_symlink()
              and read_json(marker).get("smoke_epoch") is True,
              f"Не удалось подтвердить, что это пробный прогон · {smoke}")
    report = results(cd, fit)
    destination = cd / REPORT
    check(not destination.is_symlink() and (not destination.exists() or destination.read_text("utf-8") == report),
          f"Сводка с другим содержимым уже существует · {destination}")
    print("Классификаторы · 5% ·", selected)
    print("Сравнение порогов и исходные прогнозы остаются ·", fit)
    print("К удалению · файлов весов на 8 пикселях", len(weights))
    if smoke.exists():
        print("К удалению · пробная эпоха", smoke)
    if not apply:
        print("План без изменений. Для фиксации результатов и очистки добавьте --apply.")
        return

    # Publish the summary and switch the model path before retiring any weights.
    if not destination.exists():
        with tempfile.NamedTemporaryFile(dir=cd, prefix=REPORT, mode="w", encoding="utf-8", delete=False) as stream:
            stream.write(report)
        Path(stream.name).replace(destination)
    if not current.is_symlink():
        if original == current:
            current.rename(baseline)
        try:
            current.symlink_to(selected.relative_to(cd), target_is_directory=True)
        except OSError:
            if not current.exists() and not current.is_symlink():
                baseline.rename(current)
            raise
    check(thresholds.selected_fit(cd) == fit, "Не удалось подключить выбранные веса")
    for relative in weights:
        (baseline / relative).unlink()
    if smoke.exists():
        shutil.rmtree(smoke)
    print("Удалено файлов весов на 8 пикселях", len(weights))
    print("Результаты VAL ·", destination)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, default=Path.home() / "Facade_Change_Benchmark")
    cli.add_argument("--from-run", help="Имя каталога сравнения или его 12-значный идентификатор")
    cli.add_argument("--apply", action="store_true", help="Выбрать 5%%, сохранить результаты и удалить старые веса и smoke")
    args = cli.parse_args(argv)
    cd = args.root.expanduser().resolve() / "pipeline_full/cd"
    try:
        check(cd.is_dir() and cd.resolve() == cd, f"Нужен локальный каталог результатов · {cd}")
        with cache_lock(cd):
            finalize(cd, args.from_run, args.apply)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        cli.error(str(exc))
    return 0
