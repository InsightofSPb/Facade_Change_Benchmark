"""Compare six definitions of a history event on the original classifier cohort."""
from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import time
from urllib.parse import quote

import numpy as np
from tqdm import tqdm

from .alignment_session import artifact
from .history_features import Fingerprints, _inside, digest, progress
from .io import read_json, sha256

balance = importlib.import_module(".2026-12-29_classifier_balance", __package__)
history = balance.history
gallery = importlib.import_module(".gallery.2026-12-29_classifier_thresholds", __package__)
masks = importlib.import_module(".gallery.2026-12-28_coco_changes", __package__)
PER_MILLE = (5, 10, 20, 30, 50, 100)
PREFIX = "2026-12-29-classifier-thresholds"


def weighted_auc(labels, scores, weights):
    """Count positive-negative pairs, assigning tied scores half a win."""
    _, group = np.unique(scores, return_inverse=True)
    pos = np.bincount(group, weights=weights * labels)
    neg = np.bincount(group, weights=weights * (1 - labels))
    total = pos.sum() * neg.sum()
    return float(pos @ (np.cumsum(neg) - neg / 2) / total) if total else None


def compare(splits, omitted, predictions, fitted, budget):
    balances, metrics = [], []
    for part, rows in splits.items():
        weights = history.building_weights(rows)
        original = np.array([r["label"] for r in rows])
        for i, area in enumerate((None, *PER_MILLE)):
            labels = np.array([r["levels"][i] for r in rows])
            positive = int(labels.sum())
            baseline = float(np.average(labels, weights=weights))
            rule = dict(rule="original" if i == 0 else "area", area_pct=area / 10 if area else None)
            balances.append(dict(**rule, split=part, events=len(rows), skipped=omitted[part],
                                 positive=positive, negative=len(rows) - positive,
                                 positive_pct=100 * positive / len(rows),
                                 relabelled=int((original != labels).sum()),
                                 constant_ap=baseline if positive else None,
                                 constant_negative_ap=1 - baseline if positive < len(rows) else None))
            if part != "val":
                continue
            samples = [dict(building_id=r["building_id"], label=int(y)) for r, y in zip(rows, labels)]
            for name, (old_scores, old_cutoff) in predictions.items():
                variants = {"fixed": (old_scores, old_cutoff)}
                if area and fitted:
                    variants["recalibrated"] = old_scores, history.select_threshold(samples, old_scores, budget)
                    variants["retrained"] = fitted[area][name]
                old_fn = (old_scores < old_cutoff) & (original == 1)
                for scenario, (scores, cutoff) in variants.items():
                    values = history.metric_values(samples, scores, cutoff, weights)
                    pred = scores >= cutoff
                    tp = weights @ (pred & (labels == 1))
                    denom = weights @ pred + weights @ labels
                    metrics.append(dict(
                        **rule, scenario=scenario, model=name, **values,
                        negative_ap=history.average_precision(1 - labels, 1 - scores.astype(float), weights),
                        roc_auc=weighted_auc(labels, scores, weights),
                        f1=float(2 * tp / denom) if denom else None,
                        fp=int((pred & (labels == 0)).sum()), fn=int((~pred & (labels == 1)).sum()),
                        original_fn_below=int((old_fn & (labels == 0)).sum())))
    return balances, metrics


def frames(data, event, year, out):
    paths = []
    for obs in data.tracks[event["track_id"]]["observations"]:
        if obs["year"] == year:
            path = _inside(data.history_root, obs["rgb"])
            data.fingerprints.add(path, obs["rgb_sha256"])
            paths.append(quote(Path(os.path.relpath(path, out)).as_posix()))
    if not paths:
        raise ValueError(f"Нет снимка для события {event['event_id']} за {year}")
    return paths


def collect(cd, out, data, record, index, splits, predictions):
    """Join by event ID, retaining the validated VAL order for the saved probabilities."""
    targets = {r["event_id"]: r for r in index["events"] if r["split"] in splits}
    samples = {r["event_id"]: r for r in data.samples}
    fields = ("track_id", "prefix_sha256", "split", "building_id", "view_id", "previous_year", "current_year")
    cases = []
    for part, rows in splits.items():
        for j, row in enumerate(progress(rows, f"Маски историй · {part.upper()}")):
            key = row["event_id"]
            event, sample = targets[key], samples[key]
            if (any(event[k] != sample[k] or str(event[k]) != row[k] for k in fields)
                    or event["label"] != row["label"] or event["target_sha256"] != row["target_sha256"]):
                raise ValueError(f"Метка, маска или история не совпадает с выборкой · {key}")
            path = artifact(cd / "labels", record, event["target_path"], data.fingerprints.files)
            with np.load(path, allow_pickle=False) as arrays:
                target = arrays["target"]
            known = int((target != 255).sum())
            changed = int((target == 1).sum())
            if (data.fingerprints.files[str(path)] != event["target_sha256"]
                    or target.ndim != 2 or not known or known != event["known_pixels"]
                    or changed != event["changed_pixels"] or int((target == 0).sum()) != known - changed):
                raise ValueError(f"Повреждена маска или неверное число пикселей · {key}")
            # Never round ratios for decisions. Excluded events do not enter any scenario.
            row["levels"] = [row["label"], *(history.area_label(changed, known, t) for t in PER_MILLE)]
            cases.append(dict(
                event_id=key, split=part, building_id=event["building_id"], view_id=event["view_id"],
                track_id=event["track_id"], previous_year=event["previous_year"], current_year=event["current_year"],
                changed_pixels=changed, known_pixels=known, unknown_pixels=target.size - known,
                area_pct=100 * changed / known, levels=row["levels"], changed_categories=event["changed_categories"],
                before=frames(data, event, event["previous_year"], out),
                after=frames(data, event, event["current_year"], out), mask=masks.mask_layer(target),
                scores={name: float(values[j]) for name, (values, _) in predictions.items()} if part == "val" else {}))
    return cases


def fit_areas(store, cd, settings, source, splits, fp):
    """Run the same trainer in six isolated directories. Resume only matching runs."""
    expected = {f"{model}_{mode}" for model in history.MODELS for mode in ("gaps", "none")}
    names = {f"{model}_{mode}" for model in settings["models"] for mode in settings["time_modes"]}
    networks = Path(history.__file__).with_name("2026-10-25_temporal_networks.py")
    if (names != expected or set(source["models"]) != expected or settings.get("timing_sample")
            or settings["seed"] != source["seed"] or settings["fpr"] != source["fpr_budget"]
            or sha256(networks) != source["networks_sha256"]):
        raise ValueError("Нужен исходный полный запуск 12 классификаторов с той же архитектурой")
    for part, rows in splits.items():
        for i, area in enumerate(PER_MILLE, 1):
            if {r["levels"][i] for r in rows} != {0, 1}:
                raise ValueError(f"{part.upper()} · {area/10:g}% · для обучения и калибровки нужны оба класса")

    fitted = {}
    with tqdm(total=len(expected) * len(PER_MILLE), unit="мод.", dynamic_ncols=True) as bar:
        for i, area in enumerate(PER_MILLE, 1):
            start = time.monotonic()
            label = f"{area/10:g}%"
            bar.set_description(f"Классификаторы · {label}")
            folder = store.out / "models" / f"{area/10:g}pct"
            cohort = digest([(part, r["event_id"], r["levels"][i])
                             for part, rows in splits.items() for r in rows])
            config = dict(settings, features=str(cd / "features"), labels=str(cd / "labels/labels.csv"),
                          out=str(folder), device="cuda:0", area_per_mille=area, event_labels_sha256=cohort)
            path = folder / "run.json"
            complete = path.is_file() and read_json(path)["status"] == "completed"
            if complete:
                bar.update(len(expected))
            else:
                history.train_models(argparse.Namespace(**config, resume=folder.exists()), progress=bar)
            run = read_json(path)
            fp.add(path)
            bundle = read_json(artifact(folder, run, "models.json", fp.files))
            if (run["status"] != "completed" or run["config"] != config or bundle["test_used"]
                    or bundle["area_per_mille"] != area or bundle["event_labels_sha256"] != cohort
                    or set(bundle["models"]) != expected
                    or any(bundle[k] != source[k] for k in ("seed", "fpr_budget", "networks_sha256",
                                                            "feature_index_sha256", "labels_sha256"))):
                raise ValueError(f"Другая выборка или настройки классификаторов · {folder}")
            for name, info in bundle["models"].items():
                if (info["spec"] != source["models"][name]["spec"]
                        or run["artifact_sha256"][info["checkpoint"]] != info["checkpoint_sha256"]):
                    raise ValueError(f"Изменилась модель · {name} · {folder}")
                artifact(folder, run, info["checkpoint"], fp.files)
            val = [dict(r, label=r["levels"][i]) for r in splits["val"]]
            fitted[area] = {name: (scores, metric["threshold"]) for name, scores, metric in
                            balance.validated_predictions(folder, run, bundle, val, fp.files)}
            elapsed = time.monotonic() - start
            store.event("area_completed", area_per_mille=area, reused=complete, seconds=elapsed,
                        training_run=run["run_id"], models_sha256=run["artifact_sha256"]["models.json"])
            bar.write(f"{label} · {'из кэша' if complete else 'обучено'} {len(expected)} · {elapsed:.1f} с")
    return fitted


def export_events(path, cases, models, fitted):
    fields = ("event_id", "split", "building_id", "view_id", "track_id", "previous_year", "current_year",
              "changed_pixels", "known_pixels", "unknown_pixels", "area_pct", "changed_categories")
    labels = ["original", *(f"label_{t / 10:g}pct" for t in PER_MILLE)]
    probabilities = [f"probability_{name}" for name in models]
    new_columns = [f"probability_{name}_{t/10:g}pct" for t in fitted for name in models]
    val = (case for case in cases if case["split"] == "val")
    for j, case in enumerate(val):
        case["fitted"] = [{name: float(group[name][0][j]) for name in models} for group in fitted.values()]
    rows = ({**case, **dict(zip(labels, case["levels"])),
             **{f"probability_{name}": score for name, score in case["scores"].items()},
             **dict(zip(new_columns, (group[name] for group in case.get("fitted", []) for name in models)))}
            for case in cases)
    history.write_csv(path, rows, (*fields, *labels, *probabilities, *new_columns))


def report(cd, *, train=False):
    run, bundle, splits, omitted = balance.load_events(cd)
    label_dir = cd / "labels"
    record = read_json(label_dir / "run.json")
    if record["status"] != "completed":
        raise ValueError("Нужны завершённые маски историй в pipeline_full/cd/labels")
    config = dict(kind="classifier_thresholds", per_mille=list(PER_MILLE), splits=list(splits),
                  classifiers=sha256(cd / "classifiers/run.json"), labels=sha256(label_dir / "run.json"),
                  code=[sha256(m.__file__) for m in (balance, history, gallery, masks)] + [sha256(__file__)])
    config["scenarios"] = ["fixed", "recalibrated", "retrained"] if train else ["fixed"]
    tag = "fit-" if train else ""
    out = cd / f"{PREFIX}-{tag}{digest(config)[:12]}"
    page = f"{PREFIX}.html"
    if (out / "run.json").is_file():
        saved = read_json(out / "run.json")
        if saved["status"] == "completed":
            checked = {}
            for name in ("balance", "val", "events"):
                artifact(out, saved, f"{PREFIX}-{name}.csv", checked)
            contract = read_json(artifact(out, saved, "experiment_contract.json", checked))
            inputs = Fingerprints()
            inputs.files.update(contract["inputs"])
            inputs.verify()
            return artifact(out, saved, page, checked), saved["summary"]["balance"]
    store = history.HistoryRun(out, config, resume=out.exists())
    try:
        data = history.load_histories(cd / "features", ("train", "val"), bundle["min_years"])
        fp = data.fingerprints
        fp.add(data.index_path, bundle["feature_index_sha256"])
        fp.add(cd / "classifiers/run.json", config["classifiers"])
        for name in ("models.json", "experiment_contract.json"):
            artifact(cd / "classifiers", run, name, fp.files)
        fp.add(label_dir / "run.json", config["labels"])
        fp.add(artifact(label_dir, record, "labels.csv", fp.files), bundle["labels_sha256"])
        index = read_json(artifact(label_dir, record, "index.json", fp.files))
        if (index["kind"] != "history_annotation_targets" or not index["contract"].get("coco_background")
                or index["feature_index_sha256"] != bundle["feature_index_sha256"]):
            raise ValueError("Нужны исходные маски COCO и признаки из того же запуска cd-history")
        request = read_json(artifact(label_dir, record, "request.json", fp.files))
        predictions = {name: (scores, metrics["threshold"]) for name, scores, metrics in
                       balance.validated_predictions(cd / "classifiers", run, bundle, splits["val"], fp.files)}
        cases = collect(cd, out, data, record, index, splits, predictions)
        settings = read_json(artifact(cd / "classifiers", run, "request.json", fp.files))
        store.contract(dict(inputs=fp.files, original_min_pixels=request.get("min_changed_pixels"),
                            rule="changed_pixels / known_pixels >= percentage / 100",
                            cohort="original eligible events", scenarios=config["scenarios"],
                            fpr_budget=bundle["fpr_budget"], test_used=False))
        fitted = fit_areas(store, cd, settings, bundle, splits, fp) if train else {}
        balances, metrics = compare(splits, omitted, predictions, fitted, bundle["fpr_budget"])
        history.write_csv(out / f"{PREFIX}-balance.csv", balances, list(balances[0]))
        history.write_csv(out / f"{PREFIX}-val.csv", metrics, list(metrics[0]))
        export_events(out / f"{PREFIX}-events.csv", cases, predictions, fitted)
        payload = dict(areas=[t / 10 for t in PER_MILLE], original=request.get("min_changed_pixels"),
                       scenarios=config["scenarios"], budget=bundle["fpr_budget"],
                       models=list(predictions), balance=balances, metrics=metrics, cases=cases, prefix=PREFIX)
        (out / page).write_text(gallery.render(payload), encoding="utf-8")
        history.finish_run(store, data, dict(balance=balances, models=list(predictions), test_used=False))
    except BaseException as exc:
        store.finish("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        raise
    finally:
        store.close()
    return out / page, balances


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("mode", choices=("gallery", "train"))
    cli.add_argument("--root", type=Path, default=Path.home() / "Facade_Change_Benchmark")
    cli.add_argument("--open", action="store_true", help="Открыть графики и галерею в браузере")
    args = cli.parse_args(argv)
    try:
        page, balances = report(args.root.expanduser().resolve() / "pipeline_full/cd", train=args.mode == "train")
        print("Порог        Часть   Событий   Метка 1   Метка 0   Доля 1  Смена метки  Пропуск")
        for r in sorted(balances, key=lambda x: x["area_pct"] or 0):
            label = f"{r['area_pct']:g}%" if r["area_pct"] else "Исходный"
            print(f"{label:12} {r['split'].upper():5} {r['events']:8} {r['positive']:9} {r['negative']:9}"
                  f" {r['positive_pct']:7.2f}% {r['relabelled']:12} {r['skipped']:8}")
        print("Графики и галерея", page)
        print("Таблицы CSV", page.parent)
        if args.open:
            importlib.import_module(".2026-12-28_class_balance", __package__).open_gallery(page)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        cli.error(str(exc))
    return 0
