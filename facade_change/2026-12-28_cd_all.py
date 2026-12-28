"""Sequential diagnostic CD on the reviewed subset, using existing workflow backends."""
from __future__ import annotations

import argparse
import csv
import html
import importlib
import subprocess
import sys
from pathlib import Path

from .alignment_session import artifact, load_session
from .history_features import cache_lock, digest
from .io import read_json, sha256, write_json
from .methods.dinov2 import LAYER_MAPS

crops_all = importlib.import_module(".2026-12-28_crops_all", __package__)
compression = importlib.import_module(".2026-12-28_crop_compression", __package__)
rscd = importlib.import_module(".2026-12-28_rscd_setup", __package__)
canonical = importlib.import_module(".research.2026-11-04_history_benchmark", __package__)
check = crops_all.check
REPO = Path(__file__).resolve().parents[1]
PARTS = ("train", "val", "test")
MEASURES = ("f1", "iou", "precision", "recall", "fpr")

# benchmark crops --crops explicitly rejects transfer of these three trained codecs.
UNSUPPORTED = {"arib_bps_abs", "arib_bps_mod256", "bcm_net_rgb"}
SLOW = ("jpegls_abs", "jpegls_mod256", "h264_rgb")
CLASSICAL = {"rgb_diff", "ssim", "zstd_abs", "zstd_mod256", "lzma_abs", "lzma_mod256",
             *SLOW, *compression.METHODS}
ENVIRONMENTS = Path.home() / "miniconda3/envs"
DRIVE = Path("/mnt/d/FacadeModels")
PRIOR = Path.home() / "Semantic_Change_Detection_Comparison"
DEVICE = "cuda:0"


def methods():
    from facade_change.methods.registry import ALL_METHODS

    supported = [m for m in (*ALL_METHODS, *compression.METHODS) if m not in UNSUPPORTED]
    first = ("rgb_diff", "ssim", "lpips", "dinov2", *compression.CODECS, "b11_openzl",
             "semantic_dino", "zstd_abs", "zstd_mod256",
             "lzma_abs", "lzma_mod256", "rscd_cmu", "rscd_diff_cmu", "rscd_pscd")
    order = [m for m in first if m in supported]
    order += [m for m in supported if m not in order and m not in SLOW]
    return order + [m for m in SLOW if m in supported]


def config_sources(data, explicit):
    """Reuse local paths only. No model downloads and no modification of existing configs."""
    from facade_change.benchmark_config import load_method_options

    models = {}
    local = [data / "configs", REPO / "configs"]
    candidates = []
    for folder in local:
        candidates.extend(sorted(folder.glob("*methods*.local.json")))
        candidates.extend(sorted(folder.glob("*models*.local.json")))
    offline = {}
    for index in sorted((DRIVE / "local-pr48").glob("*/*-index.json"), reverse=True):
        paths = read_json(index).get("paths", {})
        for key, path in paths.items():
            if isinstance(path, str) and Path(path).is_file():
                offline.setdefault(key, path)
        if "methods" in offline:
            break
    if "methods" in offline:
        candidates.append(Path(offline["methods"]))
    if explicit:
        candidates.append(explicit.expanduser().resolve(strict=True))
    for path in dict.fromkeys(reversed(candidates)):
        if not path.is_file():
            continue
        if set(read_json(path)) != {"methods"}:
            if explicit and path == explicit.expanduser().resolve():
                raise ValueError(f"В {path} нужен верхний ключ methods")
            continue
        print("Настройки CD", path)
        for method, options in load_method_options(path).items():
            if method in rscd.HEADS:
                # A partial override should not hide local paths in an older config.
                models[method] = {**options, **models.get(method, {})}
            else:
                models.setdefault(method, options)
    defaults = load_method_options(REPO / "configs/methods.example.json")
    return models, defaults, offline, data


def checkpoint(data, filename, paths, offline, key=None):
    local = [Path(p) for p in paths if p]
    if key and key in offline:
        local.append(Path(offline[key]))
    roots = (data / "models", REPO / "models", PRIOR / "competitors_model_weights",
             Path.home() / ".cache/torch/hub/checkpoints", DRIVE / "weights", DRIVE)
    local += [base / filename for base in roots]
    for path in local:
        if path.is_file():
            return str(path)
    for base in (data / "models", DRIVE):
        found = sorted(p for p in base.glob("**/" + filename) if p.is_file())
        if len(found) == 1:
            return str(found[0])
    raise FileNotFoundError(f"Не найден {filename}. Проверьте --methods-config и локальные веса.")


def choose_python(candidates, code):
    messages = []
    for exe in dict.fromkeys(str(p) for p in candidates if p):
        if not Path(exe).is_file():
            continue
        result = subprocess.run([exe, "-s", "-B", "-c", code], cwd=REPO, text=True, capture_output=True)
        if result.returncode == 0:
            if result.stdout.strip():
                print(result.stdout.strip())
            return exe
        messages.append(f"{exe} · {(result.stderr.strip() or str(result.returncode)).splitlines()[-1]}")
    raise RuntimeError("Нет готового Python для этого шага. " + " / ".join(messages))


def workers():
    return [ENVIRONMENTS / name / "bin/python" for name in ("scd_bench", "facade-geoscd", "lposs", "main")]


def options_for(name, sources, manifest, driver):
    configured, defaults, offline, data = sources
    opt = dict(configured.get(name, defaults.get(name, {})))
    for field in ("device", "trust_checkpoint", "dataset_fingerprint", "evaluation_split"):
        opt.pop(field, None)
    if name in CLASSICAL:
        if name in SLOW:
            opt["worker_python"] = driver
        return opt

    def weight(field, filename, key=None):
        opt[field] = checkpoint(data, filename, [opt.get(field), defaults.get(name, {}).get(field)], offline, key)

    def source(field, test):
        values = [opt.get(field), defaults.get(name, {}).get(field)]
        if field == "dino_root":
            values.insert(1, configured.get("dinov2", {}).get("source_root"))
        for path in values:
            if path and (Path(path) / test).exists():
                opt[field] = path
                return
        raise FileNotFoundError(f"{name} · проверьте {field} ({test}) в --methods-config")

    if name == "lpips":
        weight("backbone_checkpoint", "alexnet-owt-7be5be79.pth", "alex")
    elif name == "dinov2":
        source("source_root", "hubconf.py")
        weight("checkpoint_path", "dinov2_vits14_pretrain.pth", "d2")
    elif name in rscd.HEADS:
        fields = ("source_root", "py_utils_root", "dino_root", "dino_checkpoint", "checkpoint_path")
        missing = [field for field in fields if not opt.get(field)]
        if missing:
            raise FileNotFoundError(f"{name} · нет {', '.join(missing)} · проверьте --check-rscd и --setup-rscd")
    elif name == "anychange":
        source("source_root", "torchange/models/segment_any_change/anychange.py")
        weight("checkpoint_path", "sam_vit_h_4b8939.pth", "vit-h")
    elif name == "geoscd":
        source("source_root", "src")
        weight("checkpoint_path", "vggt_1b.pt", "vggt")
        weight("sam_checkpoint", "sam_vit_h_4b8939.pth", "vit-h")
    elif name.startswith("msdzip_"):
        filename = "2026-10-04_msdzip_h0_" + name.split("_")[1] + ".pt"
        if not opt.get("checkpoint_path") or not Path(opt["checkpoint_path"]).is_file():
            found = list((data / "runs").glob("*/" + filename))
            if len(found) == 1:
                opt["checkpoint_path"] = str(found[0])
        weight("checkpoint_path", filename)
    elif name == "semantic_dino":
        if not opt.get("training_run"):
            runs = [p.parent for p in (data / "runs").glob("*/best.pth")
                    if (p.parent / "run.json").is_file()
                    and read_json(p.parent / "run.json").get("kind") == "dino_semantic_training"]
            check(len(runs) == 1, "Укажите semantic_dino.training_run в --methods-config.")
            opt["training_run"] = str(runs[0])
        opt["current_manifest"] = str(manifest)
    else:
        raise ValueError(f"Для {name} ещё не указана схема локальных параметров.")
    candidates = [opt.get("worker_python"), defaults.get(name, {}).get("worker_python"), *workers(), sys.executable]
    probe = "import torch; from importlib import import_module; "
    if name == "lpips":
        probe += "import lpips; "
    if name in rscd.HEADS:
        probe += ("from facade_change.methods.rscd import _local_imports; "
                  f"_local_imports({opt['source_root']!r}, {opt['py_utils_root']!r}); ")
    if name in {"geoscd", "anychange"}:
        probe += "import cv2, pycocotools; "
    probe += ("from facade_change import cli; "
              "import_module('facade_change.2026-12-27_align_all').check_cuda('cuda:0')")
    opt["worker_python"] = choose_python(candidates, probe)
    return opt


def run_stage(driver, folder, kind, args):
    """Resume only through the repository's RunStore. Never rerun a completed benchmark."""
    record = folder / "run.json"
    previous = read_json(record) if record.is_file() else {}
    if previous.get("status") != "completed":
        resume = ["--resume"] if (folder / "request.json").is_file() else []
        cmd = [driver, "-s", "-B", "-u", "-m", "facade_change", "workflow", *map(str, args),
               "--out", str(folder), *resume]
        # Keep terminal progress on stderr while condensing the per-method JSON.
        with subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, text=True) as proc:
            printing = True
            for line in proc.stdout:
                if line.strip() == "{":
                    printing = False
                if printing:
                    print(line.rstrip(), flush=True)
            code = proc.wait()
        if code:
            failure = read_json(record).get("error") if record.is_file() else None
            raise RuntimeError(failure or f"Код {code}. Проверьте сообщение выше.")
    saved = read_json(record)
    check(saved["kind"] == kind and saved["status"] == "completed", f"Ошибка этапа {folder}")
    return read_json(artifact(folder, saved, "summary.json", {}))


def prepare_cd(root, rows, driver, parts, targets, limit):
    crops = root / "crops"
    summary = run_stage(driver, targets, "crop_annotation_targets",
                        ["prepare", "targets", "--crops", crops, "--splits", *parts, *limit])
    index = read_json(artifact(targets, read_json(targets / "run.json"), "index.json", {}))
    current = crops / read_json(crops / "summary.json")["index_path"]
    check(index["crop_index_sha256"] == sha256(current) and summary["events"] == len(rows)
          and {e["dataset_crop_id"] for e in index["events"]} == {r["dataset_crop_id"] for r in rows},
          "Готовые маски CD относятся к другой нарезке. Старые результаты сохранены.")
    print("Ориентировочная разметка по COCO", summary["by_split"])
    return targets


def evaluate(root, rows, driver, parts, targets, name, sources, limit=()):
    crops = root / "crops"
    cd = targets.parent
    out = cd / "methods" / name
    config = cd / "configs" / f"2026-12-28-{name}.local.json"
    current = read_json(crops / "run.json")["config"]["manifest_path"]
    device = "cpu" if name in CLASSICAL else DEVICE
    if not (out / "run.json").exists() or read_json(out / "run.json")["status"] != "completed":
        if name.startswith("zstd_"):
            # Resume must retain the original runtime recorded in experiment_contract.json.
            candidates = [driver]
            if not (out / "experiment_contract.json").exists():
                candidates.extend([sys.executable, *workers()])
            try:
                driver = choose_python(candidates, "import zstandard, numpy, cv2, PIL, tqdm, facade_change.crop_benchmark")
            except RuntimeError as exc:
                raise RuntimeError(f"Zstd · {driver} -s -m pip install zstandard · {exc}") from exc
        elif name in compression.CODECS:
            try:
                driver = choose_python([driver, sys.executable, *workers()],
                                       "import numpy, cv2, PIL, tqdm, facade_change.crop_benchmark; "
                                       "from openzl import ext; assert ext.LIBRARY_VERSION_NUMBER == 300")
            except RuntimeError as exc:
                raise RuntimeError("Установите openzl==0.3.0 в окружение CD. " + str(exc)) from exc
        options = {} if name in compression.METHODS else options_for(name, sources, current, driver)
        config.parent.mkdir(parents=True, exist_ok=True)
        content = {"methods": {name: options}}
        if (out / "experiment_contract.json").exists():
            write_settings(config, content)
        else:
            write_json(config, content)
    layers = ["--dino-layers"] if name == "dinov2" else []
    parents = compression.FUSIONS.get(name, ())
    components = ["--component-runs", cd / "methods"] if parents else []
    result = run_stage(driver, out, "crop_export_benchmark",
                       ["benchmark", "crops", "--crops", crops, "--targets-run", targets,
                        "--splits", *parts, "--methods", name, "--methods-config", config,
                        "--device", device, *layers, *components, *limit])
    saved = read_json(out / "run.json")
    check(saved["config"].get("smoke_pairs") == (len(rows) if limit else None),
          f"Режим проверки {name} не совпадает с текущим запуском.")
    inputs = read_json(artifact(out, saved, "verified_inputs.json", {}))
    check(all(inputs.get(str(p)) == sha256(p) for p in (crops / "run.json", targets / "run.json", config)),
          f"Другой набор данных, масок или параметров у {name}.")
    for parent in parents:
        record = cd / "methods" / parent / "run.json"
        check(inputs.get(str(record)) == sha256(record), f"Изменились исходные карты {parent} для {name}.")
    expected = [name, *LAYER_MAPS] if layers else [name]
    check(result["methods"] == expected and result["case_method_evaluations"] == len(rows) * len(expected),
          f"Неполный прогон {name}.")
    for filename in ("gallery.html", "cases.csv", "metrics.json"):
        artifact(out, saved, filename, {})
    return result


def history_steps(cd, parts, smoke=False, no_training=False):
    """Dependency order for the public history commands. Each owns its checkpoints."""
    crops = (cd.parent.parent if smoke else cd.parent) / "crops"
    subset = ["--smoke-histories"] if smoke else []
    features, labels = cd / "features", cd / "labels"
    model_config = cd / "configs/2026-12-28-history.local.json"
    dino = cd / "configs/2026-12-28-dinov2.local.json"
    scenarios = cd / "configs/2026-12-28-scenarios.local.json"
    gpu = ["--device", DEVICE]
    splits = ["--splits", "train", "val"] if smoke else ["--splits", *parts]
    feature_input = ["--features", features]
    spatial = [*feature_input, "--targets", labels, *gpu]
    derived = [*feature_input, "--labels", labels / "labels.csv", "--allow-derived-labels", *gpu]
    wf = "facade_change"
    analysis = "data_analysis"
    yield "prepared", (), wf, ["workflow", "prepare", "real", "--histories", crops, *subset]
    action = ["pilot", "--pilot-tracks", "1"] if smoke else ["real"]
    yield "history", ("prepared",), wf, [
        "workflow", "benchmark", *action, "--prepared", cd / "prepared", "--methods", *canonical.METHODS,
        "--methods-config", model_config, *gpu]
    if not smoke and not no_training:
        yield "fusion", ("history",), analysis, [
            "history-fusion", "--run", cd / "history", "--all-pairs", "--semantic-device", DEVICE]
    yield "features", (), wf, ["workflow", "prepare", "history-features", "--histories", crops,
                              "--methods-config", dino, "--save-patch-tokens", "--min-years", "3", *subset, *gpu]
    yield "history-scores", ("features",), wf, [
        "workflow", "benchmark", "history-scores", *feature_input, *splits]
    yield "labels", ("features",), wf, ["workflow", "prepare", "history-targets", *feature_input, *splits,
                                      "--annotation-manifest", read_json(crops / "run.json")["config"]["manifest_path"]]
    if smoke:
        return
    if no_training:
        # A fixed-only result cannot serve as the trained fusion required by memory.
        yield "fusion-fixed", ("history",), analysis, [
            "history-fusion", "--run", cd / "history", "--all-pairs", "--fixed-only"]
        return
    yield "classifiers", ("labels",), wf, [
        "workflow", "train", "history-models", *derived, "--models", "pair", "pooled", "gru",
        "transformer", "pooled-gru", "pooled-transformer"]
    yield "classifiers-eval", ("classifiers",), wf, [
        "workflow", "benchmark", "history-models", *derived, "--training-run", cd / "classifiers", *splits]
    yield "spatial", ("labels",), wf, ["workflow", "train", "spatial-change", *spatial]
    yield "spatial-eval", ("spatial",), wf, [
        "workflow", "benchmark", "spatial-change", *spatial, "--training-run", cd / "spatial",
        *splits, "--baselines"]
    yield "memory", ("fusion",), analysis, [
        "variability-memory", "--run", cd / "history", "--fusion", cd / "fusion", "--seeds", "13", *gpu]
    yield "memory-eval", ("memory",), analysis, [
        "memory-evaluate", "--run", cd / "memory", "--seeds", "13", *gpu]
    yield "followups", ("memory",), analysis, ["memory-followups", "--run", cd / "memory", *gpu]
    yield "scenarios", ("memory-eval", "followups"), analysis, [
        "history-scenarios", "full", "--config", scenarios, *gpu]


def write_settings(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        check(read_json(path) == content, f"Конфигурация изменилась · {path}")
    else:
        write_json(path, content)


def history_settings(cd, name, methods):
    folder = cd / "configs"
    if name == "history":
        settings = {}
        check(methods, "Нет готовых парных методов для историй.")
        for method in methods:
            file = folder / f"2026-12-28-{method}.local.json"
            check(file.exists(), f"Нет параметров {method}. Проверьте запуск этого метода.")
            settings[method] = read_json(file)["methods"][method]
        write_settings(folder / "2026-12-28-history.local.json", dict(methods=settings))
    elif name == "scenarios":
        config = read_json(REPO / "configs/2026-11-09_history_three_scenarios_reduced.json")
        config.update(memory_run=str(cd / "memory"), benchmark_run=str(cd / "history"),
                      fusion_run=str(cd / "fusion"), prior_evaluation_run=str(cd / "memory-eval"),
                      prior_followups_run=str(cd / "followups"), device=DEVICE)
        write_settings(folder / "2026-12-28-scenarios.local.json", config)
    elif name == "features":
        check((folder / "2026-12-28-dinov2.local.json").exists(), "Нужны локальные веса DINOv2.")


def run_history(cd, driver, name, module, args, methods=canonical.METHODS):
    from .crop_benchmark import _gpu_report

    out = cd / name
    history_settings(cd, name, methods)
    if name == "history":
        args = [arg for arg in args if arg not in canonical.METHODS or arg in methods]
    if name == "features":
        manifest = Path(args[args.index("--histories") + 1]) / "manifest.json"
    if name == "features" and (out / "index.json").exists():
        index = read_json(out / "index.json")
        rec = read_json(out / index["report"] / "run.json")
        if (rec["status"] == "completed" and rec["index_sha256"] == sha256(out / "index.json")
                and index["history_manifest_sha256"] == sha256(manifest)
                and bool(index.get("smoke_histories")) == ("--smoke-histories" in args)):
            return "Проверен индекс признаков"
    record = out / "run.json"
    previous = read_json(record) if record.exists() else {}
    if previous.get("status") == "completed":
        for key, filename in (("index_sha256", "index.json"), ("maps_index_sha256", "maps_index.json"),
                              ("thresholds_sha256", "thresholds.json")):
            if key in previous:
                check(sha256(out / filename) == previous[key], f"Изменён файл этапа {name} · {filename}")
        if previous.get("summary_sha256"):
            check(any(sha256(p) == previous["summary_sha256"] for p in out.glob("*summary.json")),
                  f"Не найдена исходная сводка этапа {name}")
        return "Готовый результат"
    if name == "fusion":
        driver = choose_python([driver, *workers(), sys.executable],
                               "import scipy.optimize, numpy, PIL, cv2, tqdm, pycocotools.mask")
    elif name in {"classifiers", "classifiers-eval", "spatial", "spatial-eval", "scenarios", "memory-eval", "followups"}:
        driver = choose_python([driver, *workers(), sys.executable], "import torch, numpy, cv2, PIL, tqdm; "
                               "from importlib import import_module; "
                               "import_module('facade_change.2026-12-27_align_all').check_cuda('cuda:0')")
    command = [driver, "-s", "-B", "-u", "-m", module, *map(str, args), "--out", str(out)]
    if name == "scenarios":
        state = previous.get("status")
        if state not in (None, "preflight_completed", "preflight_not_measured"):
            command[command.index("full")] = "resume"
        if state == "preflight_completed":
            command += ["--preflight-report", previous["resource_report"]]
    elif (out / "request.json").exists() and name != "features":
        command.append("--resume")
    if "--device" in args or "--semantic-device" in args:
        _gpu_report(DEVICE)
    subprocess.run(command, cwd=REPO, check=True)
    if name == "features":
        index = read_json(out / "index.json")
        check(index["history_manifest_sha256"] == sha256(manifest), "Другой набор RGB")
        return f"Историй с признаками {len(index['sequences'])}"
    saved = read_json(record)
    if name == "scenarios" and saved["status"] == "preflight_completed":
        # Native preflight deliberately exits. Train only with its measured resource report.
        subprocess.run([driver, "-s", "-B", "-u", "-m", module, *map(str, args), "--out", str(out),
                        "--preflight-report", saved["resource_report"]], cwd=REPO, check=True)
        saved = read_json(record)
    check(saved["status"] == "completed", f"{name} · {saved['status']} · {saved.get('reason', record)}")
    if name == "prepared":
        return str(saved.get("counts", {}).get("all", {}))
    return "Готово"


def _score(value):
    return "—" if value in ("", None) else f"{float(value):.4f}"


def _rank(row):
    """Keep splits and protocols separate. Missing metrics sort behind zero."""
    def descending(key):
        return -float(row[key]) if row.get(key) not in ("", None) else float("inf")

    return PARTS.index(row["split"]), row.get("mode", ""), descending("f1"), descending("iou"), row["method"]


def _history_rows(cd, stages):
    path = cd / "history/metrics.csv"
    if stages.get("history", {}).get("status") != "completed" or not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return sorted((r for r in csv.DictReader(stream) if r["slice_type"] == "overall"), key=_rank)


def print_metrics(cd, stages, results, smoke=False):
    if smoke:
        print("\nПроверка запуска · порог 0,5 для карт оценок · без обучения и калибровки."
              "\nПорядок по F1 на этих кропах не показывает, какой метод лучше.")
    if results:
        print("\nПары с опорным снимком · среднее по зданиям · F1 по убыванию внутри каждой части")
        print(f"{'Метод':<24} Часть     N       F1      IoU  Precision   Recall      FPR")
        for r in sorted(results, key=_rank):
            scores = [_score(r.get(k)) for k in MEASURES]
            print(f"{r['method']:<24} {r['split']:<5} {r['case_count']:>5}"
                  + "".join(f"{v:>{w}}" for v, w in zip(scores, (9, 9, 11, 9, 9))))
    modes = {}
    for row in _history_rows(cd, stages):
        modes.setdefault((row["split"], row["method"]), {})[row["mode"]] = row["f1"]
    if modes:
        print("\nИстории · F1 на последнем переходе · сортировка по HISTORY")
        print(f"{'Метод':<42} Часть   PREVIOUS  EARLIEST   HISTORY")
        rows = [dict(split=s, method=m, f1=values.get("history"), values=values) for (s, m), values in modes.items()]
        for r in sorted(rows, key=_rank):
            scores = [_score(r["values"].get(mode)) for mode in ("previous", "earliest", "history")]
            print(f"{r['method']:<42} {r['split']:<5}" + "".join(f"{v:>10}" for v in scores))
    print("— метрика не определена. FPR — доля ложных срабатываний среди отрицательных пикселей.")


def report(cd, stages, results, total, covered, count, smoke=False, no_training=False):
    """A single view over the native reports, kept separate by evaluation protocol."""
    esc = html.escape
    page = ['<!doctype html><html lang="ru"><meta charset="utf-8"><title>Изменения фасадов</title>',
            '<style>body{font:16px system-ui;color:#162c37;background:#f4f7f8;max-width:1120px;margin:3rem auto;'
            'padding:0 1rem}table{border-collapse:collapse;width:100%;background:white}th,td{text-align:left;'
            'padding:.6rem;border-bottom:1px solid #dfe8eb;overflow-wrap:anywhere}th{background:#163b49;'
            'color:white}a{color:#03636e}tr.failed,tr.blocked{background:#fff1df}td.num{text-align:right;'
            'font-variant-numeric:tabular-nums}p{line-height:1.55}</style>',
            '<h1>Диагностика изменений фасадов</h1>',
            '<p><b>Без обучения моделей.</b> Объединение карт по фиксированным правилам.</p>'
            if no_training and not smoke else '',
            (f'<p><b>Проверка запуска на {count} парах кропов TRAIN.</b> Порог 0,5 для просмотра. '
             'По этим метрикам нельзя сравнивать качество моделей.</p>' if smoke else
             f'<p>Пары с общими кропами <b>{covered}/{total}</b> · Пар кропов <b>{count}</b></p>'
             '<p>Цели получены из разности разметки COCO. Модели могли видеть здания при обучении. '
             'Порог парных методов выбирается на TRAIN, порог для сравнения историй на VAL. '
             'Метрики разных протоколов показаны отдельно.</p>'),
            '<h2>Этапы и галереи</h2><table><tr><th>Этап</th><th>Статус</th><th>Отчёт</th></tr>']
    for name, row in stages.items():
        folder = cd / row["folder"]
        files = sorted({file.name for pattern in ("*.html", "*metrics.csv", "*metrics.json", "*summary.json",
                                                 "index.json", "*report.txt", "*resource_report.json", "run.json")
                        for file in folder.glob(pattern) if file.is_file()})
        links = [f'<a href="{esc(row["folder"])}/{esc(file)}">{esc(file)}</a>' for file in files]
        page.append(f'<tr class="{row["status"]}"><td>{esc(name)}</td><td>{row["status"]}</td>'
                    f'<td>{esc(row["detail"])}<br>{" · ".join(links)}</td></tr>')
    page.append("</table><h2>Пары с первым снимком</h2><p>Среднее по зданиям. F1 и IoU учитывают "
                "участки с размеченными изменениями. Прочерк означает, что метрика не определена.</p>")
    page.append("<table><tr><th>Метод</th><th>Часть</th><th>Кропов</th><th>F1</th><th>IoU</th>"
                "<th>Precision</th><th>Recall</th><th>FPR</th></tr>")
    with (cd / "2026-12-28-metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=("method", "split", "case_count", *MEASURES), extrasaction="ignore")
        writer.writeheader()
        for row in sorted(results, key=_rank):
            writer.writerow(row)
            values = [_score(row.get(key)) for key in MEASURES]
            page.append(f'<tr><td>{esc(row["method"])}</td><td>{esc(row["split"])}</td><td>{row["case_count"]}</td>'
                        + "".join(f'<td class="num">{v}</td>' for v in values) + "</tr>")
    page.append("</table>")
    history = _history_rows(cd, stages)
    if history:
        page.append("<h2>Истории от трёх лет</h2><p>Оценка последнего перехода. Перекрытия кропов объединены, "
                    "здания имеют одинаковый вес. PREVIOUS использует предыдущее наблюдение, "
                    "EARLIEST первое, HISTORY предшествующую серию.</p><table><tr><th>Метод</th>"
                    "<th>Режим</th><th>Часть</th><th>Зданий</th><th>F1</th><th>IoU</th><th>Precision</th>"
                    "<th>Recall</th><th>FPR</th></tr>")
        for record in history:
            fields = ("method", "mode", "split", "buildings")
            values = [_score(record[k]) for k in MEASURES]
            page.append("<tr>" + "".join(f"<td>{esc(record[k])}</td>" for k in fields)
                        + "".join(f'<td class="num">{v}</td>' for v in values) + "</tr>")
        page.append("</table>")
    page.append("</html>")
    tmp = cd / "2026-12-28-report.tmp"
    tmp.write_text("\n".join(page), encoding="utf-8")
    tmp.replace(cd / "2026-12-28-report.html")
    write_json(cd / "2026-12-28-status.json", dict(total_pairs=total, covered_pairs=covered,
               crop_pairs=count, stages=stages, diagnostic_only=True, smoke_only=bool(smoke),
               no_training=bool(no_training or smoke)))


def run(root, explicit=None, plan_only=False, smoke_pairs=None, setup_rscd=False, no_training=False):
    small, base = root / "pipeline_full_tests", root / "pipeline_full"
    cd = small / "cd"
    full = crops_all.full_selection(base, None)
    selected = load_session(small / "alignment/selected-from-full")
    source = read_json(selected.path / "run.json")["config"]
    check(source["full_selection_sha256"] == sha256(full.path / "run.json")
          and source["original_subset_sha256"] == sha256(small / "alignment/selected/run.json"),
          "Выбор изменился. Сначала выполните prepare crops-all.")
    rows = crops_all.crop_rows(small, selected)
    crops_all.compare_crops(crops_all.crop_rows(base, full), rows, selected.selected)
    limit = []
    if smoke_pairs is not None:
        train = [r for r in rows if r["split"] == "train"]
        check(1 <= smoke_pairs <= len(train), f"--smoke-pairs от 1 до {len(train)}")
        rows = sorted(train, key=lambda r: digest(r["dataset_crop_id"]))[:smoke_pairs]
        limit = ["--smoke-pairs", str(smoke_pairs)]
        cd = cd / f"2026-12-28-smoke-{smoke_pairs}"
        print("Проверка запуска на кропах TRAIN", [r["dataset_crop_id"] for r in rows])
    covered = {r["pair_id"] for r in rows}
    parts = [part for part in PARTS if any(row["split"] == part for row in rows)]
    check("train" in parts, "Нет TRAIN для калибровки порогов парных методов.")
    names = methods()
    history = list(history_steps(cd, parts, smoke=bool(limit), no_training=no_training))
    print(f"Парные методы ({len(names)})", ", ".join(names))
    print("Для DINOv2 также считаются", ", ".join(LAYER_MAPS))
    print("Этапы истории", ", ".join(step[0] for step in history) or "пропущены")
    if limit:
        print("Две истории (TRAIN и VAL) · PREVIOUS, EARLIEST, HISTORY · без обучения и калибровки")
    elif no_training:
        print(f"Без обучения · {len(rows)} пар кропов · все истории от трёх лет · PREVIOUS, EARLIEST, HISTORY")
        print("Подбор порогов для пар на TRAIN, для историй на VAL. Объединение карт по фиксированным правилам.")
    print("За пределами протокола --crops", ", ".join(sorted(UNSUPPORTED)))
    print("Диагностический запуск. Старые веса могли видеть часть зданий.")
    if plan_only:
        return 0
    sources = config_sources(root, explicit)
    driver = choose_python([*workers(), sys.executable],
                           "import numpy, cv2, PIL, pycocotools.mask, tqdm, facade_change.crop_benchmark")
    print("Python для CD", driver)
    with cache_lock(small / "cd"):
        check((cd / "2026-12-28-inputs.json").exists() or
              not any((cd / name).exists() for name in ("targets", "methods", *(step[0] for step in history))),
              f"В {cd} уже есть другие результаты. Они сохранены.")
        binding = dict(crops_sha256=sha256(small / "crops/run.json"),
                       manifest_sha256=sha256(small / "crops/manifest.json"),
                       selection_sha256=sha256(selected.path / "run.json"))
        write_settings(cd / "2026-12-28-inputs.json", binding)
        stages, results = {}, []
        pending = []
        for name in names:
            record = cd / "methods" / name / "run.json"
            if name in rscd.HEADS and (not record.is_file() or read_json(record).get("status") != "completed"):
                pending.append(name)
        if pending:
            rscd.prepare(sources, REPO, PRIOR, DRIVE, checkpoint, setup=setup_rscd, methods=pending)

        def step(name, folder, action, requires=()):
            missing = [k for k in requires if stages[k]["status"] != "completed"]
            row = stages[name] = dict(folder=folder, status="running", detail="")
            print(f"\n[{len(stages)}/{1+len(names)+len(history)}] {name}", flush=True)
            report(cd, stages, results, len(selected.selected), len(covered), len(rows), smoke_pairs, no_training)
            try:
                if missing:
                    row.update(status="blocked", detail="Не завершено · " + ", ".join(missing))
                else:
                    detail = action()
                    row.update(status="completed", detail=detail or "")
            except KeyboardInterrupt:
                row.update(status="interrupted", detail="Прервано пользователем")
                raise
            except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                row.update(status="failed", detail=str(exc))
            finally:
                print(name, row["status"], row["detail"], flush=True)
                report(cd, stages, results, len(selected.selected), len(covered), len(rows), smoke_pairs, no_training)

        def pair(name):
            result = evaluate(small, rows, driver, parts, cd / "targets", name, sources, limit)
            for values in result["overall_by_split"].values():
                results.extend(values)
            return f"Пар кропов {result['selected_pair_count']} · оценено карт {result['case_method_evaluations']}"

        def targets():
            prepare_cd(small, rows, driver, parts, cd / "targets", limit)

        step("targets", "targets", targets)
        for name in names:
            if name not in SLOW:
                step(name, "methods/" + name, lambda: pair(name), ("targets", *compression.FUSIONS.get(name, ())))
        ready = [m for m in canonical.METHODS if not limit or stages.get(m, {}).get("status") == "completed"]
        for name, required, module, args in history:
            step(name, name, lambda: run_history(cd, driver, name, module, args, ready), required)
        for name in SLOW:
            if name in names:
                step(name, "methods/" + name, lambda: pair(name), ("targets",))
        missing = [name for name, row in stages.items() if row["status"] != "completed"]
        print_metrics(cd, stages, results, smoke=bool(limit))
        print(f"Завершено этапов {len(stages) - len(missing)}/{len(stages)}")
        print("Отчёт", cd / "2026-12-28-report.html")
        if missing:
            print("Не завершено", ", ".join(missing), file=sys.stderr)
        return int(bool(missing))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, default=crops_all.DEFAULT_ROOT)
    cli.add_argument("--methods-config", type=Path, help="Local methods JSON, highest priority")
    cli.add_argument("--smoke-pairs", type=int, help="Check N TRAIN crop pairs and two histories without training")
    cli.add_argument("--no-training", action="store_true",
                     help="Evaluate all crop pairs and histories with frozen models, calibrated thresholds and fixed fusion")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true", help="Check subset and list steps without writes or inference")
    mode.add_argument("--check-rscd", action="store_true", help="Locate local RSCD files only, no GPU or network")
    mode.add_argument("--setup-rscd", action="store_true", help="Fetch missing author RSCD code and heads before CD")
    args = cli.parse_args(argv)
    try:
        root = args.root.expanduser().resolve()
        if args.check_rscd:
            sources = config_sources(root, args.methods_config)
            return int(bool(rscd.prepare(sources, REPO, PRIOR, DRIVE, checkpoint)))
        return run(root, args.methods_config, args.plan_only, args.smoke_pairs, args.setup_rscd, args.no_training)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f"CD остановлен · {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
