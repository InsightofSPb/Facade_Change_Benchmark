"""Sequential CD on the reviewed subset or full export, using existing workflow backends."""
from __future__ import annotations

import argparse
import csv
import html
import importlib
import subprocess
import sys
from fnmatch import fnmatchcase
from pathlib import Path

from .alignment_session import artifact, load_session
from .history_features import cache_lock, digest
from .io import read_json, sha256, write_json
from .methods.dinov2 import LAYER_MAPS
from .methods.registry import ALIGNED_METHODS

gate = importlib.import_module('facade_change.2026-12-29_cd_scope')
crops_all = importlib.import_module(".2026-12-28_crops_all", __package__)
compression = importlib.import_module(".2026-12-28_crop_compression", __package__)
rscd = importlib.import_module(".2026-12-28_rscd_setup", __package__)
extensions = importlib.import_module(".2026-12-29_cd_extensions", __package__)
canonical = importlib.import_module(".research.2026-11-04_history_benchmark", __package__)
check = crops_all.check
REPO = Path(__file__).resolve().parents[1]
PARTS = ("train", "val", "test")
MEASURES = ("f1", "iou", "precision", "recall", "fpr")

# benchmark crops --crops explicitly rejects transfer of these three trained codecs.
UNSUPPORTED = {"arib_bps_abs", "arib_bps_mod256", "bcm_net_rgb"}
SLOW = ("jpegls_abs", "jpegls_mod256", "h264_rgb")
# Explicit --methods may still select these. GeoSCD alignment is independent of CD.
OPT_IN = {*SLOW, "geoscd", "msdzip_mod256"}
CLASSICAL = {"rgb_diff", "ssim", "zstd_abs", "zstd_mod256", "lzma_abs", "lzma_mod256",
             *SLOW, *compression.METHODS}
ENVIRONMENTS = Path.home() / "miniconda3/envs"
DRIVE = Path("/mnt/d/FacadeModels")
PRIOR = Path.home() / "Semantic_Change_Detection_Comparison"
DEVICE = "cuda:0"
MSD_REAL = {"abs": "msdzip-9x9-real", "mod256": "msdzip-9x9-real-mod256"}


def methods(include=None, exclude=None, *, full=False):
    from facade_change.methods.registry import ALL_METHODS

    supported = [m for m in (*ALL_METHODS, *compression.METHODS, *ALIGNED_METHODS) if m not in UNSUPPORTED]
    if full:
        from .crop_benchmark import TRAINED_ADAPTERS

        supported.extend(TRAINED_ADAPTERS)
        supported.append(compression.LEARNED)
    first = ("rgb_diff", "ssim", "lpips", "dinov2", compression.LEARNED, *compression.CODECS, "b11_openzl",
             "semantic_dino", "zstd_abs", "zstd_mod256",
             "lzma_abs", "lzma_mod256", "rscd_cmu", "rscd_diff_cmu", "rscd_pscd")
    order = [m for m in first if m in supported]
    order += [m for m in supported if m not in order and m not in SLOW]
    order += [m for m in SLOW if m in supported]

    def expand(patterns):
        names = set()
        for pattern in patterns or ():
            found = {m for m in order if fnmatchcase(m, pattern)}
            if any(fnmatchcase(layer, pattern) for layer in LAYER_MAPS):
                found.add("dinov2")
            check(found, f"Неизвестный метод или шаблон {pattern}. Доступны {', '.join(order)}")
            names.update(found)
        return names

    wanted = expand(include) if include else set(order) - OPT_IN
    if not full and not include:
        # Keep the previous subset queue independent of the additional model downloads.
        wanted.difference_update(ALIGNED_METHODS)
    skipped = expand(exclude)
    # Dependencies precede their fusions. An excluded source must never be relaunched.
    for name in order:
        if skipped.intersection(compression.FUSIONS.get(name, ())):
            skipped.add(name)
    for name in reversed(order):
        if name in wanted and name not in skipped:
            wanted.update(compression.FUSIONS.get(name, ()))
    check(wanted - skipped, "После фильтрации не осталось доступных методов.")
    return [m for m in order if m in wanted and m not in skipped]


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


def msdzip_options(name, opt, data, smoke):
    """Prefer the reviewed block fit. Old weights are a diagnostic fallback only."""
    rep = name.removeprefix("msdzip_")
    filename = f"2026-12-28_msdzip_9x9_h0_{rep}.pt"
    configured = Path(opt.get("checkpoint_path") or "")
    cd = data / "pipeline_full/cd"
    shared = cd / "training/shared"
    trained = shared / MSD_REAL[rep] / filename
    if not trained.parent.exists() and not (shared / "msdzip-9x9").exists():
        trained = cd / "msdzip-9x9" / filename
    if configured.is_file() and (opt.get("layout") == "blocks9" or configured.name == filename):
        trained = configured
    elif trained.is_file() and (trained.parent == shared / MSD_REAL[rep] or (trained.parent / "run.json").is_file()):
        run = read_json(trained.parent / "run.json")
        fit = run.get("summary", {}).get("results", {}).get(rep, {})
        check(run["status"] == "completed_exploratory" and fit.get("checkpoint_sha256") == sha256(trained),
              f"Обучение MSDZip 9×9 не завершено или веса изменились · {trained}")
        if trained.parent == shared / MSD_REAL[rep]:
            msd = importlib.import_module(".2026-10-04_msdzip_h0", __package__)
            pairs = shared / "pairs/run.json"
            check(run["config"]["pair_policy"] == msd.REAL_PAIR_POLICY
                  and run["config"]["input_sha256"]["parent_run"] == sha256(pairs)
                  and read_json(pairs)["config"]["input_sha256"]["crops"] == sha256(cd.parent / "crops/run.json"),
                  f"Другое обучение MSDZip · {trained}")
    if not trained.is_file():
        if not smoke:
            command = "--msdzip-only" if rep == "abs" else "--with-mod256"
            raise FileNotFoundError(f"Нет весов MSDZip 9×9 · {trained}. Сначала workflow train cd-base {command}")
        legacy = f"2026-10-04_msdzip_h0_{rep}.pt"
        found = list((data / "runs").glob("*/" + legacy))
        trained = Path(checkpoint(data, legacy, [configured, *(found if len(found) == 1 else [])], {}))
    opt.update(layout="blocks9", allow_row_weights=smoke, checkpoint_path=str(trained))
    print(f"MSDZip 9×9 · {rep} · {trained}")


def options_for(name, sources, manifest, driver, smoke=False):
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
        msdzip_options(name, opt, data, smoke)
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
                        ["prepare", "targets", "--crops", crops, "--coco-background", "--splits", *parts, *limit])
    index = read_json(artifact(targets, read_json(targets / "run.json"), "index.json", {}))
    check(index["contract"].get("coco_background") is True,
          f"Старые маски CD не учитывают пустые области COCO · {targets}")
    current = crops / read_json(crops / "summary.json")["index_path"]
    check(index["crop_index_sha256"] == sha256(current) and summary["events"] == len(rows)
          and {e["dataset_crop_id"] for e in index["events"]} == {r["dataset_crop_id"] for r in rows},
          "Готовые маски CD относятся к другой нарезке. Старые результаты сохранены.")
    print("Ориентировочная разметка по COCO", summary["by_split"])
    print("Пиксели по COCO", summary["pixels_by_split"], flush=True)
    return targets


def evaluate(root, rows, driver, parts, targets, name, sources, limit=(), *, output=None):
    from .crop_benchmark import TRAINED_ADAPTERS

    crops = root / "crops"
    cd = output or targets.parent
    smoke = "--smoke-pairs" in limit
    out = cd / "methods" / name
    config = cd / "configs" / f"2026-12-28-{name}.local.json"
    current = read_json(crops / "run.json")["config"]["manifest_path"]
    device = "cpu" if name in CLASSICAL else DEVICE
    if gate.prior():
        options = read_json(gate.prior().parents[1] / 'configs' / config.name)['methods'][name]
    elif name in ALIGNED_METHODS:
        fit_out = cd if output else gate.development(sources[3] / "pipeline_full")
        options = extensions.inference(sources[3], fit_out, name)
        if (out / "run.json").is_file() and read_json(out / "run.json")["status"] == "completed":
            check(read_json(config) == {"methods": {name: options}}, f"Настройки {name} изменились · {out}")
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
        elif name == compression.LEARNED:
            driver = choose_python([driver, sys.executable, *workers()],
                                   "import torch, pycocotools.mask, facade_change.crop_benchmark; "
                                   f"torch.empty(1, device='{DEVICE}')")
        elif name in compression.CODECS:
            try:
                driver = choose_python([driver, sys.executable, *workers()],
                                       "import numpy, cv2, PIL, tqdm, facade_change.crop_benchmark; "
                                       "from openzl import ext; assert ext.LIBRARY_VERSION_NUMBER == 300")
            except RuntimeError as exc:
                raise RuntimeError("Установите openzl==0.3.0 в окружение CD. " + str(exc)) from exc
        adapter = TRAINED_ADAPTERS.get(name, name)
        if name != adapter and not gate.prior():
            sources = ({**sources[0], adapter: sources[0][name]}, *sources[1:])
        if adapter == "semantic_dino" and (crops / "semantic_manifest.json").is_file():
            current = crops / "semantic_manifest.json"
        if name in ALIGNED_METHODS:
            driver = extensions.python(sys.modules[__name__], name)
        elif not gate.prior():
            options = ({} if name in (*compression.METHODS, compression.LEARNED)
                       else options_for(adapter, sources, current, driver, smoke))
        config.parent.mkdir(parents=True, exist_ok=True)
        content = {"methods": {name: options}}
        if (out / "experiment_contract.json").exists():
            write_settings(config, content)
        else:
            write_json(config, content)
    layers = ["--dino-layers"] if name == "dinov2" else []
    parents = compression.FUSIONS.get(name, ())
    components = ["--component-runs", cd / "methods"] if parents else []
    run_stage(driver, out, "crop_export_benchmark",
              ["benchmark", "crops", "--crops", crops, "--targets-run", targets,
               "--splits", *parts, "--methods", name, "--methods-config", config,
               "--device", device, *layers, *components, *limit])
    return pair_summary(cd, name, len(rows), smoke, crops=crops, targets=targets)


def pair_summary(cd, name, count, smoke, *, crops=None, targets=None):
    """Read verified results without activating a scorer, including earlier selections."""
    from .crop_benchmark import FULL_PROTOCOL

    out = cd / "methods" / name
    config = cd / "configs" / f"2026-12-28-{name}.local.json"
    crops = crops or (cd.parent.parent if smoke else cd.parent) / "crops"
    targets = targets or cd / "targets"
    saved = read_json(out / "run.json")
    check(saved["kind"] == "crop_export_benchmark" and saved["status"] == "completed", f"Ошибка этапа {out}")
    result = read_json(artifact(out, saved, "summary.json", {}))
    check(set(result['overall_by_split']) <= set(gate.parts()) and result['test_used'] == ('test' in gate.parts()),
          f'Другие части выборки · {out}')
    check(smoke or result["protocol"] == FULL_PROTOCOL, f"У {name} другой протокол подбора порогов.")
    check(saved["config"].get("smoke_pairs") == (count if smoke else None),
          f"Режим проверки {name} не совпадает с текущим запуском.")
    inputs = read_json(artifact(out, saved, "verified_inputs.json", {}))
    if name in ALIGNED_METHODS:
        opts = read_json(config)["methods"][name]
        extensions.verify(opts)
        if name in extensions.FITTED:
            check(inputs.get(opts["head_checkpoint"]) == opts["head_sha256"] == sha256(opts["head_checkpoint"]),
                  f"Изменились веса или банк · {name}")
    if name.startswith("msdzip_"):
        contract = read_json(artifact(out, saved, f"method_contracts/{name}.json", {}))
        stats = result.get("msdzip_blocks", {}).get(name, {})
        check(contract.get("implementation_version") == stats.get("protocol") == compression.BLOCK_VERSION
              and (smoke or not stats["diagnostic_transfer"]),
              f"Кэш {name} не соответствует MSDZip 9×9.")
        check(sha256(contract["checkpoint_path"]) == contract["checkpoint_sha256"],
              f"Изменились веса {name}. Кэш сохранён.")
    if name == compression.LEARNED:
        contract = read_json(artifact(out, saved, f"method_contracts/{name}.json", {}))
        fit = contract["settings"]["fit"]
        check(fit["split"] == "train" and fit["known_pixels"] > fit["changed_pixels"] > 0
              and fit["parameter_sha256"] != fit["initial_sha256"], "Не подтверждено обучение головы DINOv2")
    if name == "b11_msdzip_openzl":
        contract = read_json(artifact(out, saved, f"method_contracts/{name}.json", {}))
        check(contract["settings"].get("msdzip_protocol") == compression.BLOCK_VERSION,
              "Комбинация рассчитана с другой версией MSDZip.")
    check(all(inputs.get(str(p)) == sha256(p) for p in (crops / "run.json", targets / "run.json", config)),
          f"Другой набор данных, масок или параметров у {name}.")
    for parent in compression.FUSIONS.get(name, ()):
        record = cd / "methods" / parent / "run.json"
        check(inputs.get(str(record)) == sha256(record), f"Изменились исходные карты {parent} для {name}.")
    expected = [name, *LAYER_MAPS] if name == "dinov2" else [name]
    if name == "dinomaly2_b":
        expected.append("dinov2_b_reg")
    unavailable = 0
    if name == "anomalydino_train" and result.get("unavailable_train_pairs"):
        with artifact(out, saved, "cases.csv", {}).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        scored = {r["dataset_crop_id"]: r["split"] for r in rows}
        check(len(scored) == len(rows) and all(r["method"] == name for r in rows), f"Другие карты · {out}")
        unavailable = len(extensions.train_gaps(out, saved, result, scored))
    check(result["methods"] == expected and result["case_method_evaluations"] + unavailable == count * len(expected),
          f"Неполный прогон {name}.")
    for filename in ("gallery.html", "cases.csv", "metrics.json"):
        artifact(out, saved, filename, {})
    return result


def history_steps(cd, parts, smoke=False, no_training=False, selected=None, crops=None):
    """Dependency order for the public history commands. Each owns its checkpoints."""
    history_methods = [m for m in canonical.METHODS if selected is None or m in selected]
    if not history_methods:
        return
    crops = crops or (cd.parent.parent if smoke else cd.parent) / "crops"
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
    yield "prepared", (), wf, ["workflow", "prepare", "real", "--histories", crops, "--coco-background", *subset]
    action = ["pilot", "--pilot-tracks", "1"] if smoke else ["real"]
    benchmark = ["workflow", "benchmark", *action, "--prepared", cd / "prepared", "--methods"]
    if selected is not None:
        for method in history_methods:
            config = cd / "configs" / f"2026-12-28-{method}.local.json"
            yield f"history-parts/{method}", ("prepared", method), wf, [
                *benchmark, method, "--methods-config", config, *gpu]
        if "dinov2" not in selected:
            return
    else:
        yield "history", ("prepared",), wf, [*benchmark, *history_methods, "--methods-config", model_config, *gpu]
    if selected is None and not smoke and not no_training:
        yield "fusion", ("history",), analysis, [
            "history-fusion", "--run", cd / "history", "--all-pairs", "--semantic-device", DEVICE]
    yield "features", (), wf, ["workflow", "prepare", "history-features", "--histories", crops,
                              "--methods-config", dino, "--save-patch-tokens", "--min-years", "3", *subset, *gpu]
    yield "history-scores", ("features",), wf, [
        "workflow", "benchmark", "history-scores", *feature_input, *splits]
    yield "labels", ("features",), wf, ["workflow", "prepare", "history-targets", *feature_input, *splits,
                                      "--coco-background",
                                      "--annotation-manifest", read_json(crops / "run.json")["config"]["manifest_path"]]
    if smoke or selected is not None:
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
    # Legacy scenario runners include holdout-only diagnostics and fitting in one call.
    if gate.parts() != PARTS:
        return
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


def history_settings(cd, name, methods, *, config_path=None):
    folder = cd / "configs"
    if name == "history":
        settings = {}
        check(methods, "Нет готовых парных методов для историй.")
        for method in methods:
            file = folder / f"2026-12-28-{method}.local.json"
            check(file.exists(), f"Нет параметров {method}. Проверьте запуск этого метода.")
            settings[method] = read_json(file)["methods"][method]
        write_settings(config_path or folder / "2026-12-28-history.local.json", dict(methods=settings))
    elif name == "scenarios":
        config = read_json(REPO / "configs/2026-11-09_history_three_scenarios_reduced.json")
        config.update(memory_run=str(cd / "memory"), benchmark_run=str(cd / "history"),
                      fusion_run=str(cd / "fusion"), prior_evaluation_run=str(cd / "memory-eval"),
                      prior_followups_run=str(cd / "followups"), device=DEVICE)
        write_settings(folder / "2026-12-28-scenarios.local.json", config)
    elif name == "features":
        check((folder / "2026-12-28-dinov2.local.json").exists(), "Нужны локальные веса DINOv2.")


def verify_history(out, previous):
    for key, filename in (("index_sha256", "index.json"), ("maps_index_sha256", "maps_index.json"),
                          ("thresholds_sha256", "thresholds.json"), ("metrics_csv_sha256", "metrics.csv")):
        if key in previous:
            check(sha256(out / filename) == previous[key], f"Изменён файл этапа {out.name} · {filename}")
    if previous.get("summary_sha256"):
        check(any(sha256(p) == previous["summary_sha256"] for p in out.glob("*summary.json")),
              f"Не найдена исходная сводка этапа {out.name}")


def block_detail(stats):
    origin = "проверка на старых весах" if stats["diagnostic_transfer"] else "веса 9×9"
    return (f'MSDZip 9×9 · {origin} · {stats["seconds_per_pair"]:.3f} с/пару · '
            f'{stats["bits_per_valid_byte"]:.4f} бит/байт · {stats["valid_bytes"]} байт')


def previous_results(cd, count, smoke, *, crops=None):
    """Rebuild the cumulative tables from completed, compatible runs only."""
    stages, results = {}, []
    for method in methods(["*"]):
        folder = f"methods/{method}"
        record = cd / folder / "run.json"
        if not record.is_file() or read_json(record).get("status") != "completed":
            continue
        summary = pair_summary(cd, method, count, smoke, crops=crops)
        for values in summary["overall_by_split"].values():
            results.extend(values)
        detail = "Из предыдущего запуска"
        if method.startswith("msdzip_"):
            detail += " · " + block_detail(summary["msdzip_blocks"][method])
            print(method, detail)
        stages[method] = dict(folder=folder, status="completed", detail=detail)
    for name in ["history", *(f"history-parts/{m}" for m in canonical.METHODS)]:
        out = cd / name
        record = out / "run.json"
        saved = read_json(record) if record.is_file() else {}
        if saved.get("status") != "completed":
            continue
        verify_history(out, saved)
        if "msdzip_abs" in saved["methods"]:
            contract = read_json(out / "method_contracts/msdzip_abs.json")
            check(contract.get("implementation_version") == compression.BLOCK_VERSION and
                  (smoke or not contract["settings"]["diagnostic_transfer"]),
                  f"История {name} рассчитана с другой версией MSDZip.")
        inputs = read_json(out / "experiment_contract.json")["inputs"]
        prepared = cd / "prepared"
        check(saved["kind"] == "canonical_history_benchmark" and saved["pilot"] == smoke
              and all(inputs.get(str(p)) == sha256(p) for p in (prepared / "index.json", prepared / "run.json")),
              f"Другие входные истории · {name}")
        stages[name] = dict(folder=name, status="completed", detail="Из предыдущего запуска")
        if name == "history" and set(saved["methods"]) == set(canonical.METHODS):
            break
    return stages, results


def run_history(cd, driver, name, module, args, methods=canonical.METHODS, *, destination=None):
    from .crop_benchmark import _gpu_report

    out = destination or cd / name
    config_path = args[args.index("--methods-config") + 1] if name == "history" else None
    history_settings(cd, name, methods, config_path=config_path)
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
        if name == "classifiers-eval":
            training = Path(args[args.index("--training-run") + 1]).resolve() / "models.json"
            contract = read_json(artifact(out, previous, "experiment_contract.json", {}))
            check(contract["inputs"].get(str(training)) == sha256(training),
                  f"Сохранённая оценка относится к другому набору классификаторов · {out}")
        verify_history(out, previous)
        return "Готовый результат"
    if name == "history":
        if (out / "request.json").exists():
            saved = read_json(out / "request.json").get("reuse_method_runs", {})
            reuse = list(saved.values())
        else:
            reuse = []
            for method in methods:
                folder = cd / "history-parts" / method
                path = folder / "run.json"
                if path.exists() and read_json(path)["status"] == "completed":
                    reuse.append(folder)
        if reuse:
            args = [*args, "--reuse-method-runs", *reuse]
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
    rows = {}
    for name in [*(f"history-parts/{m}" for m in canonical.METHODS), "history"]:
        path = cd / stages.get(name, {}).get("folder", name) / "metrics.csv"
        if stages.get(name, {}).get("status") != "completed" or not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["split"] in gate.parts() and row["slice_type"] == "overall":
                    rows[row["method"], row["mode"], row["split"]] = row
    return sorted(rows.values(), key=_rank)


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


def sorted_scores(scores):
    return sorted(scores, key=lambda r: (r[0], PARTS.index(r[1]), r[4] is None, -(r[4] or 0), r[2]))


def report(cd, stages, results, total, covered, count, smoke=False, no_training=False, *, epoch=False, model_scores=()):
    """A single view over the native reports, kept separate by evaluation protocol."""
    esc = html.escape
    page = ['<!doctype html><html lang="ru"><meta charset="utf-8"><title>Изменения фасадов</title>',
            '<style>body{font:16px system-ui;color:#162c37;background:#f4f7f8;max-width:1120px;margin:3rem auto;'
            'padding:0 1rem}table{border-collapse:collapse;width:100%;background:white}th,td{text-align:left;'
            'padding:.6rem;border-bottom:1px solid #dfe8eb;overflow-wrap:anywhere}th{background:#163b49;'
            'color:white}a{color:#03636e}tr.failed,tr.blocked{background:#fff1df}td.num{text-align:right;'
            'font-variant-numeric:tabular-nums}p{line-height:1.55}</style>',
            '<h1>Диагностика изменений фасадов</h1>',
            '<p><b>Текущий запуск без обучения моделей.</b> Таблица включает предыдущие расчёты на этих кропах.</p>'
            if no_training and not smoke else '',
            (f'<p><b>Замер времени · одна эпоха · {count} пар кропов TRAIN/VAL.</b> '
             'TEST не оценивается. Метрики служат только для диагностики.</p>' if epoch else
             f'<p><b>Проверка запуска на {count} парах кропов TRAIN.</b> Порог 0,5 для просмотра. '
             'По этим метрикам нельзя сравнивать качество моделей.</p>' if smoke else
             f'<p>Пары с общими кропами <b>{covered}/{total}</b> · Пар кропов <b>{count}</b></p>'
             '<p>Цели получены из разности разметки COCO. Модели могли видеть здания при обучении. '
             'Параметры фиксируются на TRAIN/VAL. Отдельная оценка требует --test. '
             'Метрики разных протоколов показаны отдельно.</p>'),
            '<h2>Этапы и галереи</h2><table><tr><th>Этап</th><th>Статус</th><th>Отчёт</th></tr>']
    page.insert(-1, "<p>Части оценки · " + " / ".join(gate.parts()).upper() + "</p>")
    if (cd / "2026-12-29-study/2026-12-29-study.html").is_file():
        page.insert(-1, '<a href="2026-12-29-study/2026-12-29-study.html">Последние переходы и устойчивость</a>')
    if stages and any("timing" in row for row in stages.values()):
        page.insert(-1, '<p><a href="2026-12-28-pipeline-time.json">Замеры и прогноз времени</a></p>')
    for name, row in stages.items():
        folder = cd / row["folder"]
        files = sorted({file.name for pattern in ("*.html", "*candidates.jpg", "*metrics.csv", "*metrics.json", "metrics-*.json", "*summary.json",
                                                 "index.json", "*report.txt", "*resource_report.json", "run.json")
                        for file in folder.glob(pattern) if file.is_file()})
        links = [f'<a href="{esc(row["folder"])}/{esc(file)}">{esc(file)}</a>' for file in files]
        timing = row.get("timing", "")
        page.append(f'<tr class="{row["status"]}"><td>{esc(name)}</td><td>{row["status"]}<br>{esc(timing)}</td>'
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
    if model_scores:
        page.append("<h2>Оценка моделей на историях</h2><table><tr><th>Задача</th><th>Часть</th>"
                    "<th>Модель</th><th>Метрика</th><th>Результат</th></tr>")
        for group, part, model, metric, value in sorted_scores(model_scores):
            page.append(f'<tr><td>{esc(group)}</td><td>{esc(part)}</td><td>{esc(model)}</td>'
                        f'<td>{esc(metric)}</td><td class="num">{_score(value)}</td></tr>')
        page.append("</table>")
    page.append("</html>")
    tmp = cd / "2026-12-28-report.tmp"
    tmp.write_text("\n".join(page), encoding="utf-8")
    tmp.replace(cd / "2026-12-28-report.html")
    write_json(cd / "2026-12-28-status.json", dict(total_pairs=total, covered_pairs=covered,
               crop_pairs=count, stages=stages, diagnostic_only=True, smoke_only=bool(smoke or epoch),
               no_training=bool(no_training or smoke)))


def block_output(cd):
    """Do not present archived row-based maps, fusions or histories as C2.1."""
    for name in ("msdzip_abs", "msdzip_mod256"):
        config = cd / "configs" / f"2026-12-28-{name}.local.json"
        if config.is_file() and read_json(config)["methods"][name].get("layout") != "blocks9":
            other = cd.with_name(cd.name + "-9x9")
            print(f"Старые результаты MSDZip сохранены в {cd}. Новый отчёт · {other}")
            return other
    return cd


def run(root, explicit=None, plan_only=False, smoke_pairs=None, setup_rscd=False, no_training=False,
        include=None, exclude=None, pairs_only=False):
    from .crop_benchmark import FULL_PROTOCOL

    names = methods(include, exclude)
    filtered = bool(include or exclude or pairs_only)
    no_training = no_training or filtered
    small, base = root / "pipeline_full_tests", root / "pipeline_full"
    cd = small / "cd" / gate.DEV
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
    cd = block_output(cd)
    previous = cd / "2026-12-28-inputs.json"
    if previous.is_file() and not read_json(previous).get("coco_background"):
        print(f"Предыдущее сравнение на размеченных полигонах сохранено в {cd}.")
        cd = cd.with_name(cd.name + "-coco")
    if any(m.startswith("msdzip_") for m in names):
        print("MSDZip · независимые блоки 9×9 ·", compression.BLOCK_VERSION)
    covered = {r["pair_id"] for r in rows}
    parts = [part for part in PARTS if any(row["split"] == part for row in rows)]
    check(limit or "val" in parts, "Нет VAL для подбора порогов парных методов.")
    # Sources added solely for a fusion need pair maps, never a separate history run.
    requested = [m for m in names if not include or any(fnmatchcase(m, p) for p in include)]
    history = [] if pairs_only else list(history_steps(
        cd, parts, smoke=bool(limit), no_training=no_training, selected=requested if filtered else None, crops=small / "crops"))
    print(f"Парные методы ({len(names)})", ", ".join(names))
    if "dinov2" in names:
        print("Для DINOv2 также считаются", ", ".join(LAYER_MAPS))
    print("Этапы истории", ", ".join(step[0] for step in history) or "пропущены")
    if limit and history:
        print("Две истории (TRAIN и VAL) · PREVIOUS, EARLIEST, HISTORY · без обучения и калибровки")
    elif not limit:
        print(f"{len(rows)} пар кропов · TRAIN для обучения · VAL для выбора порогов")
        if no_training:
            print("Без обучения моделей." + (" Истории от трёх лет · PREVIOUS, EARLIEST, HISTORY" if history else ""))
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
        binding = dict(coco_background=True, crops_sha256=sha256(small / "crops/run.json"),
                       manifest_sha256=sha256(small / "crops/manifest.json"),
                       selection_sha256=sha256(selected.path / "run.json"))
        if not limit:
            binding["pair_protocol"] = FULL_PROTOCOL
        write_settings(cd / "2026-12-28-inputs.json", binding)
        pinned = list(names)
        stages, results = previous_results(cd, len(rows), bool(limit), crops=small / "crops")
        names = [name for name in names if name not in stages]
        history = [s for s in history if not s[0].startswith("history-parts/") or s[0] not in stages]
        if "history" in stages:
            done = read_json(cd / "history/run.json")["methods"]
            history = [s for s in history if not (s[0].startswith("history-parts/") and s[0].split("/")[1] in done)]
        current = []
        pending = [m for m in names if m in rscd.HEADS]
        if pending:
            rscd.prepare(sources, REPO, PRIOR, DRIVE, checkpoint, setup=setup_rscd, methods=pending)

        def step(name, folder, action, requires=()):
            missing = [k for k in requires if stages[k]["status"] != "completed"]
            row = stages[name] = dict(folder=folder, status="running", detail="")
            current.append(name)
            print(f"\n[{len(current)}/{1+len(names)+len(history)}] {name}", flush=True)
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
            if name.startswith("msdzip_"):
                return block_detail(result["msdzip_blocks"][name])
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
        missing = [name for name in current if stages[name]["status"] != "completed"]
        print_metrics(cd, stages, results, smoke=bool(limit))
        print(f"Завершено этапов {len(current) - len(missing)}/{len(current)}")
        print("Отчёт", cd / "2026-12-28-report.html")
        if missing:
            print("Не завершено", ", ".join(missing), file=sys.stderr)
        elif not limit:
            gate.freeze(small, cd, cd, {k: v for k, v in stages.items() if k in current or k in pinned}, pinned)
        return int(bool(missing))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, default=crops_all.DEFAULT_ROOT)
    cli.add_argument("--methods-config", type=Path, help="Local methods JSON, highest priority")
    scope = cli.add_mutually_exclusive_group()
    scope.add_argument("--smoke-epoch", action="store_true", help="По одной эпохе и замер сравнения TRAIN/VAL")
    scope.add_argument("--smoke-extensions", action="store_true",
                       help="Четыре пары TRAIN и VAL. По умолчанию AnomalyDINO, Dinomaly2-B и GeSCF. "
                            "--methods добавляет в этот же отчёт только выбранные методы")
    scope.add_argument("--full", action="store_true", help="Обучение и сравнение на pipeline_full")
    scope.add_argument("--smoke-pairs", type=int, help="Check N TRAIN crop pairs and two histories without training")
    cli.add_argument("--no-training", action="store_true",
                     help="Evaluate all crop pairs and histories with frozen models, calibrated thresholds and fixed fusion")
    cli.add_argument("--methods", nargs="+", help="Select pair methods and dependencies. Opt-in: "
                     + ", ".join(sorted(OPT_IN)) + ". "
                     "Use quoted wildcards for families. DINOv2 and its layer maps form one group.")
    cli.add_argument("--exclude-methods", nargs="+", help="Skip matching methods and dependent fusions.")
    cli.add_argument("--pairs-only", action="store_true", help="Skip history stages")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true", help="Проверить файлы и отчёты pipeline_full без запуска моделей")
    mode.add_argument("--compare-msdzip", action="store_true",
                      help="После --full сравнить контроль H0 с готовыми картами MSDZip Real на VAL")
    mode.add_argument("--plan-only", action="store_true", help="Check subset and list steps without writes or inference")
    mode.add_argument("--check-rscd", action="store_true", help="Locate local RSCD files only, no GPU or network")
    mode.add_argument("--setup-rscd", action="store_true", help="Fetch missing author RSCD code and heads before CD")
    mode.add_argument("--setup-extensions", action="store_true",
                      help="Подготовить локальные исходники и недостающие веса AnomalyDINO, Dinomaly2-B и GeSCF")
    cli.add_argument("--test", action="store_true", help="Отдельная оценка по сохранённому выбору TRAIN/VAL")
    cli.add_argument("--preview", action="store_true", help="Одна реальная пара VAL, RGB-DIFF и сдвиг 4 px")
    cli.add_argument("--select", action="store_true", help="Выбрать три карты на общих последних переходах")
    cli.add_argument("--robustness", action="store_true", help="H0, H1 и стабильные переходы после --full")
    cli.add_argument("--history-analysis", action="store_true", help="Вклад прошлого и отдельных источников")
    cli.add_argument("--per-building", type=int, default=1, help="Переходов на здание для помех, 0 означает все")
    args = cli.parse_args(argv)
    args.study = args.preview or args.select or args.robustness or args.history_analysis
    if args.audit or args.compare_msdzip:
        if (args.test or args.study or args.smoke_epoch or args.smoke_extensions or args.smoke_pairs is not None
                or args.methods or args.exclude_methods or args.pairs_only or args.no_training):
            cli.error("--audit и --compare-msdzip используют pipeline_full только на TRAIN/VAL")
        args.full = True
    if args.study:
        if (args.smoke_epoch or args.smoke_pairs is not None or args.smoke_extensions or args.pairs_only
                or args.methods or args.exclude_methods or args.methods_config or args.per_building < 0
                or args.setup_extensions or args.setup_rscd or args.check_rscd):
            cli.error("Анализ использует готовый состав --full. Фильтры укажите при основном запуске.")
        if args.preview and (args.test or args.select or args.robustness or args.history_analysis):
            cli.error("--preview открывает одну пару VAL отдельно")
        args.full = True
    if args.test and (args.smoke_epoch or args.smoke_pairs is not None or args.smoke_extensions
                      or args.setup_extensions or args.setup_rscd or args.check_rscd):
        cli.error("--test несовместим с малыми режимами и установкой")
    with gate.policy(args.test):
        return launch(cli, args)


def launch(cli, args):
    try:
        root = args.root.expanduser().resolve()
        if args.audit or args.compare_msdzip:
            audit = importlib.import_module(".2026-12-29_cd_audit", __package__)
            return (audit.audit if args.audit else audit.compare)(root, args.methods_config)
        if args.plan_only:
            print("Разрешены", ", ".join(gate.parts()), "·", "pipeline_full" if args.full or args.smoke_epoch
                  or args.smoke_extensions else "pipeline_full_tests")
            if args.study:
                print("Просмотр VAL" if args.preview else "Последние переходы · фиксированные модели",
                      "· помехи" if args.robustness else "", "· история" if args.history_analysis else "")
                return 0
            requested = args.methods or (list(ALIGNED_METHODS) if args.smoke_extensions else None)
            print("Методы", "из зафиксированного VAL" if args.test else ", ".join(
                methods(requested, args.exclude_methods, full=args.full or args.smoke_epoch or args.smoke_extensions)))
            print("Только пары" if args.pairs_only or args.smoke_extensions else "Пары и доступные этапы истории")
            return 0
        if args.preview:
            inputs = importlib.import_module(".2026-12-29_cd_interventions", __package__)
            report = importlib.import_module(".2026-12-29_cd_report", __package__)
            return report.preview(root / "pipeline_full", inputs)
        if args.study:
            return importlib.import_module(".2026-12-29_cd_study", __package__).run(root, args)
        if args.test:
            return gate.holdout(sys.modules[__name__], root, args)
        if args.setup_extensions:
            extensions.setup(sys.modules[__name__], config_sources(root, args.methods_config))
            return 0
        if args.smoke_extensions:
            if args.setup_rscd or args.check_rscd:
                cli.error("Подготовьте RSCD отдельно от --smoke-extensions")
            args.smoke_epoch = args.pairs_only = True
            args.methods = args.methods or list(ALIGNED_METHODS)
        if args.check_rscd:
            sources = config_sources(root, args.methods_config)
            return int(bool(rscd.prepare(sources, REPO, PRIOR, DRIVE, checkpoint)))
        if args.full or args.smoke_epoch:
            if args.smoke_epoch and args.no_training:
                cli.error("--smoke-epoch требует обучения")
            return importlib.import_module(".2026-12-28_cd_pipeline", __package__).run(root, args)
        return run(root, args.methods_config, args.plan_only, args.smoke_pairs, args.setup_rscd,
                   no_training=args.no_training, include=args.methods, exclude=args.exclude_methods, pairs_only=args.pairs_only)
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"CD остановлен · {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
