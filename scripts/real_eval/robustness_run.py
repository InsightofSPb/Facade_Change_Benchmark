"""Resume-safe inference on visually reviewed, fixed real robustness pairs.

Only RGB and geometric support enter the worker. Evaluation annotations and
selection metadata stay in the parent process. No training or downloads occur.
"""
from __future__ import annotations

import copy
import csv
from functools import partial
import hashlib
import importlib
import io
import json
import math
from numbers import Real
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

from facade_change.history_features import Fingerprints

from .robustness_common import atomic_json, atomic_npz, digest, load_pair, read_json, safe_path, sha256
from .geoscd_real_retry import RECOVERABLE_SCORE_ERROR, WorkerProgress, make_geoscd_pool, stable_metadata
from .source_unit_metadata import source_rows as _source_rows


DEFAULT_METHODS = ("rgb_diff", "ssim", "lpips", "dinov2", "semantic_dino", "anychange", "geoscd", "msdzip_abs")
ALLOWED_METHODS = frozenset((*DEFAULT_METHODS, "msdzip_mod256"))
TASKS = (("H1", "original"), ("H1", "exposure"), ("H1", "shadow"), ("H0", "exposure"), ("H0", "shadow"))
NATIVE_METHODS = frozenset({"geoscd", "anychange"})
_MEAN_BLOCKS = (2, 5, 8, 11)
_WEIGHT_SUM_ATOL = 1e-12
_RUNTIME_METADATA = {"worker_stderr_log", "gpu_preflight", "last_padding", "configured_options",
                     "temporal_origin_audit", "device", "worker_python"}
_INFERENCE_FILES = {"method_worker.py", "io.py", "geoscd_full.py", "2026-10-04_msdzip_h0.py",
                    "hypothesis_benchmark.py", "preparation.py"}


def _inference_source(name):
    return name in _INFERENCE_FILES or name.startswith(("methods/", "segmentation/"))


def payload_sha256(arrays):
    result = hashlib.sha256()
    for name in ("reference", "source", "support"):
        value = np.ascontiguousarray(arrays[name])
        result.update(json.dumps([name, list(value.shape), value.dtype.str]).encode())
        result.update(value.tobytes())
    return result.hexdigest()


def model_identity(metadata):
    """Exclude only runtime/input-dependent fields; retain weights and settings."""
    result = stable_metadata(metadata)
    for key in _RUNTIME_METADATA:
        result.pop(key, None)
    environment = result.get("worker_environment", {})
    if isinstance(environment.get("source_sha256"), dict):
        environment["source_sha256"] = {name: value for name, value in environment["source_sha256"].items()
                                       if _inference_source(name)}
    return result


def _verify_metadata(expected, actual, method):
    expected, actual = model_identity(expected), model_identity(actual)
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f"{method}: изменилось происхождение модели/настройки: {key}")


def _file_hashes(metadata):
    """Collect recorded file checksums without searching for alternate weights."""
    found = {}
    if isinstance(metadata, dict):
        if isinstance(metadata.get("path"), str) and isinstance(metadata.get("sha256"), str):
            found[metadata["path"]] = metadata["sha256"]
        if metadata.get("checkpoint_path") and metadata.get("checkpoint_sha256"):
            found[metadata["checkpoint_path"]] = metadata["checkpoint_sha256"]
        for value in metadata.values():
            for path, checksum in _file_hashes(value).items():
                if path in found and found[path] != checksum:
                    raise ValueError(f"Противоречивые хеши исходной модели: {path}")
                found[path] = checksum
    elif isinstance(metadata, list):
        for value in metadata:
            found.update(_file_hashes(value))
    return found


def _recorded_method_contract(method, manifest, source, device):
    """Resolve saved options and hashes; callers must verify actual asset bytes."""
    config = manifest["source_config"]
    if not isinstance(config, dict):
        raise ValueError("source_config должен быть сохранённым объектом конфигурации")
    options = copy.deepcopy(config.get("method_options", {}).get(method, {}))
    rows = [r for r in _source_rows(manifest) if r.get("method") == method
            and r.get("status") == "completed" and r.get("variant", "frozen") ==
            ("current_train" if method.startswith("msdzip_") else "frozen")]
    # temporal-experiment writes inference_<variant>.json. Older consumers used
    # full_<method>.json; keep that layout compatible, but never use smoke weights.
    provenance_files = []
    for stage in ("inference", "full"):
        path = source / "method_provenance" / f"{stage}_{method}.json"
        if path.is_file():
            value = read_json(path)
            if not isinstance(value, dict) or not value:
                raise ValueError(f"{method}: пустое или некорректное происхождение модели: {path}")
            provenance_files.append((path, value))
    provenance_path, provenance = (provenance_files[0] if provenance_files else
        (None, next((r["method_metadata"] for r in rows if r.get("method_metadata")), {})))
    for path, value in provenance_files[1:]:
        if model_identity(value) != model_identity(provenance):
            raise ValueError(f"{method}: противоречивое происхождение модели: {provenance_path} и {path}")
    configured = [r["method_metadata"]["configured_options"] for r in rows
                  if r.get("method_metadata", {}).get("configured_options") is not None]
    for value in [provenance, *(value for _, value in provenance_files[1:])]:
        if value.get("configured_options") is not None:
            configured.append(value["configured_options"])
    if configured:
        if any(value != configured[0] for value in configured):
            raise ValueError(f"{method}: исходные единицы имеют разные настройки")
        for key, value in options.items():
            if key in configured[0] and configured[0][key] != value:
                raise ValueError(f"{method}: configured_options не совпадает с resolved_config: {key}")
        options.update(copy.deepcopy(configured[0]))
    if method not in {"rgb_diff", "ssim"}:
        options.setdefault("device", config.get("device", "cpu"))
    if method.startswith("msdzip_"):
        checkpoint = provenance.get("checkpoint_path") or options.get("checkpoint_path")
        checkpoint_hash = provenance.get("checkpoint_sha256")
        if not checkpoint or not checkpoint_hash:
            raise ValueError(f"{method}: нет записанного checkpoint_path/checkpoint_sha256; обучение не запускается")
        if options.get("checkpoint_path") and str(Path(options["checkpoint_path"]).expanduser().resolve()) != str(Path(checkpoint).expanduser().resolve()):
            raise ValueError(f"{method}: checkpoint противоречит исходной конфигурации")
        options["checkpoint_path"] = str(Path(checkpoint).expanduser().resolve())
        options.setdefault("worker_python", config.get("training_python") or provenance.get("worker_python")
                           or provenance.get("worker_environment", {}).get("executable"))
        if options.get("worker_python") is None:
            options.pop("worker_python", None)
        if provenance.get("checkpoint_dataset_verified"):
            fingerprint = provenance.get("input_sha256")
            if fingerprint:
                options.setdefault("dataset_fingerprint", fingerprint)
    if device is not None and method not in {"rgb_diff", "ssim"}:
        options["device"] = device
    # Do not enable downloads/training through an inherited convenience flag.
    if any(options.get(key) for key in ("download", "download_weights", "download-weights", "train", "auto_train")):
        raise ValueError(f"{method}: автоматическое обучение/скачивание запрещено")
    if method not in {"rgb_diff", "ssim"} and not provenance:
        raise ValueError(f"{method}: нет исходного происхождения модели")
    artifacts = _file_hashes(provenance)
    return {"options": options, "expected_metadata": provenance, "model_files_sha256": artifacts,
            "provenance_file": str(provenance_path) if provenance_path is not None else None,
            "provenance_sha256": sha256(provenance_path) if provenance_path is not None else None,
            "provenance_files_sha256": {str(path): sha256(path) for path, _ in provenance_files}}


def _method_contract(method, manifest, source, device):
    contract = _recorded_method_contract(method, manifest, source, device)
    for path, expected in contract["model_files_sha256"].items():
        actual_path = Path(path).expanduser().resolve()
        if not actual_path.is_file() or sha256(actual_path) != expected:
            raise ValueError(f"{method}: исходный файл модели отсутствует или изменился: {actual_path}")
    return contract


def task_arrays(pair, hypothesis, condition):
    h0 = hypothesis == "H0"
    support = pair["support"].copy()
    labels = np.where(support, 0, 255).astype(np.uint8) if h0 else pair["labels"].copy()
    return {"reference": pair["source" if h0 else "reference"].copy(),
            "source": pair["source" if condition == "original" else condition].copy(),
            "support": support, "labels": labels,
            "reference_bits": pair["source_bits" if h0 else "reference_bits"].copy(),
            "source_bits": pair["source_bits"].copy()}


def validate_output(output, support, method):
    scores = output.get("scores")
    if (not isinstance(scores, np.ndarray) or scores.dtype != np.float32 or scores.shape != support.shape
            or not np.isfinite(scores[support]).all() or not np.isnan(scores[~support]).all()
            or np.any(scores[support] < 0) or np.any(scores[support] > 1)):
        raise ValueError(f"{method}: неверная сетка/dtype/диапазон/поддержка карты scores")
    if method in NATIVE_METHODS and "native_prediction" not in output:
        raise ValueError(f"{method}: отсутствует авторская бинарная маска")
    for key in ("native_prediction", "raw_scores"):
        if key in output:
            value = output[key]
            dtype = np.bool_ if key == "native_prediction" else np.float32
            if value.dtype != dtype or value.shape != support.shape:
                raise ValueError(f"{method}: некорректный {key}")
            if key == "raw_scores" and not np.isfinite(value[support]).all():
                raise ValueError(f"{method}: нечисловой raw_scores на поддержке")
    if method in NATIVE_METHODS and not np.array_equal(scores[support], output["native_prediction"][support].astype(np.float32)):
        raise ValueError(f"{method}: scores расходится с авторской бинарной маской")


def _load_output(root, record, inputs, method):
    path = safe_path(root, record["artifact_path"])
    if sha256(path) != record["artifact_sha256"]:
        raise ValueError(f"Изменился сохранённый результат: {path}")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    if payload_sha256(arrays) != payload_sha256(inputs):
        raise ValueError(f"Сохранённый результат относится к другой RGB/support паре: {path}")
    validate_output(arrays, inputs["support"], method)
    return arrays


def _cache_records(manifest, geoscd_run, source):
    result = {}
    rows = [(source, row, "reused_source") for row in _source_rows(manifest)]
    overlay_contract = None
    if geoscd_run is not None:
        overlay = Path(geoscd_run).expanduser().resolve()
        saved_run = read_json(overlay / "run.json")
        overlay_contract = saved_run.get("contract", saved_run)
        if Path(overlay_contract.get("source_run", "")).expanduser().resolve() != source:
            raise ValueError("GeoSCD overlay относится к другому исходному запуску")
        rows.extend((overlay, read_json(path), "reused_geoscd") for path in sorted((overlay / "units").glob("*.json")))
    for root, row, origin in rows:
        if (row.get("status") != "completed" or row.get("domain") != "real" or row.get("split") != "val"
                or row.get("mode") != "previous" or row.get("method") not in ALLOWED_METHODS):
            continue
        method = row["method"]
        if row.get("variant", "frozen") != ("current_train" if method.startswith("msdzip_") else "frozen"):
            continue
        if origin == "reused_geoscd" and method != "geoscd":
            continue
        key = (method, row["sequence_id"], int(row["frame"]))
        if key in result and origin == "reused_source":
            raise ValueError(f"Неоднозначный исходный кэш: {key}")
        if key not in result:
            result[key] = (root, row, origin)
    return result, overlay_contract


def _event(out, event, **fields):
    with (out / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"timestamp": time.time(), "event_type": event, **fields}, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _snapshot_gpu(out):
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=15)
        value = f"returncode={result.returncode}\n{result.stdout}\n{result.stderr}"
    except (OSError, subprocess.TimeoutExpired) as error:
        value = f"nvidia-smi: {error}\n"
    path = out / "logs" / f"gpu-{time.time_ns()}.txt"
    path.write_text(value, encoding="utf-8")
    print(f"Состояние GPU: {path}. Другие процессы не изменяются.", flush=True)


def run(prepared_path, selection_path, out_path, methods=None, geoscd_run=None,
        resume=False, retry_failed=False, device=None, pool_factory=None):
    prepared = Path(prepared_path).expanduser().resolve()
    manifest_path = prepared / "manifest.json" if prepared.is_dir() else prepared
    prepared = manifest_path.parent
    selection_path, out = (Path(value).expanduser().resolve() for value in (selection_path, out_path))
    manifest, selection = read_json(manifest_path), read_json(selection_path)
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "real_robustness_prepared":
        raise ValueError("Нужен подготовленный manifest real_robustness_prepared schema 1")
    if (selection.get("schema_version") != 1 or selection.get("reviewed") is not True
            or selection.get("manifest_sha256") != sha256(manifest_path)):
        raise ValueError("Нужен визуально проверенный selection с точным SHA-256 манифеста")
    ids = selection.get("pair_ids")
    if not isinstance(ids, list) or not ids or any(not isinstance(x, str) for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("selection.pair_ids должен быть непустым списком уникальных идентификаторов")
    pairs = {row["pair_id"]: row for row in manifest["pairs"]}
    if len(pairs) != len(manifest["pairs"]) or any(key not in pairs or pairs[key].get("status", "ready") != "ready" for key in ids):
        raise ValueError("Выбор содержит неизвестные/непригодные пары или манифест имеет дубликаты")
    methods = tuple(DEFAULT_METHODS if methods is None else methods)
    if not methods or len(set(methods)) != len(methods) or set(methods) - ALLOWED_METHODS:
        raise ValueError("Нужен непустой список уникальных поддерживаемых методов")
    if retry_failed and not resume:
        raise ValueError("--retry-failed требует --resume")
    source = Path(manifest["source_run"]).expanduser().resolve()
    repo = Path(manifest["repo_path"]).expanduser().resolve()
    protected = [prepared, source, Path(manifest["snapshot"]).expanduser().resolve()]
    if geoscd_run:
        protected.append(Path(geoscd_run).expanduser().resolve())
    if any(out == p or out in p.parents or p in out.parents for p in protected):
        raise ValueError("Выходной каталог должен быть отдельным от входных запусков")
    if out.exists() and not resume:
        raise FileExistsError(f"Каталог существует; продолжение только с --resume: {out}")
    if resume and not (out / "run.json").is_file():
        raise ValueError("Нет run.json для продолжения")
    for filename, expected in manifest.get("metadata_sha256", {}).items():
        path = Path(filename).expanduser().resolve()
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Изменились исходные метаданные: {filename}")
    # Verify every selected artifact before any model/GPU work.
    for key in ids:
        if not load_pair(prepared, pairs[key])["support"].any():
            raise ValueError(f"Нет геометрической поддержки выбранной пары: {key}")
    model_contracts = {}
    for method in methods:
        print(f"Проверка записанных настроек и хешей весов: {method}", flush=True)
        model_contracts[method] = _method_contract(method, manifest, source, device)
    cached, overlay_contract = _cache_records(manifest, geoscd_run, source)
    relevant_paths = [Path(__file__), Path(__file__).with_name("robustness_common.py"),
                      Path(__file__).with_name("source_unit_metadata.py"),
                      Path(__file__).with_name("geoscd_real_retry.py")]
    relevant_paths += [path for path in (repo / "facade_change").rglob("*.py")
                       if _inference_source(path.relative_to(repo / "facade_change").as_posix())]
    relevant_paths.append(repo / "third_party" / "2026-10-04_msdzip_compress_model.py")
    selected_cache = {}
    for key in ids:
        pair = pairs[key]
        original_inputs = task_arrays(load_pair(prepared, pair), "H1", "original")
        for method in methods:
            cache_key = (method, pair["sequence_id"], int(pair["frame"]))
            if cache_key not in cached:
                continue
            cache_root, row, origin = cached[cache_key]
            if row.get("building_id") != pair["building_id"]:
                raise ValueError("Исходный кэш относится к другому фасаду")
            _verify_metadata(model_contracts[method]["expected_metadata"], row.get("method_metadata", {}), method)
            _load_output(cache_root, row, original_inputs, method)
            selected_cache[digest(list(cache_key))] = {"root": str(cache_root), "origin": origin,
                                                     "record_sha256": digest(row), "artifact_sha256": row["artifact_sha256"]}
    contract = {"schema_version": 1, "prepared_path": str(manifest_path), "selection_path": str(selection_path),
                "manifest_sha256": sha256(manifest_path), "selection_sha256": sha256(selection_path),
                "pair_ids": ids, "methods": list(methods), "tasks": [list(x) for x in TASKS],
                "models": model_contracts, "geoscd_run": str(Path(geoscd_run).expanduser().resolve()) if geoscd_run else None,
                "geoscd_contract": overlay_contract,
                "cached_originals": selected_cache,
                "code_sha256": {str(path): sha256(path) for path in relevant_paths if path.is_file()}}
    out.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Этот каталог уже обрабатывается другим процессом") from error
        if resume and read_json(out / "run.json").get("contract") != contract:
            raise ValueError("Изменился контракт продолжения: данные/выбор/методы/веса/код")
        return _process(prepared, manifest, pairs, out, contract, cached, retry_failed, pool_factory)


def _process(prepared, manifest, pairs, out, contract, cached, retry_failed, pool_factory):
    for name in ("maps", "units", "attempts", "logs", "method_provenance"):
        (out / name).mkdir(exist_ok=True)
    previous = read_json(out / "run.json") if (out / "run.json").is_file() else {}
    run_record = {"schema_version": 1, "kind": "real_robustness_run", "contract": contract,
                  "prepared_path": contract["prepared_path"], "selection_path": contract["selection_path"],
                  "manifest_sha256": contract["manifest_sha256"], "selection_sha256": contract["selection_sha256"],
                  "methods": contract["methods"], "started_at": previous.get("started_at", time.time()),
                  "status": "running", "scope": "Reviewed real VAL pairs; fixed weights; no threshold fitting; PREVIOUS only"}
    atomic_json(out / "run.json", run_record)
    _event(out, "resumed" if previous else "started", contract_sha256=digest(contract))
    results, method_failures, pool = [], {}, None
    status, fatal = "completed", None
    total = len(contract["pair_ids"]) * len(contract["methods"]) * len(TASKS)

    def save(record, arrays=None):
        identifier = record["unit_id"]
        if arrays is not None:
            path = out / "maps" / f"{identifier}.npz"
            atomic_npz(path, arrays)
            record.update(artifact_path=str(path.relative_to(out)), artifact_sha256=sha256(path))
        attempt = len(list((out / "attempts").glob(f"{identifier}-*.json"))) + 1
        record["attempt"] = attempt
        atomic_json(out / "attempts" / f"{identifier}-{attempt:04d}.json", record)
        atomic_json(out / "units" / f"{identifier}.json", record)
        _event(out, "unit_" + record["status"], unit_id=identifier, method=record["method"],
               pair_id=record["pair_id"], hypothesis=record["hypothesis"], condition=record["condition"], attempt=attempt)
        results.append(record)
        atomic_json(out / "progress.json", {"processed": len(results), "total": total,
                    "completed": sum(r["status"] == "completed" for r in results),
                    "failed": sum(r["status"] == "failed" for r in results)})

    try:
        print(f"Устойчивость: пар {len(contract['pair_ids'])}, методов {len(contract['methods'])}, задач {total}; "
              "4 новых сравнения + исходная пара на каждый метод/пару.", flush=True)
        for method in contract["methods"]:
            model = contract["models"][method]
            options = model["options"]
            expected = model["expected_metadata"]
            active_metadata, method_failed = None, False
            try:
                for key in contract["pair_ids"]:
                    if method_failed:
                        break
                    pair = pairs[key]
                    original = load_pair(prepared, pair)
                    for hypothesis, condition in TASKS:
                        inputs = task_arrays(original, hypothesis, condition)
                        identifier = digest([key, method, hypothesis, condition])[:32]
                        current = {"unit_id": identifier, "pair_id": key, "method": method,
                                   "variant": "current_train" if method.startswith("msdzip_") else "frozen",
                                   "variant_id": method, "domain": "real", "split": "val", "mode": "previous",
                                   "target": "step_event", "hypothesis": hypothesis, "condition": condition,
                                   "sequence_id": pair["sequence_id"], "frame": int(pair["frame"]),
                                   "building_id": pair["building_id"], "source_artifact_sha256": pair["artifact_sha256"],
                                   "source_input_unit_id": pair.get("source_unit_id"), "input_sha256": payload_sha256(inputs),
                                   "output_kind": "native_mask" if method in NATIVE_METHODS else "score"}
                        marker = out / "units" / f"{identifier}.json"
                        attempts = sorted((out / "attempts").glob(f"{identifier}-*.json"))
                        saved = read_json(attempts[-1]) if attempts else (read_json(marker) if marker.is_file() else None)
                        label = f"[{len(results)+1}/{total}] {method} {key} {hypothesis}/{condition}"
                        if saved:
                            if any(saved.get(k) != v for k, v in current.items()):
                                raise ValueError(f"Изменилась сохранённая единица: {identifier}")
                            if saved["status"] == "completed":
                                arrays = _load_output(out, saved, inputs, method)
                                for name in ("labels", "reference_bits", "source_bits"):
                                    if not np.array_equal(arrays[name], inputs[name]):
                                        raise ValueError(f"Изменилась оценочная разметка сохранённой единицы: {name}")
                                if not marker.is_file() or read_json(marker) != saved:
                                    atomic_json(marker, saved)
                                results.append(saved)
                                print(label + " — уже готово", flush=True)
                                continue
                            if saved["status"] == "failed" and not retry_failed:
                                results.append(saved)
                                print(label + " — сохранённый отказ; повтор с --retry-failed", flush=True)
                                continue
                        print(label + " — обработка", flush=True)
                        started = time.monotonic()
                        cache_key = (method, pair["sequence_id"], int(pair["frame"]))
                        if hypothesis == "H1" and condition == "original" and cache_key in cached:
                            root, source_record, origin = cached[cache_key]
                            _verify_metadata(expected, source_record.get("method_metadata", {}), method)
                            reused = _load_output(root, source_record, inputs, method)
                            # Source labels were intentionally unknown; use the prepared GT only here.
                            output = {name: value for name, value in reused.items()
                                      if name in {"scores", "raw_scores", "native_prediction", "semantic_delta",
                                                  "uncertainty_reference", "uncertainty_source", "probabilities_reference", "probabilities_source"}}
                            current.update(status="completed", origin=origin, source_result_unit_id=source_record["unit_id"],
                                           source_result_sha256=source_record["artifact_sha256"],
                                           method_metadata=source_record.get("method_metadata", {}), elapsed_seconds=time.monotonic()-started)
                            save(current, {**inputs, **output})
                            print(label + " — исходный результат переиспользован", flush=True)
                            continue
                        phase = "initialization"
                        try:
                            if pool is None:
                                factory = pool_factory
                                if factory is None:
                                    from facade_change.methods.remote import RemotePool, _json_value
                                    factory = make_geoscd_pool(RemotePool, _json_value)
                                pool = factory(log_dir=out / "logs")
                                _snapshot_gpu(out)
                            if active_metadata is None:
                                with WorkerProgress(pool, label + " — инициализация"):
                                    active_metadata = pool.activate(method, options)
                                _verify_metadata(expected, active_metadata, method)
                                model_path = out / "method_provenance" / f"{method}.json"
                                identity = model_identity(active_metadata)
                                if model_path.is_file() and read_json(model_path) != identity:
                                    raise ValueError(f"{method}: модель или окружение изменились при продолжении")
                                if not model_path.is_file():
                                    atomic_json(model_path, identity)
                                _event(out, "method_initialized", method=method)
                            phase = "score"
                            with WorkerProgress(pool, label + " — расчёт"):
                                inferred = pool.score(method, options, inputs["reference"], inputs["source"], inputs["support"])
                            output = {name: value for name, value in inferred.items()
                                      if name in {"scores", "native_prediction", "raw_scores"}}
                            output.update(inferred.get("auxiliary_arrays", {}))
                            validate_output(output, inputs["support"], method)
                            metadata = inferred.get("metadata", active_metadata)
                            _verify_metadata(active_metadata, metadata, method)
                            current.update(status="completed", origin="inference", method_metadata=metadata,
                                           elapsed_seconds=time.monotonic()-started)
                            save(current, {**inputs, **output})
                            print(label + f" — готово, {current['elapsed_seconds']:.1f} с", flush=True)
                        except Exception as error:
                            message = f"{type(error).__name__}: {error}"
                            current.update(status="failed", origin="inference", error=message, failure_phase=phase,
                                           method_metadata=active_metadata or expected,
                                           stderr_log=str(getattr(pool, "stderr_path", "")),
                                           elapsed_seconds=time.monotonic()-started,
                                           worker_retained=bool(getattr(pool, "last_worker_retained", False)))
                            save(current)
                            print(label + f" — отказ: {message}", flush=True)
                            recoverable = (method == "geoscd" and phase == "score" and str(error).startswith(
                                "Inference worker failed during score: " + RECOVERABLE_SCORE_ERROR + "; stderr log: "))
                            if not recoverable:
                                method_failed = True
                                method_failures[method] = message
                                _event(out, "method_failed", method=method, phase=phase, error=message)
                                break
                            if not getattr(pool, "last_worker_retained", False):
                                active_metadata = None
            finally:
                if pool is not None:
                    pool.release()
                    pool = None
    except KeyboardInterrupt:
        status = "interrupted"
        print("Остановлено пользователем. Готовые карты сохранены; продолжение с --resume.", flush=True)
    except Exception as error:
        status, fatal = "failed_validation", f"{type(error).__name__}: {error}"
    finally:
        if pool is not None:
            pool.release()
        completed = sum(row["status"] == "completed" for row in results)
        failed = sum(row["status"] == "failed" for row in results)
        if status == "completed" and (failed or method_failures):
            status = "completed_with_failures"
        summary = {"schema_version": 1, "status": status, "total": total, "completed": completed,
                   "failed": failed, "unprocessed": total-len(results), "method_failures": method_failures,
                   "error": fatal, "results": results, "pair_ids": contract["pair_ids"], "methods": contract["methods"]}
        atomic_json(out / "summary.json", summary)
        run_record.update(status=status, finished_at=time.time(), completed=completed, failed=failed,
                          unprocessed=total-len(results), method_failures=method_failures, error=fatal)
        atomic_json(out / "run.json", run_record)
        _event(out, "finished", status=status, completed=completed, failed=failed, unprocessed=total-len(results))
        print(f"Устойчивость: готово {completed}/{total}, отказов {failed}, не обработано {total-len(results)}. {out / 'summary.json'}", flush=True)
    if fatal:
        raise RuntimeError(fatal)
    return summary


def control_output(scorer, inputs):
    """Call the registry adapter with only the native RGBs and geometric support."""
    support = inputs["support"]
    if support.any():
        scores = scorer(inputs["reference"].copy(), inputs["source"].copy(), support.copy())
    else:
        scores = np.full(support.shape, np.nan, np.float32)
    output = dict(scores=scores)
    if scorer.metadata["output_kind"] == "native_mask":
        output["native_prediction"] = scorer.native_prediction
    return _validated_output(output, support, scorer.metadata["method"])


def _validated_output(output, support, method):
    scores = output["scores"]
    try:
        validate_output(output, support, method)
    except ValueError:
        # Preserve a missing-coverage diagnostic only. Invalid type, grid, range,
        # infinities or invalid border still fail. Never change G or the labels.
        if (not isinstance(scores, np.ndarray) or scores.shape != support.shape
                or scores.dtype != np.float32 or not np.isnan(scores[support]).any()):
            raise
        validate_output(output, support & ~np.isnan(scores), method)
    return dict(output, method_support=np.isfinite(scores))


def _clean_calibration(record, arrays, fpr_target):
    reports = importlib.import_module("facade_change.research.2026-10-14_temporal_reports")
    if (record["cohort"] != "calibration" or record["condition"] != "shift_0"
            or record["split"] != "val" or record["hypothesis"] != "H0"
            or not np.array_equal(arrays["method_support"], arrays["support"])):
        raise ValueError("Need one complete clean synthetic VAL H0 control per method")
    selection = dict(record, building_id=record["group_id"], arm="clean")
    result = reports.calibrate_thresholds(
        [dict(record=selection, arrays=arrays)], fpr_targets=(fpr_target,))
    if result["status"] != "calibrated":
        raise ValueError("Missing synthetic VAL H0 calibration")
    return dict(result, method=record["method"], variant=record["variant"],
                mode=record["mode"], target=record["target"], nuisances=["shift_0"])


def _control_maps(store, cases):
    from facade_change.methods.registry import make_method
    from .robustness_report import control_metrics, control_tables

    rows, calibration = [], []
    config = store.record["config"]
    for method in config["methods"]:
        scorer = make_method(method)
        kind = scorer.metadata["output_kind"]
        fixed = None
        for pair, inputs, parameters in cases:
            cohort, condition = pair["cohort"], parameters["id"]
            unit_id = digest([pair["pair_id"], method, condition])[:32]
            record = {k: pair[k] for k in ("cohort", "pair_id", "group_id", "split", "hypothesis")}
            record.update(unit_id=unit_id, method=method, condition=condition,
                          domain="synthetic", mode="previous", target="step_event", variant="frozen",
                          output_kind=kind, input_sha256=payload_sha256(inputs),
                          source_artifact_sha256=pair["artifact_sha256"])
            start = time.perf_counter()
            arrays = {**inputs, **control_output(scorer, inputs)}
            seconds = time.perf_counter() - start
            if cohort == "calibration" and kind == "score":
                if fixed is not None:
                    raise ValueError("Duplicate synthetic calibration")
                result = _clean_calibration(record, arrays, config["fpr_target"])
                fixed = result["choices"][0]["threshold"]
                calibration.append(result)
                store.event("threshold_frozen", method=method, threshold=fixed, source_unit_id=unit_id)
            if kind == "native_mask":
                threshold, operator, origin = None, "native", "author_native"
            elif cohort == "diagnostic":
                threshold, operator, origin = .5, ">=", "D_arithmetic_only"
            else:
                if fixed is None:
                    raise ValueError("Missing frozen control threshold")
                threshold, operator, origin = fixed, ">", "clean_synthetic_VAL_H0"
            record.update(threshold=threshold, operator=operator, threshold_source=origin,
                          **control_metrics(arrays, kind, threshold, operator))
            saved = store.save_unit(dict(record, method_metadata=scorer.metadata,
                                         nuisance_parameters=parameters, elapsed_seconds=seconds,
                                         shape_hw=list(inputs["support"].shape)), arrays)
            rows.append(dict(record, artifact_path=saved["artifact_path"],
                             artifact_sha256=saved["artifact_sha256"]))
    atomic_json(store.out / "thresholds.json", calibration)
    return dict(calibration=calibration, **control_tables(store.out, rows))


def controls(out_path, *, synthetic, passport=None):
    """Use the project's RunStore for a new CPU diagnostic or read-only X1 check."""
    from . import robustness_prepare as prep

    if type(synthetic) is not bool or synthetic == (passport is not None):
        raise ValueError("Choose synthetic controls or X1 preflight with one passport")
    mode = "synthetic" if synthetic else "preflight"
    config = dict(task="CD-001", mode=mode, device="cpu", methods=[], seed=None,
                  passport=None if synthetic else str(Path(passport).expanduser().resolve()),
                  coordinates="reference native [y,x], pixel centres, RGB last, half-open slices",
                  source_to_reference=np.eye(3).tolist(), signal="uint8 RGB without EXIF rotation")
    if synthetic:
        config.update(methods=["rgb_diff", "ssim"], seed=42, fpr_target=.05,
                      dataset="CD-001-procedural-v1", split_version="fixture-v1",
                      date_source="procedural ticks t0..t3", category_to_channel={"element": 0, "defect": 1},
                      matrix_shape_hw=list(prep.CONTROL_SHAPE), conditions=prep.CONTROL_SPECS,
                      small_change_yx=[[10, 12], [34, 36]], calibration="clean synthetic VAL H0")
    return _cpu_run(out_path, config, "real_robustness_controls", _run_controls)


def _run_controls(store, fp, contract, x1):
    from . import robustness_prepare as prep

    config, out = store.record["config"], store.out
    mode, passport = config["mode"], config["passport"]
    synthetic = mode == "synthetic"
    if synthetic:
        passport = x1.write_fixture(out / "fixture")
    readiness, external = x1.read_pair(Path(passport), fp)
    pairs, cases, history = [], [], None
    if synthetic:
        readiness["visibility"] = "known_unoccluded_fixture"
        pairs, cases, history = prep.prepare_controls(
            out, config["seed"], passport, readiness["passport"], external)
    else:
        readiness["visibility"] = "unknown"
        readiness["unknown_fields"].append("visibility")
    store.contract(dict(contract, pairs=pairs, x1=readiness, history=history))
    summary = dict(mode=mode, x1=readiness, no_model_inference=not synthetic)
    if synthetic:
        summary.update(history=history, **_control_maps(store, cases))
        for pair in pairs:
            if sha256(out / pair["artifact_path"]) != pair["artifact_sha256"]:
                raise ValueError("Changed original control input")
    incomplete = any(
        row["status"] != "completed" and not (
            row["cohort"] == "diagnostic" and row["pair_id"] == "D"
            and row["condition"] == "fully_hidden" and row["status"] == "unavailable"
            and row["reason"] == "empty_evaluation_support"
        )
        for key in ("per_pair", "diagnostics") for row in summary.get(key, [])
    )
    if incomplete:
        summary["reason"] = "incomplete_control_coverage"
    return summary


def _peak_rss_bytes():
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


class _ConditionInputs(Fingerprints):
    """CD-008 distinguishes a fresh input from an explicitly missing recorded hash."""

    _fresh = object()

    def add(self, path, expected=_fresh):
        if expected is self._fresh:
            return super().add(path)
        if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
            raise ValueError(f"Missing or invalid recorded SHA-256 for {path}")
        return super().add(path, expected)


def _bind_condition_json(store, name, issued):
    """Pin the digest of the issued document separately from input fingerprints."""
    payload = (store.out / name).read_bytes()
    checksum = hashlib.sha256(payload).hexdigest()
    if name == "experiment_contract.json":
        with (store.out / "events.jsonl").open(encoding="utf-8") as events:
            logged = [e.get("contract_sha256") for e in map(json.loads, events)
                      if e["event_type"] == "preflight_verified"]
        if logged != [checksum]:
            raise ValueError(f"Preflight digest mismatch for {name}")
    try:
        actual = digest(json.loads(payload))
    except ValueError as exc:
        raise ValueError(f"Invalid committed {name}") from exc
    if actual != digest(issued):
        raise ValueError(f"Committed {name} differs from the issued document")
    store.condition_hashes[name] = checksum


def _cpu_run(out_path, config, kind, operation):
    """Use one append-only RunStore lifecycle for local diagnostics."""
    x1 = importlib.import_module(".2026-12-16_x1_pair", __package__)
    temporal = importlib.import_module("facade_change.2026-10-14_temporal_experiment")
    started = time.perf_counter()
    mode = config["mode"]
    store = temporal.RunStore(out_path, config)
    out = store.out
    full = config.get("all_conditions")
    fp = _ConditionInputs() if full else Fingerprints()
    if full:
        # Separate from the input contract. Only this run can commit these units.
        store.condition_units = {}
        store.condition_hashes = {}
    try:
        store.record.update(kind=kind)
        if full:
            _bind_condition_json(store, "request.json", config)
        if mode != "local":
            store.record["real_run_ready"] = False
        scripts = ("real_robustness.py", "robustness_common.py", "robustness_report.py",
                   "real_gt_metrics.py", "robustness_run.py", "robustness_prepare.py",
                   "real_gt_calibration.py", Path(x1.__file__).name)
        sources = {name: sha256(Path(__file__).with_name(name)) for name in scripts}
        if kind == _COMPRESSION_KIND:
            from facade_change.methods import compression

            package = Path(compression.__file__).parents[1]
            for name in ("methods/compression.py", "methods/base.py",
                         "history_features.py", "io.py",
                         "2026-10-04_msdzip_h0.py",
                         Path(temporal.__file__).name):
                sources[name] = sha256(package / name)
        store.record["code_sha256"] = sources
        atomic_json(out / "run.json", store.record)
        contract = dict(config=config, code_sha256=sources, inputs=fp.files)
        summary = operation(store, fp, contract, x1)
        if not full:
            store.records()  # Authenticate saved NPZs before declaring success.
        fp.verify()
        # A batch owns no top-level units. Publish only the children whose
        # accepted hashes still match, never a new recursive snapshot of them.
        artifacts = _finish_pairs(store, summary) if kind == _BATCH_KIND else {}
        if full and kind not in (_BATCH_KIND, _COMPRESSION_KIND):
            artifacts = _condition_files(store)
            _check_condition_rows(store, summary)
        incomplete = bool(summary.get("reason"))
        status = "completed_with_failures" if incomplete else "completed"
        cost = dict(scope=mode, elapsed_seconds=time.perf_counter() - started,
                    process_peak_rss_bytes=_peak_rss_bytes())
        summary.update(status=status, run_id=store.record["run_id"], cost=cost)
        if full and kind in (_BATCH_KIND, _COMPRESSION_KIND):
            artifacts.update(_publish_matrix(store, summary, fp))
        else:
            atomic_json(out / "summary.json", summary)
            top_level = full or kind == _BATCH_KIND
            files = out.iterdir() if top_level else out.rglob("*")
            excluded = ("run.json", "events.jsonl", ".run.lock")
            artifacts.update({
                str(p.relative_to(out)): sha256(p) for p in sorted(files)
                if p.is_file() and p.name not in excluded
                and (not full or p.name not in artifacts)})
        store.finish(status, cost=cost, artifact_sha256=artifacts, reason=summary.get("reason"))
        return summary
    except BaseException as exc:
        store.finish("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                     inputs=fp.files, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        store.close()


def _fixture_thresholds(request, fp, environment):
    """Reuse the two CD-001 operating points, never a free-form threshold file."""
    root = Path(request["fixture_run"])
    methods = request["methods"]
    fp.add(root / "run.json")
    run = read_json(root / "run.json")
    config = run["config"]
    if (run["kind"] != "real_robustness_controls" or run["status"] != "completed"
            or config.get("mode") != "synthetic" or config.get("fpr_target") != .05
            or config.get("dataset") != "CD-001-procedural-v1"):
        raise ValueError("Expected a completed CD-001 synthetic controls run")
    for name in ("methods/rgb.py", "methods/base.py", "methods/registry.py"):
        if run["environment"]["source_sha256"][name] != environment["source_sha256"][name]:
            raise ValueError(f"Fixture scorer changed since calibration: {name}")

    if request["mode"] == "x1":
        fp.add(request["passport"], run["artifact_sha256"]["fixture/x1-passport.json"])
    else:
        path = Path(request["prepared"])
        fp.add(path / "manifest.json" if path.is_dir() else path,
               run["artifact_sha256"]["fixture/local/manifest.json"])
    return _control_thresholds(root, run, methods, fp)


def _control_thresholds(root, run, methods, fp):
    """Authenticate the CD-001 points, including the clean VAL markers and score files."""
    def checked(relative, expected=None):
        path = safe_path(root, relative)
        checksum = fp.add(path, run["artifact_sha256"][relative])
        if expected is not None and checksum != expected:
            raise ValueError("Calibration map differs from unit marker")
        return path

    calibration = read_json(checked("thresholds.json"))
    frozen = {}
    for item in calibration:
        method = item["method"]
        if (method not in methods or method in frozen or item["status"] != "calibrated"
                or item["selection_domain"] != "synthetic" or item["selection_split"] != "val"
                or item["selection_arm"] != "clean" or item["nuisances"] != ["shift_0"]
                or item["prediction_rule"] != "score > threshold"):
            raise ValueError("Expected one clean synthetic VAL H0 threshold per method")
        unit_id, = item["source_unit_ids"]
        choice, = item["choices"]
        threshold = choice["threshold"]
        unit = read_json(checked(f"units/{unit_id}.json"))
        expected = dict(unit_id=unit_id, method=method, status="completed", split="val",
                        domain="synthetic", cohort="calibration", hypothesis="H0",
                        condition="shift_0", operator=">", threshold=threshold)
        if (any(unit.get(k) != v for k, v in expected.items())
                or choice["fpr_target"] != .05 or not 0 <= choice["h0_pixel_fpr"] <= .05
                or type(threshold) not in (int, float) or not 0 <= threshold <= 1):
            raise ValueError("Invalid frozen synthetic control")
        checked(unit["artifact_path"], unit["artifact_sha256"])
        frozen[method] = dict(threshold=threshold, operator=">", fpr_target=.05,
                              threshold_source="clean_synthetic_VAL_H0",
                              calibration_unit_id=unit_id, calibration_run_id=run["run_id"])
    if set(frozen) != set(methods):
        raise ValueError("Missing frozen fixture threshold")
    return frozen


def score_pair(out_path, *, pair_id, prepared=None, selection=None, passport=None,
               fixture_run=None):
    """Explicit CPU smoke check on one reviewed VAL pair or generated fixture."""
    if ((prepared is None) == (passport is None)
            or (prepared is None) != (selection is None)):
        raise ValueError("Choose prepared + selection or one X1 passport")
    paths = dict(prepared=prepared, selection=selection, passport=passport,
                 fixture_run=fixture_run)
    config = dict(task="CD-002", mode="local" if prepared is not None else "x1",
                  pair_id=pair_id, device="cpu", methods=["rgb_diff", "ssim"],
                  coordinates="native reference [y,x]", signal="original aligned uint8 RGB")
    for key, path in paths.items():
        config[key] = str(Path(path).expanduser().resolve()) if path is not None else None
    out = Path(out_path).expanduser().resolve()
    for key in ("prepared", "fixture_run"):
        if config[key] is not None:
            root = Path(config[key])
            if root.is_file():
                root = root.parent
            if root == out or root in out.parents:
                raise ValueError("Keep the score output separate from the input run")
    return _cpu_run(out_path, config, "real_robustness_pair", _score_pair)


def _score_pair(store, fp, contract, x1):
    from facade_change.methods.registry import make_method
    from .robustness_prepare import reviewed_pair
    from .robustness_report import pair_metrics

    config = store.record["config"]
    mode, pair_id = config["mode"], config["pair_id"]
    fixture = config["fixture_run"] is not None
    summary = dict(mode=mode, scope="project_pair_diagnostics", official_score=None,
                   visibility="unknown")
    if mode == "local":
        pair, inputs = reviewed_pair(config["prepared"], config["selection"], pair_id,
                                     fp, fixture=fixture)
    else:
        report, inputs = x1.read_pair(config["passport"], fp)
        doc = report["passport"]
        if doc["pair_id"] != pair_id:
            raise ValueError("Selected pair_id differs from X1 passport")
        if not fixture:
            raise ValueError("Real X1 blocked: official_protocol_unverified, "
                             "split_membership_unverified. Use controls --preflight")
        report["visibility"] = "unknown"
        report["unknown_fields"].append("visibility")
        summary["x1"] = report
        pair = {k: doc[k] for k in ("pair_id", "group_id", "group_unit", "split", "dataset")}
        pair.update(domain="synthetic", label_source="x1_change_mask",
                    artifact_sha256=fp.files[config["passport"]])
    frozen = {}
    if fixture:
        x1.require_fixture(inputs, summary.get("x1", {}).get("passport"))
        frozen = _fixture_thresholds(config, fp, store.record["environment"])
    inputs["evaluable"] = inputs["support"] & (inputs["labels"] != 255)
    summary.update(pair=pair, shape_hw=list(inputs["support"].shape),
                   input_sha256=payload_sha256(inputs))
    store.contract(dict(contract, **summary, operating_points=frozen))
    summary["per_pair"] = []
    for method in config["methods"]:
        scorer = make_method(method)
        start = time.perf_counter()
        arrays = dict(inputs, **control_output(scorer, inputs))
        elapsed = time.perf_counter() - start
        point = frozen.get(method, dict(threshold=None))
        diagnostics, prediction = pair_metrics(arrays, point["threshold"])
        if prediction is not None:
            arrays["prediction"] = prediction
        if diagnostics["status"] != "completed":
            summary["reason"] = diagnostics["reason"]
        record = dict(unit_id=digest([mode, pair_id, method])[:32], method=method,
                      scope=summary["scope"], visibility=summary["visibility"],
                      pair_id=pair_id, domain=pair["domain"], split=pair["split"], route=mode,
                      input_sha256=summary["input_sha256"], output_kind="score",
                      source_artifact_sha256=pair["artifact_sha256"], **point, **diagnostics)
        saved = store.save_unit(dict(record, method_metadata=scorer.metadata,
                                     elapsed_seconds=elapsed), arrays)
        summary["per_pair"].append(dict(record, artifact_path=saved["artifact_path"],
                                        artifact_sha256=saved["artifact_sha256"]))
    return summary


def _layer_fixture_backbone():
    """Deterministic CPU plumbing check. No learned parameters or downloads."""
    import torch

    class Substitute(torch.nn.Module):
        patch_size = 14
        embed_dim = 384
        n_blocks = 12

        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(torch.nn.Tanh() for _ in range(self.n_blocks))
            self.norm = torch.nn.LayerNorm(self.embed_dim, elementwise_affine=False)

        def forward_features(self, image):
            pooled = torch.nn.functional.avg_pool2d(image, 14, 14)
            patches = pooled.flatten(2).transpose(1, 2).repeat(1, 1, self.embed_dim // 3)
            tokens = torch.cat([torch.zeros_like(patches[:, :1]), patches], dim=1)
            for block in self.blocks:
                tokens = block(tokens)
            return {"x_norm_patchtokens": self.norm(tokens)[:, 1:]}

    return Substitute()


class LayerWeightError(ValueError):
    """Invalid run-wide diagnostic vector, detected before any scoring."""


def _weighted_spec(weights):
    """Freeze the supplied binary64 values without rescaling or fitting them."""
    if not isinstance(weights, (list, tuple, np.ndarray)) or np.ndim(weights) != 1:
        raise LayerWeightError("--layer-weights requires one ordered vector")
    values = tuple(weights)
    if (len(values) != len(_MEAN_BLOCKS)
            or any(isinstance(w, bool) or not isinstance(w, Real) or not 0 <= w < math.inf
                   for w in values)):
        raise LayerWeightError("--layer-weights requires four finite nonnegative weights")
    if (max(values) > 1 + _WEIGHT_SUM_ATOL
            or abs(math.fsum(values) - 1) > _WEIGHT_SUM_ATOL):
        raise LayerWeightError(f"--layer-weights must sum to 1 within {_WEIGHT_SUM_ATOL}")
    spec = dict(input_blocks=list(_MEAN_BLOCKS), weights=[float(w) for w in values],
                aggregation="weighted_sum", accumulator_dtype="float64",
                weight_source="user_supplied", weight_purpose="fixed_diagnostic",
                weight_sum_atol=_WEIGHT_SUM_ATOL)
    fingerprint = digest(spec)
    return dict(spec, weight_spec_sha256=fingerprint,
                variant=f"weighted_2_5_8_11_{fingerprint[:16]}")


def _head_parameter_sha256(parameters):
    """Hash the 13 little-endian float32 values in sorted parameter name order."""
    return hashlib.sha256(b"".join(np.asarray(parameters[k], dtype="<f4").tobytes()
                                   for k in sorted(parameters))).hexdigest()


def _head_spec():
    parameters = {
        "hidden.weight": [[-1., 0., 0., 1.], [0., 1., 1., 0.]],
        "hidden.bias": [0., -.5],
        "output.weight": [[2., -1.]],
        "output.bias": [-.75],
    }
    spec = dict(input_blocks=list(_MEAN_BLOCKS), aggregation="pointwise_head",
                selection="diagnostic", purpose="fixed_diagnostic", dtype="float32",
                architecture_version="conv1x1_4_2_relu_1_sigmoid_v1", parameters=parameters,
                parameter_sha256=_head_parameter_sha256(parameters))
    fingerprint = digest(spec)
    return dict(spec, head_spec_sha256=fingerprint,
                variant=f"head_2_5_8_11_{fingerprint[:16]}")


def _diagnostic_head():
    """A trainable score-map head. Only the fixed diagnostic state is used here."""
    import torch

    class PointwiseHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden = torch.nn.Conv2d(4, 2, 1, device="cpu", dtype=torch.float32)
            self.output = torch.nn.Conv2d(2, 1, 1, device="cpu", dtype=torch.float32)

        def logits(self, x):
            return self.output(torch.relu(self.hidden(x)))

        def forward(self, x):
            return torch.sigmoid(self.logits(x))

    # Replace every random initializer without advancing the caller's CPU RNG.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        head = PointwiseHead()
        parameters = _head_spec()["parameters"]
        for name, p in head.named_parameters():
            p.copy_(p.new_tensor(parameters[name]).view_as(p))
    return head.eval()


def _mean_spec():
    return dict(variant="mean_2_5_8_11", input_blocks=list(_MEAN_BLOCKS),
                weights=[0.25] * 4, accumulator_dtype="float64")


def _inference_device(device):
    if device == "cuda":
        return "cuda:0"
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda:(?:0|[1-9][0-9]*)", device):
        raise ValueError("Expected --device cpu or cuda:N (for example cuda:0)")
    return device


def compare_layers(out_path, *, controls_run=None, pair_run=None, pair_id=None,
                   source_root=None, checkpoint_path=None, include_mean=False, layer_weights=None,
                   layer_head=None, all_conditions=False, device="cpu", _shared_rgb=False):
    """Use saved RGB baselines from one completed CPU run. No X1 or TEST."""
    from facade_change.methods.dinov2 import COMPARISON_BLOCKS

    synthetic = controls_run is not None
    device = _inference_device(device)
    if synthetic and device != "cpu":
        raise ValueError("Synthetic controls require CPU. CUDA needs a reviewed local VAL pair.")
    local = (pair_id, source_root, checkpoint_path)
    if (synthetic == (pair_run is not None) or (synthetic and any(local))
            or (not synthetic and not all(local))):
        raise ValueError("Choose controls only or reviewed pair ID with local DINOv2 files")
    root = Path(controls_run if synthetic else pair_run).expanduser().resolve()
    out = Path(out_path).expanduser().resolve()
    if out == root or root in out.parents:
        raise ValueError("Use a new output outside the baseline run")
    config = dict(task="CD-003", mode="synthetic" if synthetic else "local",
                  baseline_run=str(root), pair_id=pair_id, substitute=synthetic, device=device,
                  indices=list(COMPARISON_BLOCKS), parity_atol=1e-6, methods=["dinov2"],
                  conditions=["shift_0", "shift_1", "shadow"] if synthetic else ["original"])
    if layer_head is not None and layer_head != "diagnostic":
        raise ValueError("--layer-head requires diagnostic")
    if include_mean or layer_weights is not None or layer_head is not None:
        config.update(task="CD-004", include_mean=True, mean=_mean_spec())
    if layer_weights is not None:
        try:
            config.update(task="CD-005", weighted=_weighted_spec(layer_weights))
        except LayerWeightError as exc:
            if not all_conditions:
                raise
            # Capture invalid vectors, even non-finite values, in a valid JSON request.
            config.update(weight_error=str(exc), requested_weights=repr(layer_weights))
    if layer_head is not None:
        config.update(task="CD-006", head=_head_spec())
    if all_conditions:
        from .robustness_prepare import CONTROL_SPECS

        config.update(task="CD-008", all_conditions=True, include_mean=include_mean,
                      conditions=[s["id"] for s in CONTROL_SPECS], condition_specs=CONTROL_SPECS)
        if _shared_rgb and not synthetic:
            config["shared_rgb"] = True
    if synthetic:
        config.update(seed=42, fpr_target=.05, substitute_version="rgb_patch_mean_tanh_v1")
    else:
        config.update(source_root=str(Path(source_root).expanduser().resolve()),
                      checkpoint_path=str(Path(checkpoint_path).expanduser().resolve()))
    return _cpu_run(out, config, "real_robustness_layers", _run_layers)


def _layer_baselines(config, fp, cases, rows, hashes, *, points=None):
    """Bind the raw results to exactly the same RGB, geometry and evaluation grid."""
    from .robustness_report import pair_metrics

    root = Path(config["baseline_run"])
    baselines = []
    for meta, inputs in cases:
        inputs["evaluable"] = inputs["support"] & (inputs["labels"] != 255)
        condition = meta["condition"]
        if config.get("all_conditions") and not config["substitute"]:
            if condition != "shift_0":
                continue
            condition = "original"
        for method in ("rgb_diff", "ssim"):
            matches = [r for r in rows if r["pair_id"] == meta["pair_id"]
                       and r["method"] == method and r["split"] == meta["split"]
                       and r["domain"] == meta["domain"] and r["status"] == "completed"
                       and r.get("condition", "original") == condition]
            if len(matches) != 1:
                raise ValueError(f"Missing or ambiguous {method} baseline")
            row = matches[0]
            path = row["artifact_path"]
            fp.add(safe_path(root, path), hashes[path])
            saved = _load_output(root, row, inputs, method)
            if (row["input_sha256"] != payload_sha256(inputs)
                    or any(not np.array_equal(saved[key], inputs[key])
                           for key in ("labels", "small_change", "true_visibility")
                           if key in inputs)):
                raise ValueError("Baseline differs from the selected pair")
            if config.get("all_conditions"):
                row = _condition_baseline(root, row, meta, inputs, saved, hashes, fp, points)
            elif config["substitute"]:
                # CD-001 already supplies the counts. Add AP from the saved raw map only.
                diagnostics, _ = pair_metrics(dict(saved, evaluable=inputs["evaluable"]), None)
                row = dict(row, **{k: v for k, v in diagnostics.items()
                                   if k.startswith("average_precision")})
            baselines.append(row)
    return baselines


def _condition_baseline(root, row, meta, inputs, saved, hashes, fp, points):
    """Bind a saved RGB unit to its clean operating point and exact native grid."""
    from .robustness_report import condition_metrics

    method, pair = row["method"], meta["pair_id"]
    synthetic = meta["domain"] == "synthetic"
    identity = [pair, method, meta["condition"]] if synthetic else ["local", pair, method]
    uid = digest(identity)[:32]
    marker = f"units/{uid}.json"
    marker_hash = fp.add(safe_path(root, marker), hashes[marker])
    unit = read_json(root / marker)
    if (row["unit_id"] != uid or row["artifact_path"] != f"maps/{uid}.npz"
            or row["output_kind"] != "score" or list(saved["support"].shape) != meta["shape_hw"]
            or row["source_artifact_sha256"] != meta["source_artifact_sha256"]
            or any(k not in unit or unit[k] != v for k, v in row.items())
            or unit["method_metadata"]["method"] != method
            or not np.array_equal(saved["method_support"], inputs["support"])):
        raise ValueError(f"Invalid baseline marker or source for {uid}")
    if synthetic:
        point = points[method]
        if (row["variant"] != "frozen" or row["mode"] != "previous"
                or any(row[k] != meta[k] for k in ("cohort", "hypothesis", "group_id"))
                or unit["nuisance_parameters"] != meta["nuisance_parameters"]
                or any(row[k] != point[k] for k in ("threshold", "operator", "threshold_source"))
                or (meta["cohort"] == "calibration" and uid != point["calibration_unit_id"])
                or any(not np.array_equal(saved[k], v) for k, v in inputs.items()
                       if k != "evaluable")):
            raise ValueError(f"Changed control or frozen threshold for {uid}")
    else:
        point = dict(threshold=None)
        if (row["route"] != "local" or row["threshold"] is not None
                or row.get("threshold_reason") != "no_authorised_frozen_threshold"
                or {"fp", "tn", "tp", "fn", "fpr", "operator"}.intersection(row)
                or {"prediction", "native_prediction"}.intersection(saved)
                or any(not np.array_equal(saved[k], inputs[k])
                       for k in ("evaluable", "reference_bits", "source_bits"))):
            raise ValueError("Unexpected local cutoff or changed annotation")
    arrays = dict(inputs, scores=saved["scores"], method_support=saved["method_support"])
    diagnostics, _ = condition_metrics(arrays, point["threshold"])
    if any(row[k] != v for k, v in diagnostics.items() if k in row):
        raise ValueError(f"Changed baseline diagnostics for {uid}")
    return dict(meta, method=method, variant=method, unit_id=uid, run_id=root.name,
                unit_sha256=marker_hash,
                input_sha256=row["input_sha256"], artifact_root=str(root),
                artifact_path=row["artifact_path"], artifact_sha256=row["artifact_sha256"],
                elapsed_seconds=unit["elapsed_seconds"], reused=True, **point, **diagnostics)


def _local_condition_baselines(store, meta, inputs, clean):
    """Only the clean pair has saved local RGB scores. Score each new observation once."""
    from facade_change.methods.registry import make_method
    from .robustness_report import condition_metrics

    for original in clean:
        method = original["method"]
        scorer = make_method(method)
        start = time.perf_counter()
        arrays = dict(inputs, **control_output(scorer, inputs))
        elapsed = time.perf_counter() - start
        diagnostics, _ = condition_metrics(arrays, None)
        uid = digest([meta["pair_id"], method, meta["condition"]])[:32]
        row = dict(meta, method=method, variant=method, unit_id=uid, run_id=store.out.name,
                   input_sha256=payload_sha256(inputs), elapsed_seconds=elapsed, reused=False,
                   clean_unit_id=original["unit_id"], threshold=None, **diagnostics)
        saved = _save_layer_unit(store, dict(row, method_metadata=scorer.metadata), arrays)
        yield dict(row, artifact_path=saved["artifact_path"],
                   artifact_sha256=saved["artifact_sha256"])


def _torch_environment(store):
    """Keep transient process/free-memory snapshots out of the resume identity."""
    import torch

    device = store.record["config"]["device"]
    capability = getattr(getattr(torch.backends, "cpu", None), "get_cpu_capability", None)
    env = dict(torch_version=str(torch.__version__),
               torch_cpu_capability=capability() if capability else None)
    if device != "cpu":
        from facade_change.segmentation.train import gpu_preflight

        if not torch.cuda.is_available() or int(device.split(":")[1]) >= torch.cuda.device_count():
            raise RuntimeError(f"Requested {device} unavailable in {sys.executable}. CPU fallback disabled.")
        report = gpu_preflight(device)
        store.event("gpu_preflight", report=report)
        env["torch_cuda"] = dict(device=device, name=report["name"], runtime=torch.version.cuda,
                                 capability=list(torch.cuda.get_device_capability(device)),
                                 matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                                 cudnn_tf32=torch.backends.cudnn.allow_tf32)
    store.record["environment"].update(env)


def _condition_sources(config, fp, cases):
    """Verify the source once, before loading the backbone or scoring any new RGB."""
    root = Path(config["baseline_run"])
    run = read_json(root / "run.json")
    if config["substitute"]:
        return _control_thresholds(root, run, ["rgb_diff", "ssim"], fp)

    previous = run["config"]
    prepared = Path(previous["prepared"])
    if prepared.is_file():
        prepared = prepared.parent
    request, = _batch_inputs(dict(previous, prepared=str(prepared),
                                  pair_ids=[config["pair_id"]]), fp)
    if request["input_sha256"] != read_json(root / "summary.json")["input_sha256"]:
        raise ValueError("Wrong original local RGB/support hash")
    for meta, _ in cases:
        meta.update({k: request[k] for k in ("view_id", "reference_image_id", "source_image_id",
                                             "reference_year", "source_year", "crop_xywh",
                                             "source_sha256")})
    return {}


def _save_layer_unit(store, record, arrays):
    """Pin the bytes and the result returned by RunStore before another case runs."""
    from .robustness_prepare import array_sha256

    if store.record["config"].get("shared_rgb"):
        # The clean score-pair owns the reference. Each new RGB-DIFF unit
        # stores the perturbed source once for all nine variants.
        arrays = arrays.copy()
        del arrays["reference"]
        if record["method"] != "rgb_diff":
            del arrays["source"]
    saved = store.save_unit(record, arrays)
    if store.record["config"].get("all_conditions"):
        uid = record["unit_id"]
        marker = store.out / "units" / f"{uid}.json"
        payload = marker.read_bytes()
        unit = json.loads(payload)
        if (digest(unit) != digest(saved) or unit["unit_id"] != uid
                or unit["artifact_path"] != f"maps/{uid}.npz" or uid in store.condition_units):
            raise ValueError(f"Invalid committed unit: {marker}")
        path = store.out / unit["artifact_path"]
        with np.load(path, allow_pickle=False) as archive:
            if array_sha256(archive["scores"]) != record["scores_sha256"]:
                raise ValueError(f"Wrong committed scores_sha256: {path}")
        # Retain only row data, independent of subsequent changes to scorer metadata.
        del unit["method_metadata"], unit["source_event_id"]
        unit["unit_sha256"] = hashlib.sha256(payload).hexdigest()
        store.condition_units[uid] = unit
        store.condition_hashes[f"units/{uid}.json"] = unit["unit_sha256"]
        store.condition_hashes[unit["artifact_path"]] = unit["artifact_sha256"]
    return saved


def _condition_files(store):
    """Only files accepted at save time may be joined or published in the index."""
    expected = store.condition_hashes
    task = "CD-011" if store.record["kind"] == _COMPRESSION_KIND else "CD-008"
    present = {str(p.relative_to(store.out)) for folder in ("units", "maps")
               for p in (store.out / folder).rglob("*") if p.is_file()}
    changed = present.symmetric_difference(k for k in expected if k.startswith(("units/", "maps/")))
    if changed:
        raise ValueError(f"Missing or unexpected {task} artifact: "
                         f"{sorted(changed)[0]}")
    for name, checksum in expected.items():
        if sha256(safe_path(store.out, name)) != checksum:
            raise ValueError(f"Changed committed {task} artifact: {name}")
    return expected.copy()


def _check_condition_rows(store, summary):
    """Bind the joined table and frozen choices to the accepted unit snapshots."""
    pending = store.condition_units.copy()
    points = {r["variant"]: r for r in summary["calibration"]}
    for row in summary["calibration"] + summary["per_pair"]:
        uid = row["unit_id"]
        point = points.get(row["variant"])
        calibration = row["cohort"] == "calibration"
        if store.record["config"]["substitute"]:
            if (not point or point["source_unit_ids"] != [point["unit_id"]]
                    or row["threshold"] != point["choices"][0]["threshold"]):
                raise ValueError(f"Frozen threshold mismatch for {uid}")
            if not calibration and (row["operator"] != ">"
                                    or row["calibration_unit_id"] != point["unit_id"]
                                    or row["calibration_run_id"] != point["run_id"]):
                raise ValueError(f"Wrong calibration source for {uid}")
        elif row["threshold"] is not None:
            raise ValueError(f"Unexpected local threshold for {uid}")
        if row.get("reused") or (calibration and row["method"] in ("rgb_diff", "ssim")):
            continue  # Verified source artifacts remain in the input contract.
        if row["status"] == "unavailable" and "artifact_path" not in row:
            continue
        unit = pending.pop(uid, None)
        if unit is None or row["score_path"] != str(store.out / unit["artifact_path"]):
            raise ValueError(f"Joined row disagrees with committed unit {uid}")
        fields = (("pair_id", "split", "cohort", "hypothesis", "condition", "variant",
                   "method", "run_id", "threshold", "artifact_sha256") if calibration else unit)
        for field in fields:
            if field not in row or row[field] != unit[field]:
                raise ValueError(f"Joined {field} disagrees with committed unit {uid}")
    if pending:
        raise ValueError(f"Missing joined unit {next(iter(pending))}")


def _join_conditions(store, summary, frozen):
    """Link the two owners' artifacts without copying or recharging the controls."""
    from .robustness_report import condition_comparisons

    config = store.record["config"]
    _condition_files(store)
    variants = _batch_names(config)
    baseline = Path(config["baseline_run"])
    reused = {r["unit_id"]: r for r in summary["baselines"] if r["reused"]}
    summary["calibration"] = []
    calibration_costs = []
    for name, point in frozen.items():
        root = baseline if name in ("rgb_diff", "ssim") else store.out
        uid, = point["source_unit_ids"]
        unit = reused[uid] if root == baseline else store.condition_units[uid]
        if root == store.out:
            calibration_costs.append(unit)
        summary["calibration"].append(dict(point, variant=name, unit_id=uid, run_id=root.name,
                                           pair_id=unit["pair_id"], split=unit["split"],
                                           condition=unit["condition"], cohort=unit["cohort"],
                                           hypothesis=unit["hypothesis"],
                                           threshold=unit["threshold"],
                                           score_path=str(root / unit["artifact_path"]),
                                           artifact_sha256=unit["artifact_sha256"]))
    if config["substitute"] and list(frozen) != variants:
        raise ValueError("Expected one frozen VAL H0 operating point per variant")
    baselines = [r for r in summary["baselines"] if r["cohort"] != "calibration"]
    rows = baselines + summary["per_pair"]
    sources = {}
    for row in baselines:
        sources.setdefault((row["pair_id"], row["condition"]), []).append(row["unit_id"])
    expected = len(config["conditions"]) * (2 if config["substitute"] else 1)
    if len(sources) != expected or len(summary["extractions"]) != expected + bool(frozen):
        raise ValueError("Missing or duplicate condition case or extraction")
    order = {key: i for i, key in enumerate(sources)}
    rows.sort(key=lambda r: (order[r["pair_id"], r["condition"]], variants.index(r["variant"])))
    for row in rows:
        row.update(baseline_unit_ids=sources[row["pair_id"], row["condition"]],
                   source_run_id=baseline.name, output_kind="score")
        root = Path(row.setdefault("artifact_root", str(store.out)))
        row["torch_cpu_capability"] = store.record["environment"]["torch_cpu_capability"]
        if "artifact_path" in row:
            row["score_path"] = str(root / row["artifact_path"])
            marker = root / "units" / (row["unit_id"] + ".json")
            row["unit_path"] = str(marker)
            if root == store.out:
                row["unit_sha256"] = store.condition_units[row["unit_id"]]["unit_sha256"]
        if row["threshold"] is not None:
            row.setdefault("calibration_run_id", store.out.name)
        if row["status"] != "completed":
            summary["reason"] = row["reason"]
    extractions = summary["extractions"]
    costs = rows + calibration_costs
    work = dict(extractions=len(extractions),
                backbone_passes=sum(x["backbone_passes"] for x in extractions),
                extraction_seconds=sum(x["elapsed_seconds"] for x in extractions),
                baseline_seconds=sum(r["elapsed_seconds"] for r in baselines if not r["reused"]),
                aggregation_seconds=sum(r.get("aggregation_seconds", 0.) for r in costs),
                head_seconds=sum(r.get("head_seconds", 0.) for r in costs),
                reused_baselines=sum(row["reused"] for row in baselines))
    summary.update(per_pair=rows, baselines=baselines, variants=variants, work=work,
                   condition_specs=config["condition_specs"], scope="all_conditions")
    _check_condition_rows(store, summary)
    summary["matched"] = condition_comparisons(rows, variants)


def _run_layers(store, fp, contract, _x1):
    from facade_change.methods.dinov2 import _source_provenance
    from facade_change.methods.registry import make_method
    from .robustness_prepare import layer_cases
    from .robustness_report import write_csv

    config = store.record["config"]
    full = config.get("all_conditions")
    if "weight_error" in config:
        raise LayerWeightError(config["weight_error"])
    if full and (not config["include_mean"] or config.get("head") != _head_spec()
                 or config.get("weighted") != _weighted_spec(_BATCH_WEIGHTS)
                 or config["indices"] != list(_MEAN_BLOCKS)):
        raise ValueError("CD-008 requires --include-mean, --layer-weights 0.125 0.125 0.25 0.5 "
                         "and --layer-head diagnostic")
    try:
        cases, rows, hashes = layer_cases(config, fp, current_run=store.record)
        points = _condition_sources(config, fp, cases) if full else None
        baselines = _layer_baselines(config, fp, cases, rows, hashes, points=points)
    except KeyError as exc:
        if not full:
            raise
        raise ValueError(f"Missing baseline field or recorded hash for {exc}") from exc
    if not config["substitute"] and not Path(config["checkpoint_path"]).is_file():
        raise FileNotFoundError(f"Missing local DINOv2 checkpoint: {config['checkpoint_path']}")
    _torch_environment(store)
    if config["substitute"]:
        scorer = make_method("dinov2", _fixture_backbone=_layer_fixture_backbone())
    else:
        scorer = make_method("dinov2", source_root=config["source_root"], device=config["device"],
                             checkpoint_path=config["checkpoint_path"])
    try:
        if not config["substitute"]:
            if full:
                from facade_change.methods.base import file_provenance

                model = scorer.metadata
                if (model.get("substitute") or model.get("checkpoint_loading") != "weights_only"
                        or model.get("backbone") != "dinov2_vits14" or model["device"] != config["device"]
                        or model.get("downloads") is not False or model["checkpoint_keys"] < 1
                        or model["sources"] != _source_provenance(config["source_root"])
                        or model["checkpoint"] != file_provenance(config["checkpoint_path"])):
                    raise ValueError("Unverified local DINOv2 loader, source or checkpoint")
            fp.add(config["checkpoint_path"], scorer.metadata["checkpoint"]["sha256"])
        specs = scorer.layer_specs(config["indices"])
        preflight = dict(contract, layers=specs, model=scorer.metadata,
                         cases=[meta for meta, _ in cases])
        store.contract(preflight)
        if full:
            _bind_condition_json(store, "experiment_contract.json", preflight)
        visibility = "known_unoccluded_fixture" if config["substitute"] else "unknown"
        if full:
            visibility = ("known_per_condition" if config["substitute"] else
                          "unknown_natural_exclude_synthetic_occlusion")
        summary = dict(mode=config["mode"], substitute=config["substitute"],
                       scope="project_pair_diagnostics", official_score=None,
                       visibility=visibility,
                       baseline_run=config["baseline_run"], baselines=baselines,
                       layers=specs, per_pair=[], extractions=[], parity=[])
        head = _diagnostic_head().to(config["device"]) if "head" in config else None
        frozen = {}
        if full and config["substitute"]:
            for point in read_json(Path(config["baseline_run"]) / "thresholds.json"):
                frozen[point["method"]] = dict(point, variant=point["method"])
        for meta, inputs in cases:
            if full and not config["substitute"] and meta["condition"] != "shift_0":
                baselines.extend(_local_condition_baselines(store, meta, inputs, baselines[:2]))
            # A fatal error only affects aggregates without a recorded outcome for this case.
            pending = [name for name in ("mean", "weighted", "head") if name in config]
            try:
                _score_layers(store, scorer, meta, inputs, frozen, summary,
                              pending=pending, head=head)
            except (ValueError, RuntimeError) as exc:
                for name in pending:
                    store.event(f"{name}_unavailable", pair_id=meta["pair_id"],
                                condition=meta["condition"], reason=str(exc))
                raise
        if not config["substitute"]:
            if _source_provenance(config["source_root"]) != scorer.metadata["sources"]:
                raise ValueError("DINOv2 source changed during inference")
        if full:
            _join_conditions(store, summary, frozen)
        if config["substitute"]:
            atomic_json(store.out / "thresholds.json", list(frozen.values()))
            if full:
                store.condition_hashes["thresholds.json"] = sha256(store.out / "thresholds.json")
        table = summary["per_pair"]
        if full:
            table = [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                      for k, v in row.items()} for row in table]
        write_csv(store.out / "per_pair.csv", table)
        if full:
            store.condition_hashes["per_pair.csv"] = sha256(store.out / "per_pair.csv")
        return summary
    finally:
        scorer.close()


def _score_layers(store, scorer, meta, inputs, frozen, summary, *, pending, head=None):
    from .robustness_prepare import array_sha256
    from .robustness_report import final_layer_parity

    config = store.record["config"]
    identity = [meta["pair_id"], meta["condition"]]
    extraction = digest(identity)[:32]
    support = inputs["support"]
    started = time.perf_counter()
    maps, reference = scorer.compare_layers(inputs["reference"].copy(), inputs["source"].copy(),
                                            support.copy(), indices=config["indices"])
    elapsed = time.perf_counter() - started
    if list(maps) != config["indices"]:
        raise ValueError("DINOv2 layer identities or output order differ")
    parity = final_layer_parity(maps[config["indices"][-1]], reference, support,
                                config["parity_atol"])
    parity.update(pair_id=meta["pair_id"], condition=meta["condition"])
    cost = dict(extraction_id=extraction, pair_id=meta["pair_id"], condition=meta["condition"],
                backbone_passes=2, elapsed_seconds=elapsed,
                process_peak_rss_bytes=_peak_rss_bytes())
    if config["device"] != "cpu":
        import torch

        if scorer.last_forward_device != config["device"]:
            raise RuntimeError("DINOv2 forward device mismatch")
        cost.update(forward_device=scorer.last_forward_device,
                    cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(config["device"]))
    store.event("final_layer_parity", **parity, extraction=cost)
    if not parity["passed"]:
        raise ValueError(f"DINOv2 final layer parity failed: {parity}")
    summary["parity"].append(parity)
    summary["extractions"].append(cost)
    padding = scorer.metadata["last_padding"]
    grid = [n // 14 for n in padding["padded_shape"]]
    payload = payload_sha256(inputs)

    def unit_row(key, spec):
        row = dict(meta, **spec)
        row.update(method="dinov2", variant=spec.get("variant", f"block_{key}"),
                   mode="previous", target="step_event", output_kind="score",
                   unit_id=digest([*identity, key])[:32], run_id=store.record["run_id"],
                   input_sha256=payload, extraction_id=extraction, substitute=config["substitute"],
                   padding=padding, patch_grid_hw=grid, threshold=None)
        return row

    sources = []
    for spec in summary["layers"]:
        index = spec["block_index"]
        row = unit_row(index, spec)
        output = _validated_output(dict(scores=maps[index]), support, "dinov2")
        saved = _save_layer(store, scorer, row, spec, dict(inputs, **output), frozen, summary)
        sources.append((saved, maps[index]))

    for name in pending.copy():
        spec = config[name]
        key = spec.get("head_spec_sha256") or spec.get("weight_spec_sha256", spec["variant"])
        row = unit_row(key, spec)
        row["input_unit_ids"] = [unit["unit_id"] for unit, _ in sources]
        if name in ("weighted", "head"):
            row["input_artifact_sha256"] = [unit["artifact_sha256"] for unit, _ in sources]
            row["input_scores_sha256"] = [array_sha256(a) for _, a in sources]
            row["torch_cpu_capability"] = store.record["environment"]["torch_cpu_capability"]
        started = time.perf_counter()
        try:
            if name == "head":
                scores = _head_scores(sources, row, support, head)
                if config["device"] != "cpu":
                    row["head_device"] = str(next(head.parameters()).device)
                    if row["head_device"] != config["device"]:
                        raise RuntimeError("Diagnostic head device mismatch")
            else:
                scores = _mean_scores(sources, row, support)
        except ValueError as exc:
            if meta["cohort"] == "calibration":
                # As for each block, evaluation cannot proceed without its frozen VAL point.
                raise
            row.update(status="unavailable", reason=str(exc), average_precision=None)
            if config.get("all_conditions"):
                from .robustness_report import condition_metrics

                if config["substitute"]:
                    _layer_operating_point(row, frozen[row["variant"]])
                diagnostics, _ = condition_metrics(inputs, row["threshold"], unavailable=str(exc))
                row.update(diagnostics)
            elif config["substitute"]:
                row.update(fp=None, fpr=None, recall_small=None)
            summary["reason"] = row["reason"]
            store.event(f"{name}_unavailable", pair_id=row["pair_id"],
                        condition=row["condition"], reason=row["reason"])
            summary["per_pair"].append(row)
        else:
            cost_field = "head_seconds" if name == "head" else "aggregation_seconds"
            row[cost_field] = time.perf_counter() - started
            row.update(scores_sha256=array_sha256(scores), support_sha256=array_sha256(support))
            output = _validated_output(dict(scores=scores), support, "dinov2")
            _save_layer(store, scorer, row, spec, dict(inputs, **output), frozen, summary)
        pending.remove(name)


def _check_layer_inputs(sources, row, support):
    """Require the same four native maps on all of G, independently of labels."""
    if tuple(unit.get("block_index") for unit, _ in sources) != _MEAN_BLOCKS:
        raise ValueError("Missing or out-of-order layer inputs")
    if not support.any():
        raise ValueError("Empty geometric support for layer aggregation")
    identity = ("run_id", "pair_id", "condition", "extraction_id", "input_sha256",
                "padding", "patch_grid_hw")
    for i, (unit, scores) in enumerate(sources):
        if (unit.get("variant") != f"block_{_MEAN_BLOCKS[i]}"
                or any(unit.get(key) != row[key] for key in identity)):
            raise ValueError(f"block_{_MEAN_BLOCKS[i]}: mismatched input identity or geometry")
        if not np.array_equal(np.isfinite(scores), support):
            raise ValueError(f"{unit['variant']}: incomplete or mismatched geometric support")
        validate_output(dict(scores=scores), support, "dinov2")


def _head_scores(sources, row, support, head):
    _check_layer_inputs(sources, row, support)
    if any(row.get(k) != v for k, v in _head_spec().items()):
        raise ValueError("Diagnostic head specification changed")
    return _apply_head([scores for _, scores in sources], support, head, row["parameter_sha256"])


def _apply_head(maps, support, head, expected_sha):
    import torch

    state = {k: v.cpu() for k, v in head.state_dict().items()}
    if _head_parameter_sha256(state) != expected_sha:
        raise RuntimeError("Diagnostic head parameters changed")
    # Zero the border only in the copy, preserving the source maps and their hashes.
    stack = np.stack(maps)
    stack[:, ~support] = 0
    with torch.inference_mode():
        device = next(head.parameters()).device
        prediction = head(torch.from_numpy(stack).unsqueeze(0).to(device))
        if prediction.device != device:
            raise RuntimeError("Diagnostic head output device mismatch")
    if prediction.shape != (1, 1, *support.shape):
        raise ValueError("Invalid diagnostic head output grid")
    scores = prediction[0, 0].cpu().numpy()
    scores[~support] = np.nan
    validate_output(dict(scores=scores), support, "diagnostic head")
    return scores


def _mean_scores(sources, row, support):
    """Combine four native maps on G, checking coverage even for zero weights."""
    _check_layer_inputs(sources, row, support)
    weights = None
    if "weight_spec_sha256" in row or row.get("aggregation") == "weighted_sum":
        weights = row["weights"]
        if any(row.get(k) != v for k, v in _weighted_spec(weights).items()):
            raise ValueError("Weighted input specification changed")
    return _combine_layers([scores for _, scores in sources], weights)


def _combine_layers(maps, weights=None):
    total = np.zeros(maps[0].shape, dtype=np.float64)
    for i, scores in enumerate(maps):
        if weights is None:
            total += scores
        else:
            # Force a binary64 product even when NumPy treats the scalar as float32.
            total += np.multiply(scores, weights[i], dtype=np.float64)
    if weights is None:
        total /= 4
    return total.astype(np.float32)


def crop_layer_scores(scorer, head, reference, source, support):
    """Same seven outputs as the robustness diagnostic, on the crop's native grid."""
    from .robustness_report import final_layer_parity

    layers, final = scorer.compare_layers(reference, source, support)
    if tuple(layers) != _MEAN_BLOCKS or not final_layer_parity(layers[11], final, support, 1e-6)["passed"]:
        raise ValueError("DINOv2 layer order or final-layer parity failed")
    maps = list(layers.values())
    extras = {f"dinov2_block_{i}": layers[i] for i in _MEAN_BLOCKS[:-1]}
    extras.update(dinov2_mean=_combine_layers(maps),
                  dinov2_weighted=_combine_layers(maps, _BATCH_WEIGHTS),
                  dinov2_head=_apply_head(maps, support, head, _head_spec()["parameter_sha256"]))
    return final, extras


def _layer_operating_point(row, point):
    row.update(point["choices"][0], operator=">", threshold_source="clean_synthetic_VAL_H0",
               calibration_unit_id=point["source_unit_ids"][0])


def _save_layer(store, scorer, row, spec, arrays, frozen, summary):
    """Calibrate once per variant, then use the existing pair diagnostics and RunStore."""
    from .robustness_report import condition_metrics, layer_metrics

    config = store.record["config"]
    variant = row["variant"]
    if config["substitute"]:
        if row["cohort"] == "calibration":
            if variant in frozen:
                raise ValueError("Duplicate layer calibration")
            result = _clean_calibration(row, arrays, config["fpr_target"])
            threshold = result.copy()
            for key, value in dict(spec, substitute=True).items():
                # The calibrator's aggregation describes FPR across facades.
                field = "map_aggregation" if key == "aggregation" else key
                threshold.setdefault(field, value)
            frozen[variant] = threshold
            label = (dict(block_index=spec["block_index"]) if "block_index" in spec
                     else dict(variant=variant))
            store.event("threshold_frozen", source_unit_id=row["unit_id"],
                        **label, **result["choices"][0])
        _layer_operating_point(row, frozen[variant])
    evaluate = condition_metrics if config.get("all_conditions") else layer_metrics
    diagnostics, prediction = evaluate(arrays, row["threshold"])
    if prediction is not None:
        arrays["prediction"] = prediction
    row.update(diagnostics)
    if row["status"] != "completed":
        summary["reason"] = row["reason"]
    saved = _save_layer_unit(store, dict(row, method_metadata=scorer.metadata), arrays)
    if row["cohort"] != "calibration":
        summary["per_pair"].append(dict(row, artifact_path=saved["artifact_path"],
                                        artifact_sha256=saved["artifact_sha256"]))
    return saved


_BATCH_WEIGHTS = (.125, .125, .25, .5)
_BATCH_KIND = "real_robustness_pairs"
_COMPRESSION_KIND = "real_robustness_compression"


def _separate_batch_output(out, path):
    if path == out or path in out.parents or out in path.parents:
        raise ValueError("Keep batch outputs separate from inputs and previous runs")


def _batch_history(out, previous, config):
    """Check the whole chain before RunStore can create a directory or lock."""
    from facade_change.history_features import Fingerprints

    fp = Fingerprints()
    visited = set()
    inherited = {}
    owners = {}
    current, expected = previous, None
    while True:
        _separate_batch_output(out, current)
        if current in visited:
            raise ValueError("Cyclic batch history")
        visited.add(current)
        fp.add(safe_path(current, "run.json"), expected)
        run = read_json(current / "run.json")
        if (run["kind"] != _BATCH_KIND or run["run_id"] != current.name
                or run["status"] not in ("completed", "completed_with_failures", "interrupted")
                or run["config"] != config):
            raise ValueError("Incompatible batch history")
        files = ["request.json", "summary.json", "experiment_contract.json"]
        if config.get("all_conditions"):
            if not isinstance(run.get("artifact_sha256"), dict):
                raise ValueError(f"Invalid index: {current / 'run.json'}")
            files.append("per_pair.csv")
            owners[current] = run["status"], run["artifact_sha256"]
        for name in files:
            digest = run["artifact_sha256"].get(name)
            if not isinstance(digest, str):
                raise ValueError(f"Missing batch history hash for {name}")
            fp.add(safe_path(current, name), digest)
        saved = read_json(current / "summary.json")
        if (saved["run_id"] != current.name or saved["status"] != run["status"]
                or [row["pair_id"] for row in saved["pairs"]] != config["pair_ids"]):
            raise ValueError("Changed batch history index")

        # Each borrowed pair must come from the same origin in its immediate
        # predecessor, eventually reaching the run that produced it.
        borrowed = {}
        for row in saved["pairs"]:
            pair_id = row["pair_id"]
            if not isinstance(row.get("origin"), str) or not Path(row["origin"]).is_absolute():
                raise ValueError("Invalid child origin")
            origin = Path(row["origin"]).resolve()
            _separate_batch_output(out, origin)
            if (pair_id in inherited
                    and (origin != inherited[pair_id] or row["status"] != "completed")):
                raise ValueError("Mismatched child origin")
            if row["reused"] is True and origin not in visited:
                borrowed[pair_id] = origin
            elif row["reused"] is not False or origin != current:
                raise ValueError("Mismatched child origin")
        if "resume_from" not in saved:
            if borrowed:
                raise ValueError("Missing batch history for reused pairs")
            return previous, fp.files, owners
        link = saved["resume_from"]
        if (not isinstance(link, dict) or not isinstance(link.get("path"), str)
                or not Path(link["path"]).is_absolute()
                or not isinstance(link.get("run_sha256"), str)):
            raise ValueError("Invalid batch history link")
        current, expected = Path(link["path"]).resolve(), link["run_sha256"]
        inherited = borrowed


def score_pairs(out_path, *, prepared, selection, pair_ids, source_root, checkpoint_path,
                layer_weights, layer_head, resume_from=None, all_conditions=False, device="cpu"):
    """Run the two reviewed local owners with one fixed nine-map specification."""
    from facade_change.methods.dinov2 import COMPARISON_BLOCKS

    if (not isinstance(pair_ids, (list, tuple)) or not pair_ids
            or any(not isinstance(p, str) or not p.strip() for p in pair_ids)
            or len(set(pair_ids)) != len(pair_ids)):
        raise ValueError("Expected distinct nonempty pair IDs")
    weighted = _weighted_spec(layer_weights)
    if (weighted["weights"] != list(_BATCH_WEIGHTS) or layer_head != "diagnostic"
            or tuple(COMPARISON_BLOCKS) != _MEAN_BLOCKS):
        raise ValueError("CD-007 requires weights 0.125 0.125 0.25 0.5 and the diagnostic head")
    paths = [Path(p).expanduser().resolve()
             for p in (out_path, prepared, selection, source_root, checkpoint_path)]
    out, root, selection, source, checkpoint = paths
    previous = Path(resume_from).expanduser().resolve() if resume_from is not None else None
    if root.is_file():
        if root.name != "manifest.json":
            raise ValueError("Expected prepared directory or manifest.json")
        root = root.parent
    manifest = read_json(root / "manifest.json")
    for path in (root, source, Path(manifest["source_run"]).resolve(),
                 Path(manifest["snapshot"]).resolve()):
        _separate_batch_output(out, path)
    config = _batch_config(root, selection, pair_ids, source, checkpoint,
                           weighted, all_conditions, device)
    history = (_batch_history(out, previous, config)
               if previous is not None else None)
    return _cpu_run(out, config, _BATCH_KIND,
                    partial(_run_pairs, history=history))


def _batch_config(root, selection, pair_ids, source, checkpoint, weighted,
                  all_conditions, device="cpu"):
    config = dict(task="CD-007", mode="local", device=_inference_device(device), prepared=str(root),
                  selection=str(selection), pair_ids=list(pair_ids), source_root=str(source),
                  checkpoint_path=str(checkpoint), indices=list(_MEAN_BLOCKS), parity_atol=1e-6,
                  mean=_mean_spec(), weighted=weighted, head=_head_spec(), include_mean=True)
    if all_conditions:
        from .robustness_prepare import CONTROL_SPECS

        config.update(task="CD-010", all_conditions=True, seed=42,
                      conditions=[s["id"] for s in CONTROL_SPECS], condition_specs=CONTROL_SPECS,
                      window_grid=dict(size=32, stride=16, padding="bottom_right_zero",
                                       valid="geometric support minus introduced occlusion"))
    return config


def _check_batch_sequences(requests):
    """Bind both ends of each selected PREVIOUS transition to its native positions."""
    geometry, positions, observations = {}, {}, {}
    for pair in requests:
        seq, frame = pair["sequence_id"], pair["frame"]
        building, view = pair["building_id"], pair["view_id"]
        native = (building, view, pair["crop_xywh"])
        if geometry.setdefault(seq, native) != native:
            raise ValueError(f"Inconsistent building, view or crop in sequence {seq}")
        frames = positions.setdefault(seq, {})
        for role, position in (("reference", frame - 1), ("source", frame)):
            image, year = pair[role + "_image_id"], pair[role + "_year"]
            if frames.setdefault(position, (image, year)) != (image, year):
                raise ValueError(f"Conflicting image ID or year in {seq} at frame {position}")
            observation = (building, view, year)
            if observations.setdefault(str(image), observation) != observation:
                raise ValueError("One image belongs to conflicting buildings, views or years")
    for seq, frames in positions.items():
        years = [frames[i][1] for i in sorted(frames)]
        if any(a >= b for a, b in zip(years, years[1:])):
            raise ValueError(f"Non-increasing years in sequence {seq}")


def _check_matrix_crop(pair, shape):
    """Bind a native C2.5 crop to its grid and, for real tiles, its origin."""
    seq, crop = pair["sequence_id"], pair["crop_xywh"]
    tile = re.fullmatch(r"real-[a-f0-9]+-x(\d+)-y(\d+)", seq)
    if crop is None and not tile:
        return  # An uncropped source has no tile origin.
    h, w = shape
    if (not isinstance(crop, list) or len(crop) != 4
            or any(type(v) is not int or v < 0 for v in crop)
            or crop[2:] != [w, h]
            or (tile and crop[:2] != [int(tile[1]), int(tile[2])])):
        raise ValueError(f"Invalid crop_xywh for {pair['pair_id']} "
                         f"({seq}, grid {w}x{h}): {crop}")


def _matrix_archive(root, name, pair_id, archives):
    """Track selected paths and hard links only for this preflight."""
    path = safe_path(root, name)
    declared = root / name
    info = path.stat()
    for key in (path, (info.st_dev, info.st_ino)):
        owner, other = archives.setdefault(key, (pair_id, declared))
        if owner != pair_id:
            raise ValueError(
                f"Pairs {owner} and {pair_id} share the same archive: "
                f"{other} and {declared}")
    return path


def _batch_inputs(config, fp):
    """Authenticate the whole request before starting even the first baseline."""
    from .robustness_common import load_prepared, load_selection
    from .robustness_prepare import _saved_rgb, reviewed_pair

    root = Path(config["prepared"])
    manifest_sha = fp.add(root / "manifest.json")
    fp.add(config["selection"])
    _, manifest = load_prepared(root)
    _, selected = load_selection(config["selection"], root, manifest)
    allowed = {p["pair_id"]: p for p in selected}
    if not set(config["pair_ids"]) <= allowed.keys():
        raise ValueError("Every requested pair must belong to the same reviewed selection")
    if config.get("all_conditions"):
        ids = set(config["pair_ids"])
        if [p for p in allowed if p in ids] != config["pair_ids"]:
            raise ValueError("Expected pair IDs in reviewed selection order")
    source, snapshot = Path(manifest["source_run"]), Path(manifest["snapshot"])
    for path, field in ((snapshot / "2026-10-17_source_units.json", "source_records"),
                        (snapshot / "2026-10-17_quick_summary.json", "source_summary"),
                        (source / "resolved_config.json", "source_config"),
                        (source / "experiment_contract.json", "source_contract")):
        fp.add(path, manifest["metadata_sha256"][str(path)])
        if read_json(path) != manifest[field]:
            raise ValueError(f"Prepared {field} differs from its source")
    source_contract = str(source / "experiment_contract.json")
    if (Path(manifest["source_summary"]["source_run"]).expanduser().resolve() != source
            or manifest["source_contract_sha256"] != fp.files[source_contract]
            or manifest["source_contract"]["config"] != manifest["source_config"]):
        raise ValueError("Inconsistent prepared source")
    if (root / "run.json").exists():
        fp.add(root / "run.json")
        state = read_json(root / "run.json")
        if (state["manifest_sha256"] != manifest_sha or state["source_run"] != str(source)
                or state["snapshot"] != str(snapshot)
                or state["status"] != "prepared_awaiting_review"):
            raise ValueError("Preparation and manifest hashes disagree")
    requests = []
    archives = {}
    for pair_id in config["pair_ids"]:
        pair = allowed[pair_id]
        meta, arrays = reviewed_pair(root, config["selection"], pair_id, fp)
        seq, frame = meta["sequence_id"], meta["frame"]
        records = [r for r in manifest["source_records"]
                   if r.get("sequence_id") == seq and r.get("frame") == frame
                   and r.get("method") == "rgb_diff" and r.get("mode") == "previous"
                   and r.get("domain") == "real" and r.get("split") == "val"]
        if (pair_id != "pair-" + digest([seq, frame])[:24] or len(records) != 1
                or records[0]["unit_id"] != meta["source_unit_id"]
                or seq not in manifest["source_contract"]["sequence_ids"]):
            raise ValueError("Ambiguous source transition or invalid pair ID")
        unit = records[0]
        marker = f"units/{unit['unit_id']}.json"
        hashes = manifest["source_summary"].get("source_json_sha256", {})
        if marker in hashes:
            fp.add(safe_path(source, marker), hashes[marker])
            _source_rows(dict(manifest, source_records=[unit]))
        identity = {k: pair[k] for k in ("view_id", "reference_image_id", "source_image_id",
                                          "reference_year", "source_year", "crop_xywh")}
        early, late = pair["reference_year"], pair["source_year"]
        images = (pair["reference_image_id"], pair["source_image_id"])
        if (not isinstance(pair["view_id"], str) or not pair["view_id"].strip()
                or type(early) is not int or type(late) is not int or early >= late
                or pair["years"] != [early, late] or str(images[0]) == str(images[1])
                or any(type(i) not in (int, str) or not str(i).strip() for i in images)
                or any(unit.get(k, v) != v for k, v in identity.items())):
            raise ValueError("Invalid view or chronology on reviewed pair")
        if config.get("all_conditions"):
            source_path = _matrix_archive(source, unit["artifact_path"],
                                          pair_id, archives)
            _matrix_archive(root, pair["artifact_path"], pair_id, archives)
            _check_matrix_crop(pair, arrays["support"].shape)
        else:
            source_path = safe_path(source, unit["artifact_path"])
        fp.add(source_path, unit["artifact_sha256"])
        payload = payload_sha256(arrays)
        if (payload != payload_sha256(_saved_rgb(source, unit))
                or pair.get("input_sha256", payload) != payload
                or unit.get("input_sha256", payload) != payload):
            raise ValueError("Prepared RGB/support differs from its source")
        requests.append(dict(**meta, **identity, input_sha256=payload,
                             source_sha256=unit["artifact_sha256"],
                             prepared_artifact=pair["artifact_path"]))
    _check_batch_sequences(requests)
    if config.get("all_conditions"):
        transitions = {(str(r["reference_image_id"]), str(r["source_image_id"]),
                        tuple(r["crop_xywh"] or ())) for r in requests}
        units = {r["source_unit_id"] for r in requests}
        if len(transitions) != len(requests) or len(units) != len(requests):
            raise ValueError("Duplicate source transition or unit")
    return requests


def _child_snapshot(root, owner, expected, producer, inputs, returned):
    """Verify the child on disk before accepting its maps or starting the next owner."""
    run = read_json(root / "run.json")
    contract = read_json(root / "experiment_contract.json")
    summary = read_json(root / "summary.json")
    config = run["config"]
    env = producer["environment"].copy()
    if owner == "pair":
        env.pop("torch_version")
        env.pop("torch_cpu_capability")
        env.pop("torch_cuda", None)
    if (run["kind"] != "real_robustness_" + owner or run["run_id"] != root.name
            or summary["run_id"] != root.name or summary["status"] != run["status"]
            or run["status"] not in ("completed", "completed_with_failures")
            or summary["mode"] != "local" or config["mode"] != "local"
            or run["environment"] != env or contract["inputs"] != inputs
            or run["code_sha256"] != producer["code_sha256"]
            or contract["code_sha256"] != run["code_sha256"]
            or contract["config"] != config or read_json(root / "request.json") != config
            or any(config.get(k) != v for k, v in expected.items())
            or (returned is not None and returned != summary)):
        raise ValueError(f"Wrong {owner} child identity, status or provenance")
    if (owner == "layers" and (summary.get("substitute") is not False
                              or config.get("substitute") is not False)):
        raise ValueError("Local layers must explicitly exclude a substitute")
    hashes = run["artifact_sha256"]
    for name in ("summary.json", "experiment_contract.json", "request.json"):
        if sha256(root / name) != hashes[name]:
            raise ValueError(f"Stale {owner} {name}")
    return run, contract, summary


def _batch_map(root, row, run, inputs, name, uid, pair, *, matrix=False):
    """Link the immutable unit and map. Re-evaluate only continuous diagnostics."""
    from .robustness_prepare import array_sha256
    from .robustness_report import batch_map_metrics, condition_metrics

    if (row["unit_id"] != uid or row["pair_id"] != pair["pair_id"]
            or row["input_sha256"] != pair["input_sha256"]
            or row["source_artifact_sha256"] != pair["artifact_sha256"]
            or row["split"] != "val" or row["domain"] != "real"
            or row["output_kind"] != "score" or row["threshold"] is not None
            or {"tp", "fp", "tn", "fn", "fpr", "operator", "threshold_source"}.intersection(row)):
        raise ValueError(f"Invalid local unit or cutoff for {name}")
    if row["status"] == "unavailable" and "artifact_path" not in row:
        return dict(unit_id=uid, status="unavailable", reason=row["reason"],
                    average_precision=None, stable_scores=None)
    marker = f"units/{uid}.json"
    artifact = f"maps/{uid}.npz"
    hashes = run["artifact_sha256"]
    if (row["artifact_path"] != artifact or row["artifact_sha256"] != hashes[artifact]
            or sha256(safe_path(root, marker)) != hashes[marker]
            or sha256(safe_path(root, artifact)) != hashes[artifact]):
        raise ValueError(f"Stale unit or map hash for {name}")
    unit = read_json(root / marker)
    if matrix:
        # CD-008 adds links and baseline IDs to the joined view of the unit.
        matches = all(row.get(k) == v for k, v in unit.items()
                      if k not in ("method_metadata", "source_event_id"))
    else:
        matches = all(k in unit and unit[k] == v for k, v in row.items())
    if not matches or unit["method_metadata"]["method"] != row["method"]:
        raise ValueError(f"Unit and summary disagree for {name}")
    with np.load(root / artifact, allow_pickle=False) as saved:
        if ({"prediction", "native_prediction"}.intersection(saved.files)
                or any(not np.array_equal(saved[k], v) for k, v in inputs.items())):
            raise ValueError(f"Wrong native input or binary output for {name}")
        scores = saved["scores"]
        output = _validated_output(dict(scores=scores), inputs["support"], name)
        if not np.array_equal(saved["method_support"], output["method_support"]):
            raise ValueError(f"Wrong score support for {name}")
    arrays = dict(inputs, **output)
    metrics = condition_metrics(arrays, None)[0] if matrix else batch_map_metrics(arrays)
    if (any(row[k] != v for k, v in metrics.items() if k in row)
            or row.get("threshold_reason") != "no_authorised_frozen_threshold"):
        raise ValueError(f"Wrong metrics for {name}")
    item = dict(metrics, unit_id=uid, input_sha256=pair["input_sha256"], threshold=None,
                unit_path=str(root / marker), unit_sha256=hashes[marker],
                artifact_path=str(root / artifact), artifact_sha256=hashes[artifact],
                scores_sha256=array_sha256(scores), support_sha256=array_sha256(inputs["support"]),
                evaluable_sha256=array_sha256(inputs["evaluable"]))
    for key in ("elapsed_seconds", "extraction_id", "aggregation_seconds", "head_seconds"):
        if key in unit:
            item[key] = unit[key]
    if matrix:
        item["method_support_sha256"] = array_sha256(output["method_support"])
    return item


def _child_link(root, case):
    """Include audit and parity information even if no summary could be written."""
    link = dict(path=str(root), status="not_started")
    if (root / "run.json").is_file():
        run = read_json(root / "run.json")
        link.update(run_id=run["run_id"], status=run["status"], reason=run.get("error")
                    or run.get("reason"), config_sha256=run["config_sha256"])
        files = ("run.json", "request.json", "experiment_contract.json", "summary.json",
                 "events.jsonl")
        link["sha256"] = {f: sha256(root / f) for f in files if (root / f).is_file()}
        for line in (root / "events.jsonl").read_text().splitlines():
            event = json.loads(line)
            if (event["config_sha256"] != run["config_sha256"]
                    or event["run_id"] != run["run_id"]):
                raise ValueError("Child ledger does not match its run")
            if event["event_type"] == "final_layer_parity":
                parity = {k: event[k] for k in (
                    "pair_id", "condition", "passed", "max_abs_error", "atol", "shared_pixels",
                    "geometric_pixels", "layer_pixels", "reference_pixels")}
                if "extractions" in case:
                    case["extractions"].append(event["extraction"])
                    case["parity"].append(parity)
                else:
                    case.update(extraction=event["extraction"], final_layer_parity=parity)
    return link


def _check_batch_layers(case, summary, contract, model, baseline, meta, inputs, config):
    actual = contract["model"]
    if (actual["sources"] != model["sources"] or actual["checkpoint"] != model["checkpoint"]
            or actual.get("substitute") or actual["backbone"] != "dinov2_vits14"
            or summary["layers"] != contract["layers"]
            or [r["block_index"] for r in summary["layers"]] != config["indices"]):
        raise ValueError("Wrong layer provenance")
    if actual["device"] != config["device"]:
        raise ValueError("DINOv2 device differs from batch")
    if config["device"] != "cpu":
        if (not summary["extractions"]
                or any(e.get("forward_device") != config["device"] or e.get("cuda_peak_allocated_bytes", 0) <= 0
                       for e in summary["extractions"])):
            raise ValueError("Missing or inconsistent CUDA forward evidence")
        if any(row.get("head_device") != config["device"] for row in summary["per_pair"]
               if row["variant"] == config["head"]["variant"] and row["status"] == "completed"):
            raise ValueError("Missing or inconsistent CUDA head evidence")
    if config.get("all_conditions"):
        if (summary["parity"] != case["parity"] or summary["extractions"] != case["extractions"]
                or summary["condition_specs"] != config["condition_specs"]
                or summary["variants"] != _batch_names(config) or summary["calibration"]
                or actual.get("checkpoint_loading") != "weights_only" or actual["downloads"]
                or actual["checkpoint_keys"] < 1):
            raise ValueError("Wrong condition comparison, loader or parity log")
    else:
        expected = dict(meta, cohort="local", condition="original")
        expected["source_artifact_sha256"] = expected.pop("artifact_sha256")
        if (summary["baselines"] != baseline["per_pair"] or contract["cases"] != [expected]
                or summary["parity"] != [case["final_layer_parity"]]
                or summary["extractions"] != [case["extraction"]]):
            raise ValueError("Wrong layer provenance, extraction or parity")
        _check_extraction(case["pair_id"], "original", inputs["support"], case["extraction"],
                          case["final_layer_parity"], config["parity_atol"])


def _check_extraction(pair_id, condition, support, extraction, parity, tolerance):
    g = int(support.sum())
    if (any(e["pair_id"] != pair_id or e["condition"] != condition for e in (extraction, parity))
            or extraction["extraction_id"] != digest([pair_id, condition])[:32]
            or extraction["backbone_passes"] != 2 or parity["passed"] is not True
            or parity["atol"] != tolerance or not 0 <= parity["max_abs_error"] <= tolerance
            or not g or any(parity[k] != g for k in ("geometric_pixels", "layer_pixels",
                                                     "reference_pixels", "shared_pixels"))):
        raise ValueError("Wrong layer extraction or parity")


def _check_combinations(rows, maps, config):
    blocks = rows[:4]
    if [r["block_index"] for r in blocks] != config["indices"]:
        raise ValueError("Unexpected native block order")
    for row, key in zip(rows[4:], ("mean", "weighted", "head")):
        if (any(row.get(k) != v for k, v in config[key].items())
                or row["input_unit_ids"] != [b["unit_id"] for b in blocks]):
            raise ValueError(f"Unexpected {key} specification or input units")
        if key != "mean":
            scores = [maps[b["variant"]]["scores_sha256"] for b in blocks]
            if (row["input_artifact_sha256"] != [b["artifact_sha256"] for b in blocks]
                    or row["input_scores_sha256"] != scores):
                raise ValueError(f"Wrong {key} input hashes")
        if row["status"] == "completed":
            item = maps[row["variant"]]
            if (any(maps[b["variant"]]["lost_geometric_pixels"] for b in blocks)
                    or row["support_sha256"] != item["support_sha256"]
                    or row["scores_sha256"] != item["scores_sha256"]):
                raise ValueError(f"Wrong {key} support or scores")


def _window_grid(pair_id, condition, crop, masks, grid):
    """Cover the native grid, stopping at the first window that reaches each edge."""
    support = masks["support"]
    h, w = support.shape
    size, step = grid["size"], grid["stride"]
    grid_id = digest([pair_id, condition, crop, [h, w], grid])
    visible = support & ~masks["synthetic_occlusion"]
    windows = []
    for y in range(0, max(0, h - size) + step, step):
        for x in range(0, max(0, w - size) + step, step):
            region = np.s_[y:y + size, x:x + size]
            height, width = support[region].shape
            count = int(visible[region].sum())
            windows.append(dict(window_id=digest([grid_id, x, y])[:32],
                                xywh=[x, y, width, height], pad_right=size - width,
                                pad_bottom=size - height, valid_pixels=count,
                                valid_fraction=count / (size * size),
                                geometric_pixels=int(support[region].sum()),
                                evaluable_pixels=int(masks["evaluable"][region].sum())))
    return dict(grid_id=grid_id, shape_hw=[h, w], windows=windows)


def _common_delta(item, clean, masks, original):
    """Measure sensitivity on the same observable pixels, without using GT to select scores."""
    from .robustness_report import batch_map_metrics

    region = masks["support"] & original["support"] & ~masks["synthetic_occlusion"]
    known = region & masks["evaluable"]
    item.update(common_pixels=int(region.sum()), common_valid_pixels=int(known.sum()),
                geometric_loss_vs_shift_0=int(original["support"].sum() - masks["support"].sum()),
                valid_loss_vs_shift_0=int(original["evaluable"].sum() - known.sum()),
                mean_abs_delta_vs_shift_0=None, delta_ap_vs_shift_0=None,
                delta_stable_median_vs_shift_0=None)
    if not region.any() or clean is None or any(r["lost_geometric_pixels"] for r in (item, clean)):
        return
    if item is clean:
        item["mean_abs_delta_vs_shift_0"] = 0.
        if item["average_precision"] is not None:
            item["delta_ap_vs_shift_0"] = 0.
        if item["stable_scores"] is not None:
            item["delta_stable_median_vs_shift_0"] = 0.
        return
    with np.load(clean["artifact_path"], allow_pickle=False) as data:
        reference = data["scores"]
    with np.load(item["artifact_path"], allow_pickle=False) as data:
        scores = data["scores"]
    delta = np.abs(scores[region] - reference[region])
    item["mean_abs_delta_vs_shift_0"] = float(delta.mean(dtype=np.float64))
    # The current condition already evaluates exactly this intersection.
    if item["status"] == "completed":
        baseline = batch_map_metrics(dict(masks, method_support=masks["support"], scores=reference))
        if item["average_precision"] is not None:
            item["delta_ap_vs_shift_0"] = item["average_precision"] - baseline["average_precision"]
        if item["stable_scores"] is not None:
            item["delta_stable_median_vs_shift_0"] = (
                item["stable_scores"]["median"] - baseline["stable_scores"]["median"])


def _batch_matrix(case, config, layers, run, contract, summary, inputs, reuse):
    """Read CD-008's ten ordered groups, sharing one RGB pair and one grid per group."""
    from .robustness_prepare import array_sha256
    from .robustness_report import condition_metrics

    pair_id = case["pair_id"]
    names = _batch_names(config)
    conditions = config["conditions"]
    rows = summary["per_pair"]
    if ([(r["condition"], r["variant"]) for r in rows] !=
            [(c, n) for c in conditions for n in names]
            or len(contract["cases"]) != len(conditions)
            or any(len(case[k]) != len(conditions) for k in ("parity", "extractions"))
            or summary["baseline_run"] != case["children"]["pair"]["path"]):
        raise ValueError("Missing, duplicate or reordered condition results")
    clean = case["maps"].copy()
    reference = clean["rgb_diff"]
    grid = config["window_grid"]
    plan = dict(pair_id=pair_id, grid=grid, crop_xywh=case["crop_xywh"],
                reference=dict(path=reference["artifact_path"], key="reference",
                               sha256=reference["artifact_sha256"],
                               array_sha256=array_sha256(inputs["reference"])), conditions={})
    table = {}
    keys = [*config["indices"], config["mean"]["variant"],
            config["weighted"]["weight_spec_sha256"], config["head"]["head_spec_sha256"]]
    for i, condition in enumerate(conditions):
        group = rows[i * len(names):(i + 1) * len(names)]
        meta = contract["cases"][i]
        extraction = case["extractions"][i]
        fields = ("pair_id", "building_id", "sequence_id", "frame", "view_id", "crop_xywh",
                  "source_unit_id", "source_sha256", "reference_image_id", "source_image_id",
                  "reference_year", "source_year", "mode", "target", "split", "domain")
        if (any(meta[k] != case[k] for k in fields) or meta["condition"] != condition
                or meta["natural_visibility"] != "unknown" or meta["cohort"] != "local"
                or meta["support_policy"] != "joint_intersection_shifted_joint"):
            raise ValueError("Mismatched local condition identity")

        # shift_0 reuses CD-002. Block 2 carries CD-008 masks even on the clean grid.
        rgb, block = group[0], group[2]
        rgb_path = (safe_path(layers, f"maps/{digest([pair_id, 'rgb_diff', condition])[:32]}.npz")
                    if i else Path(reference["artifact_path"]))
        mask_path = safe_path(layers, f"maps/{digest([pair_id, condition, 2])[:32]}.npz")
        if rgb["score_path"] != str(rgb_path) or block["score_path"] != str(mask_path):
            raise ValueError(f"Unexpected RGB or mask path for {condition}")
        with np.load(rgb_path, allow_pickle=False) as saved:
            source = saved["source"]
        with np.load(mask_path, allow_pickle=False) as saved:
            masks = {k: saved[k] for k in ("support", "synthetic_occlusion", "evaluable",
                                          "known", "labels", "target", "reference_bits",
                                          "source_bits")}
        g = masks["support"]
        hidden = masks["synthetic_occlusion"]
        expected = g & (inputs["labels"] != 255) & ~hidden
        if (source.dtype != np.uint8 or source.shape != inputs["source"].shape
                or g.dtype != bool or g.shape != inputs["support"].shape
                or hidden.dtype != bool or hidden.shape != g.shape or np.any(hidden & ~g)
                or (condition != "occlusion" and hidden.any())
                or (not i and not np.array_equal(g, inputs["support"]))
                or np.any(g & ~inputs["support"])
                or not np.array_equal(masks["known"], inputs["labels"] != 255)
                or not np.array_equal(masks["target"], inputs["labels"])
                or not np.array_equal(masks["evaluable"], expected)
                or not np.array_equal(masks["labels"], np.where(expected, inputs["labels"], 255))
                or any(not np.array_equal(masks[k], inputs[k])
                       for k in ("reference_bits", "source_bits"))):
            raise ValueError(f"Wrong native inputs for {condition}")
        _check_extraction(pair_id, condition, g, extraction, case["parity"][i],
                          config["parity_atol"])
        payload = payload_sha256(dict(reference=inputs["reference"], source=source, support=g))
        window = _window_grid(pair_id, condition, case["crop_xywh"], masks, grid)
        maps = {}
        for j, row in enumerate(group):
            name = row["variant"]
            borrowed = i == 0 and j < 2
            method = name if j < 2 else "dinov2"
            if (any(row[k] != v for k, v in meta.items()) or row["method"] != method
                    or row["input_sha256"] != payload or row["threshold"] is not None
                    or row.get("reused", False) != borrowed
                    or (j >= 2 and (row["extraction_id"] != extraction["extraction_id"]
                                    or row["substitute"] is not False))):
                raise ValueError(f"Wrong map identity for {condition}/{name}")
            if borrowed:
                item = clean[name].copy()
                with np.load(item["artifact_path"], allow_pickle=False) as saved:
                    arrays = dict(masks, scores=saved["scores"],
                                  method_support=saved["method_support"])
                    item.update(condition_metrics(arrays, None)[0],
                                method_support_sha256=array_sha256(arrays["method_support"]))
            else:
                key = keys[j - 2] if j >= 2 else name
                identity = [pair_id, condition, key] if j >= 2 else [pair_id, key, condition]
                if row["run_id"] != layers.name:
                    raise ValueError("Mismatched layer run ID")
                item = _batch_map(layers, row, run, masks, name, digest(identity)[:32],
                                  dict(case, input_sha256=payload), matrix=True)
            if "artifact_path" in item:
                if (row["unit_id"] != item["unit_id"] or row["score_path"] != item["artifact_path"]
                        or row["artifact_sha256"] != item["artifact_sha256"]
                        or row["unit_path"] != item["unit_path"]
                        or row["unit_sha256"] != item["unit_sha256"]
                        or any(row[k] != v for k, v in item.items() if k in row
                               and k not in ("artifact_path",))):
                    raise ValueError(f"Mismatched saved {condition}/{name} map")
                if i == 0:
                    clean[name] = item
            else:
                item.update(condition_metrics(masks, None, unavailable=row["reason"])[0])
            _common_delta(item, clean.get(name), masks, inputs)
            item.update(pair_id=pair_id, condition=condition, variant=name, method=method,
                        building_id=case["building_id"], run_id=row["run_id"],
                        grid_id=window["grid_id"], natural_visibility="unknown",
                        input_sha256=payload, threshold=None, reason=row.get("reason"))
            maps[name] = table[item["unit_id"]] = item
        _check_combinations(group[2:], maps, config)
        window.update(source=dict(path=rgb["score_path"], key="source",
                                  sha256=rgb["artifact_sha256"], array_sha256=array_sha256(source)),
                      masks=dict(path=block["score_path"], sha256=block["artifact_sha256"],
                                 arrays={k: array_sha256(v) for k, v in masks.items()}),
                      input_sha256=payload, units={k: v["unit_id"] for k, v in maps.items()})
        plan["conditions"][condition] = window

    date = run["started_utc"][:10]
    path = safe_path(case["origin"], f"windows/{date}-{pair_id}.json")
    if not reuse:
        atomic_json(path, plan)
    payload = path.read_bytes()
    if json.loads(payload) != plan:
        raise ValueError(f"Changed C2.5 windows: {path}")
    case.update(c25=dict(path=str(path), sha256=hashlib.sha256(payload).hexdigest()), maps=table)


def _batch_chain(store, case, model, frozen_inputs, *, reuse=False,
                 producer=None):
    """Use the same validation on newly produced and previously completed children."""
    from facade_change.history_features import Fingerprints
    from .robustness_prepare import reviewed_pair

    record = store.record if producer is None else producer
    cfg = record["config"]
    full = cfg.get("all_conditions")
    pair_id = case["pair_id"]
    fp = _ConditionInputs() if full else Fingerprints()
    if producer is None:
        meta, inputs = reviewed_pair(cfg["prepared"], cfg["selection"],
                                     pair_id, fp)
    else:
        if not reuse or not full:
            raise ValueError("Frozen inputs require CD-010 readback")
        meta, inputs = _frozen_pair(cfg, case, frozen_inputs, fp)
    if (any(meta[k] != case[k] for k in meta) or payload_sha256(inputs) != case["input_sha256"]
            or any(frozen_inputs[p] != h for p, h in fp.files.items())):
        raise ValueError("Pair changed after batch preflight")
    inputs["evaluable"] = inputs["support"] & (inputs["labels"] != 255)
    origin = Path(case["origin"])
    base = origin / "children" / f"{origin.name}-{pair_id}-rgb"
    layers = base.with_name(f"{origin.name}-{pair_id}-layers")
    for role, path in (("pair", base), ("layers", layers)):
        if path.resolve() != path:
            raise ValueError("Unexpected child directory alias")
        case["stage"] = role
        returned = None
        try:
            if not reuse:
                if role == "pair":
                    returned = score_pair(base, prepared=cfg["prepared"],
                                          selection=cfg["selection"], pair_id=pair_id)
                else:
                    fp.verify()
                    returned = compare_layers(
                        layers, pair_run=base, pair_id=pair_id, source_root=cfg["source_root"],
                        checkpoint_path=cfg["checkpoint_path"], device=cfg["device"],
                        layer_weights=cfg["weighted"]["weights"],
                        layer_head="diagnostic",
                        **(dict(include_mean=True, all_conditions=True, _shared_rgb=True)
                           if full else {}))
                if not isinstance(returned, dict):
                    raise ValueError("Child did not return a summary")
        finally:
            case["children"][role] = _child_link(path, case)

        expected = dict(device="cpu" if role == "pair" else cfg["device"], pair_id=pair_id)
        if role == "pair":
            expected.update(task="CD-002", methods=["rgb_diff", "ssim"], passport=None,
                            fixture_run=None, prepared=cfg["prepared"], selection=cfg["selection"])
        else:
            expected.update(task="CD-006", baseline_run=str(base), methods=["dinov2"],
                            conditions=["original"], **{k: cfg[k] for k in (
                                "source_root", "checkpoint_path", "indices", "parity_atol",
                                "mean", "weighted", "head", "include_mean")})
            if full:
                expected.update(task="CD-008", all_conditions=True, shared_rgb=True,
                                conditions=cfg["conditions"],
                                condition_specs=cfg["condition_specs"])
                if producer is None:
                    _batch_inputs(dict(cfg, pair_ids=[pair_id]), fp)
            if producer is None:
                fp.add(cfg["checkpoint_path"], model["checkpoint"]["sha256"])
            else:
                _frozen_layer_inputs(path, case, frozen_inputs, fp, cfg)
        run, contract, summary = _child_snapshot(
            path, role, expected, record, fp.files, returned)
        rows = summary["per_pair"]
        if role == "pair":
            baseline = summary
            if (summary["pair"] != meta or contract["pair"] != meta or contract["operating_points"]
                    or summary["input_sha256"] != case["input_sha256"]
                    or contract["input_sha256"] != case["input_sha256"]
                    or [r["method"] for r in rows] != expected["methods"]
                    or any(r["route"] != "local" for r in rows)):
                raise ValueError("Wrong baseline identity or methods")
            for f in ("run.json", "summary.json", "experiment_contract.json"):
                fp.add(base / f, case["children"]["pair"]["sha256"][f])
            if full:
                fp.add(base / "request.json", run["artifact_sha256"]["request.json"])
            for row in rows:
                fp.add(safe_path(base, row["artifact_path"]), row["artifact_sha256"])
                key = row["method"]
                uid = digest(["local", pair_id, key])[:32]
                if full:
                    marker = f"units/{uid}.json"
                    fp.add(safe_path(base, marker), run["artifact_sha256"][marker])
                case["maps"][key] = _batch_map(base, row, run, inputs, key, uid, case)
        elif full:
            _check_batch_layers(case, summary, contract, model, baseline, meta, inputs, cfg)
            _batch_matrix(case, cfg, layers, run, contract, summary, inputs, reuse)
        else:
            _check_batch_layers(case, summary, contract, model, baseline, meta, inputs, cfg)
            keys = [*cfg["indices"], cfg["mean"]["variant"], cfg["weighted"]["weight_spec_sha256"],
                    cfg["head"]["head_spec_sha256"]]
            if ([r["variant"] for r in rows] != _batch_names(cfg)[2:]
                    or summary["baseline_run"] != str(base)):
                raise ValueError("Unexpected layer variants or baseline path")
            for row, key in zip(rows, keys):
                if (row["extraction_id"] != case["extraction"]["extraction_id"]
                        or row["run_id"] != run["run_id"] or row["cohort"] != "local"
                        or any(row[k] != meta[k] for k in ("sequence_id", "frame", "building_id",
                                                          "target", "source_unit_id"))
                        or row["substitute"] is not False or row["method"] != "dinov2"
                        or row["mode"] != "previous" or row["condition"] != "original"):
                    raise ValueError("Mismatched layer identity")
                name = row["variant"]
                uid = digest([pair_id, "original", key])[:32]
                case["maps"][name] = _batch_map(layers, row, run, inputs, name, uid, case)
            _check_combinations(rows, case["maps"], cfg)
        if run["status"] != "completed" or any(m["status"] != "completed"
                                               for m in case["maps"].values()):
            raise ValueError(summary.get("reason") or f"Incomplete {role} results")
    case.update(status="completed", stage="finished")


def _batch_names(cfg):
    return ["rgb_diff", "ssim", *[f"block_{i}" for i in cfg["indices"]],
            cfg["mean"]["variant"], cfg["weighted"]["variant"], cfg["head"]["variant"]]


def _batch_work(pairs):
    fresh = [p for p in pairs if not p["reused"]]
    extractions = [e for p in fresh for e in p.get("extractions", [p.get("extraction")]) if e]
    seconds = {}
    for case in fresh:
        for name, row in case["maps"].items():
            name = row.get("variant", name)
            for key in ("elapsed_seconds", "aggregation_seconds", "head_seconds"):
                if key in row:
                    seconds[name] = seconds.get(name, 0.) + row[key]
    return dict(requested=len(pairs), completed=sum(p["status"] == "completed" for p in pairs),
                reused=len(pairs) - len(fresh), extractions=len(extractions),
                backbone_passes=sum(e["backbone_passes"] for e in extractions),
                extraction_seconds=sum(e["elapsed_seconds"] for e in extractions),
                separate_map_seconds=seconds)


def _verified_child_artifacts(child, files=None):
    """The accepted run digest binds its artifact list, including every marker and map."""
    from facade_change.history_features import Fingerprints

    root = Path(child["path"])
    if root.resolve() != root:
        raise ValueError(f"Unexpected child directory alias: {root}")
    # Parse the very bytes bound by the accepted link. The child cannot
    # replace both a map and the expected digest in its run record.
    record = root / "run.json"
    payload = record.read_bytes()
    if hashlib.sha256(payload).hexdigest() != child["sha256"]["run.json"]:
        raise ValueError(f"Hash mismatch: {record}")
    artifacts = json.loads(payload)["artifact_sha256"]
    if files is None:
        files = Fingerprints()
    for name, expected in child["sha256"].items():
        if name != "run.json":
            files.add(safe_path(root, name), expected)
    for name, expected in artifacts.items():
        files.add(safe_path(root, name), expected)
    return artifacts


def _matrix_rows(case):
    return [dict(row, reused=case["reused"], origin=case["origin"],
                 windows_path=case["c25"]["path"], windows_sha256=case["c25"]["sha256"])
            for row in case["maps"].values()]


def _finish_matrix(store, index):
    """Keep requested denominators even for failed pairs. Match each condition separately."""
    from .robustness_report import batch_comparisons

    variants = index["variants"]
    by_condition = []
    rows = []
    for pair in index["pairs"]:
        if "c25" in pair:
            rows.extend(_matrix_rows(pair))
            pair["unit_ids"] = list(pair["maps"])
        else:
            pair["unit_ids"] = []
        del pair["maps"]
    groups = {(p["pair_id"], spec["id"]): dict(pair_id=p["pair_id"],
                                               building_id=p["building_id"], maps={})
              for p in index["pairs"] for spec in index["condition_specs"]}
    for row in rows:
        maps = groups[row["pair_id"], row["condition"]]["maps"]
        if row["variant"] in maps:
            raise ValueError("Duplicate batch condition map")
        maps[row["variant"]] = row
    for item in groups.values():
        maps = item["maps"]
        complete = list(maps) == variants and all(
            r["status"] == "completed" for r in maps.values())
        item["status"] = "completed" if complete else "unavailable"
    for spec in index["condition_specs"]:
        group = [groups[p["pair_id"], spec["id"]] for p in index["pairs"]]
        current = [p for p in group if p["status"] == "completed"]
        paired = [p for p in current
                  if groups[p["pair_id"], "shift_0"]["status"] == "completed"]
        matched = batch_comparisons(group, variants)
        matched.update(condition=spec["id"], requested=len(group),
                       pair_ids=[p["pair_id"] for p in current], paired_ids={})
        for field in ("mean_abs_delta_vs_shift_0", "delta_ap_vs_shift_0",
                      "delta_stable_median_vs_shift_0",
                      "valid_loss_vs_shift_0"):
            # Geometric counts do not require clean scores. Score changes
            # use one population per metric, shared by all nine variants.
            eligible = current
            if field != "valid_loss_vs_shift_0":
                eligible = [p for p in paired if all(
                    r[field] is not None for r in p["maps"].values())]
                matched["paired_ids"][field] = [p["pair_id"] for p in eligible]
            for name in variants:
                buildings = {}
                for p in eligible:
                    value = p["maps"][name][field]
                    buildings.setdefault(p["building_id"], []).append(value)
                means = [np.mean(values) for values in buildings.values()]
                matched["maps"][name]["building_mean_" + field] = (
                    float(np.mean(means)) if means else None)
                matched["maps"][name][field + "_building_count"] = len(means)
        by_condition.append(matched)
    index.update(per_pair=rows, matched=dict(by_condition=by_condition,
                 case_count=sum(r["pair_count"] for r in by_condition)))
    _write_matrix_csv(store, rows)


def _write_matrix_csv(store, rows):
    """Bind the header, row order and cells to the bytes actually saved."""
    path = store.out / "per_pair.csv"
    checksum = _check_matrix_csv(path, rows, write=True)
    store.condition_hashes[path.name] = checksum


def _check_matrix_csv(path, rows, *, write=False):
    from .robustness_report import write_csv

    table = [{k: json.dumps(v, ensure_ascii=False)
              if isinstance(v, (dict, list)) else v for k, v in row.items()}
             for row in rows]
    columns = list(dict.fromkeys(k for r in table for k in r)) or ["status"]
    expected = [[str(r[k]) if r.get(k) is not None else "" for k in columns]
                for r in table]
    if write:
        write_csv(path, table)
    payload = path.read_bytes()
    try:
        stream = io.StringIO(payload.decode("utf-8"), newline="")
        saved = csv.reader(stream, strict=True)
        if next(saved, None) != columns or list(saved) != expected:
            raise ValueError("header or rows differ from the issued table")
    except (csv.Error, ValueError) as exc:
        raise ValueError(f"Invalid batch table {path}: {exc}") from exc
    return hashlib.sha256(payload).hexdigest()


def _publish_matrix(store, summary, fp):
    """Include the summary write in the final check of accepted evidence."""
    from facade_change.methods.dinov2 import _source_provenance

    path = store.out / "summary.json"
    try:
        atomic_json(path, copy.deepcopy(summary))
        _bind_condition_json(store, path.name, summary)
        if store.record["kind"] == _COMPRESSION_KIND:
            fp.verify()
            return _condition_files(store)
        for pair in summary["pairs"]:
            if "c25" in pair:
                _check_windows(pair)
                for child in pair["children"].values():
                    _verified_child_artifacts(child)
        fp.verify()
        files = _condition_files(store)
        issued = read_json(store.out / "experiment_contract.json")
        source = store.record["config"]["source_root"]
        if _source_provenance(source) != issued["model"]["sources"]:
            raise ValueError(f"DINOv2 source changed during batch: {source}")
        return files
    except BaseException:
        if path.is_file():
            date = store.record["started_utc"][:10]
            path.rename(store.out / f"{date}-failed-summary.json")
        raise


def _check_windows(case):
    path = Path(case["c25"]["path"])
    if path.resolve() != path or sha256(path) != case["c25"]["sha256"]:
        raise ValueError(f"Hash mismatch: {path}")
    return path


def _finish_pairs(store, index):
    """Recheck fresh and reused children before computing the final matched population."""
    from .robustness_report import batch_comparisons

    artifacts = {}
    full = store.record["config"].get("all_conditions")
    for case in index["pairs"]:
        for role, child in case["children"].items():
            if child["status"] not in ("completed", "completed_with_failures"):
                continue
            root = Path(child["path"])
            try:
                verified = _verified_child_artifacts(child)
            except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
                reason = f"{type(exc).__name__}: {exc}"
                case.pop("c25", None)
                if case["status"] == "completed":
                    case.update(status="failed", stage=f"verify_{role}", reason=reason)
                for row in case["maps"].values():
                    if "artifact_path" in row and root in Path(row["artifact_path"]).parents:
                        row.update(status="unavailable", reason=reason, average_precision=None,
                                   stable_scores=None)
                store.event("child_invalidated", pair_id=case["pair_id"], role=role, reason=reason)
                continue
            if not case["reused"]:
                relative = root.relative_to(store.out)
                artifacts.update({str(relative / k): v for k, v in verified.items()})
        if "c25" in case:
            try:
                path = _check_windows(case)
                if not case["reused"]:
                    artifacts[str(path.relative_to(store.out))] = case["c25"]["sha256"]
            except (OSError, ValueError) as exc:
                case.pop("c25")
                reason = f"{type(exc).__name__}: {exc}"
                case.update(status="failed", stage="verify_windows", reason=reason)
                store.event("child_invalidated", pair_id=case["pair_id"], role="windows",
                            reason=reason)
    pairs = index["pairs"]
    index["work"] = _batch_work(pairs)
    if full:
        _finish_matrix(store, index)
    else:
        index["matched"] = batch_comparisons(pairs, index["variants"])
    if index.get("status") != "interrupted" and index["work"]["completed"] != len(pairs):
        index["reason"] = "incomplete_pairs"
    return artifacts


def _check_matrix_owner(case, owners, children):
    """Reconcile the rebuilt links with the batch that produced this pair."""
    origin = Path(case["origin"])
    status, hashes = owners[origin]

    def check(path, expected):
        name = str(Path(path).relative_to(origin))
        # Interrupted runs may index only the four top-level documents.
        if status == "interrupted" and name not in hashes:
            return
        recorded = hashes.get(name)
        if not isinstance(recorded, str) or recorded != expected:
            raise ValueError(f"Owner index mismatch for {name} in {origin}")

    check(case["c25"]["path"], case["c25"]["sha256"])
    for row in case["maps"].values():
        check(row["unit_path"], row["unit_sha256"])
        check(row["artifact_path"], row["artifact_sha256"])
    for root, artifacts in children.items():
        for name, expected in artifacts.items():
            check(root / name, expected)


def _resume_pairs(history, store, fp, contract, index):
    """Verify the full reuse set before scoring any retries. Leave the source untouched."""
    previous, fingerprints, owners = history
    for name, expected in fingerprints.items():
        fp.add(name, expected)
    run_sha = fingerprints[str(safe_path(previous, "run.json"))]
    run = read_json(previous / "run.json")
    if (run["kind"] != _BATCH_KIND or run["run_id"] != previous.name
            or run["status"] not in ("completed", "completed_with_failures", "interrupted")
            or any(run[k] != store.record[k] for k in
                   ("config", "config_sha256", "environment", "code_sha256"))):
        raise ValueError("Incompatible batch run, request, code or environment")
    saved = read_json(previous / "summary.json")
    if (read_json(previous / "request.json") != run["config"]
            or read_json(previous / "experiment_contract.json") != contract
            or saved["run_id"] != run["run_id"] or saved["status"] != run["status"]
            or saved["mode"] != "local" or saved.get("substitute") is not False
            or saved["variants"] != index["variants"]
            or [r["pair_id"] for r in saved["pairs"]] != run["config"]["pair_ids"]):
        raise ValueError("Changed batch inputs, model or index")
    index["resume_from"] = dict(path=str(previous), run_sha256=run_sha)
    full = run["config"].get("all_conditions")
    for case, old in zip(index["pairs"], saved["pairs"]):
        if old["status"] != "completed":
            continue
        if not old["reused"] and Path(old["origin"]) != previous:
            raise ValueError("Mismatched child origin")
        case.update(origin=old["origin"], reused=old["reused"])
        _batch_chain(store, case, contract["model"], contract["inputs"], reuse=True)
        verified = case
        if full:
            rows = [r for r in saved["per_pair"] if r["pair_id"] == case["pair_id"]]
            if _matrix_rows(case) != rows:
                raise ValueError("Stored condition rows differ from verified child maps")
            verified = dict(case, unit_ids=list(case["maps"]))
            del verified["maps"]
        if verified != old:
            raise ValueError("Stored pair differs from verified child results")
        children = {Path(child["path"]): _verified_child_artifacts(child)
                    for child in case["children"].values()}
        if full:
            _check_matrix_owner(case, owners, children)
    for case in index["pairs"]:
        if case["status"] != "completed":
            continue
        case["reused"] = True
        store.event("pair_reused", pair_id=case["pair_id"], origin=case["origin"])


def _run_pairs(store, fp, contract, _x1, *, history):
    from facade_change.methods.base import file_provenance
    from facade_change.methods.dinov2 import _source_provenance

    config = store.record["config"]
    requests = _batch_inputs(config, fp)
    if not (Path(config["source_root"]) / "hubconf.py").is_file():
        raise FileNotFoundError("Missing DINOv2 hubconf.py")
    model = dict(sources=_source_provenance(config["source_root"]),
                 checkpoint=file_provenance(config["checkpoint_path"]))
    fp.add(config["checkpoint_path"], model["checkpoint"]["sha256"])
    _torch_environment(store)
    contract = dict(contract, model=model, pairs=requests, inputs=fp.files.copy())
    store.contract(contract)
    if config.get("all_conditions"):
        _bind_condition_json(store, "experiment_contract.json", contract)
    pairs = [dict(req, origin=str(store.out), status="pending", stage="pending",
                  reason=None, children={}, maps={}, reused=False) for req in requests]
    names = _batch_names(config)
    index = dict(mode="local", substitute=False, scope="reviewed_val_previous",
                 threshold_reason="no_authorised_frozen_threshold", variants=names, pairs=pairs,
                 stable_quantiles="linear interpolation at (n - 1) * q", run_id=store.out.name)
    if config.get("all_conditions"):
        index.update(scope="all_conditions", condition_specs=config["condition_specs"],
                     window_grid=config["window_grid"])
        for case in pairs:
            case.update(extractions=[], parity=[])
    if history is not None:
        _resume_pairs(history, store, fp, contract, index)
    try:
        for case in pairs:
            if case["reused"]:
                continue
            try:
                _batch_chain(store, case, model, contract["inputs"])
            except KeyboardInterrupt:
                case.update(status="interrupted", reason="KeyboardInterrupt")
                raise
            except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
                # A changed shared input is fatal, even if detected inside one child.
                fp.verify()
                if _source_provenance(config["source_root"]) != model["sources"]:
                    raise ValueError("DINOv2 source changed during the batch") from exc
                case.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
            store.event("pair_finished", pair_id=case["pair_id"], status=case["status"],
                        reason=case["reason"])
        if _source_provenance(config["source_root"]) != model["sources"]:
            raise ValueError("DINOv2 source changed during the batch")
    except KeyboardInterrupt:
        index["status"] = "interrupted"
        _finish_pairs(store, index)
        if config.get("all_conditions"):
            store.record["artifact_sha256"] = _publish_matrix(store, index, fp)
        else:
            atomic_json(store.out / "summary.json", index)
            files = ("summary.json", "request.json",
                     "experiment_contract.json")
            store.record["artifact_sha256"] = {
                name: sha256(store.out / name) for name in files}
        raise
    return index


# CD-011. Rebuild the CD-010 chain with its producer's recorded inputs.
# Reading the saved RGB unit replaces access to preparation and model files.
def _frozen_pair(cfg, case, inputs, fp):
    from facade_change.methods.base import validate_rgb_inputs

    pid = case["pair_id"]
    transition = [case["sequence_id"], case["frame"]]
    if (case["domain"] != "real" or case["split"] != "val"
            or case["mode"] != "previous" or case["target"] != "step_event"
            or type(case["frame"]) is not int or case["frame"] < 1
            or pid != "pair-" + digest(transition)[:24]
            or case["reference_year"] >= case["source_year"]
            or str(case["reference_image_id"]) == str(case["source_image_id"])
            or not all(case[k] for k in ("building_id", "view_id",
                                         "source_unit_id"))):
        raise ValueError(f"Invalid VAL/PREVIOUS observation: {pid}")
    prepared = Path(cfg["prepared"])
    artifact = safe_path(prepared, case["prepared_artifact"])
    for path in (prepared / "manifest.json", cfg["selection"], artifact):
        fp.files[str(path)] = inputs[str(path)]
    if fp.files[str(artifact)] != case["artifact_sha256"]:
        raise ValueError(f"Wrong preparation binding: {pid}")
    meta = {k: case[k] for k in (
        "domain", "split", "building_id", "sequence_id", "frame", "mode",
        "target", "pair_id", "source_unit_id", "artifact_sha256",
        "label_source", "boundary_tolerance")}
    origin = Path(case["origin"])
    uid = digest(["local", pid, "rgb_diff"])[:32]
    path = safe_path(origin,
                     f"children/{origin.name}-{pid}-rgb/maps/{uid}.npz")
    with np.load(path, allow_pickle=False) as raw:
        keys = ("reference", "source", "support", "labels",
                "reference_bits", "source_bits")
        arrays = {k: raw[k] for k in keys}
    _check_matrix_crop(case, arrays["support"].shape)
    validate_rgb_inputs(arrays["reference"], arrays["source"],
                        arrays["support"])
    return meta, arrays


def _frozen_layer_inputs(root, case, inputs, fp, cfg):
    declared = read_json(root / "experiment_contract.json")["inputs"]
    extra = {k: v for k, v in declared.items() if k not in fp.files}
    if (any(k not in inputs or inputs[k] != v for k, v in extra.items())
            or cfg["checkpoint_path"] not in extra
            or case["source_sha256"] not in extra.values()):
        raise ValueError(f"Inconsistent frozen inputs: {root}")
    fp.files.update(extra)


def _producer_config(run, path):
    encoded = json.dumps(run["config"], sort_keys=True, ensure_ascii=False,
                         allow_nan=False).encode()
    if (run["schema_version"] != 1 or run["run_id"] != path.name
            or hashlib.sha256(encoded).hexdigest() != run["config_sha256"]
            or read_json(path / "request.json") != run["config"]):
        raise ValueError(f"Changed producer configuration: {path}")


def _compression_bytes(path, expected):
    """Authenticate the same snapshot the decoder will consume."""
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Compression input hash mismatch: {path}")
    return payload


def _compression_npz(path, expected):
    return np.load(io.BytesIO(_compression_bytes(path, expected)),
                   allow_pickle=False)


def _read_compression_batch(store, fp):
    marker = Path(store.record["config"]["batch_run"])
    root = marker.parent
    fp.add(marker)
    run = read_json(marker)
    cfg = run["config"]
    if (run["kind"] != _BATCH_KIND or run["status"] != "completed"
            or cfg.get("task") != "CD-010" or not cfg.get("all_conditions")):
        raise ValueError(f"Expected completed CD-010 --all-conditions: "
                         f"{marker}")
    ids = cfg["pair_ids"]
    expected = _batch_config(
        cfg["prepared"], cfg["selection"], ids, cfg["source_root"],
        cfg["checkpoint_path"], _weighted_spec(_BATCH_WEIGHTS), True, cfg["device"])
    if not ids or len(ids) != len(set(ids)) or digest(cfg) != digest(expected):
        raise ValueError(f"Incompatible CD-010 configuration: {marker}")
    _, history, owners = _batch_history(store.out, root, cfg)
    for path, checksum in history.items():
        fp.add(path, checksum)
    contract = read_json(root / "experiment_contract.json")
    inputs, model = contract["inputs"], contract["model"]
    codes = run["code_sha256"]
    pairs = contract["pairs"]
    hashes = [*codes.values(), *inputs.values(),
              model["sources"]["python_tree_sha256"]]
    if (contract["config"] != cfg or contract["code_sha256"] != codes
            or "robustness_run.py" not in codes
            or any(not re.fullmatch("[0-9a-f]{64}", v) for v in hashes)
            or model["checkpoint"]["path"] != cfg["checkpoint_path"]
            or model["sources"]["path"] != cfg["source_root"]
            or model["checkpoint"]["sha256"] != inputs[cfg["checkpoint_path"]]
            or [p["pair_id"] for p in pairs] != ids
            or len({p["source_unit_id"] for p in pairs}) != len(ids)
            or len({p["prepared_artifact"] for p in pairs}) != len(ids)):
        raise ValueError(f"Invalid CD-010 experiment contract: {root}")
    _check_batch_sequences(pairs)
    transitions = {(str(p["reference_image_id"]), str(p["source_image_id"]),
                    tuple(p["crop_xywh"] or ())) for p in pairs}
    if len(transitions) != len(ids):
        raise ValueError(f"Duplicate source transitions: {root}")
    summaries = {}
    for origin in owners:
        record = read_json(origin / "run.json")
        _producer_config(record, origin)
        saved = summaries[origin] = read_json(origin / "summary.json")
        if (record["environment"] != run["environment"]
                or record["code_sha256"] != codes
                or read_json(origin / "experiment_contract.json") != contract
                or saved["mode"] != "local" or saved["substitute"] is not False
                or saved["scope"] != "all_conditions"
                or saved["window_grid"] != cfg["window_grid"]
                or saved["condition_specs"] != cfg["condition_specs"]
                or saved["variants"] != _batch_names(cfg)):
            raise ValueError(f"Inconsistent CD-010 history: {origin}")
        _check_matrix_csv(origin / "per_pair.csv", saved["per_pair"])

    summary = summaries[root]
    rows = []
    plans = []
    for i, (request, saved) in enumerate(zip(pairs, summary["pairs"])):
        case = dict(request, origin=saved["origin"], reused=saved["reused"],
                    reason=None, children={}, maps={}, extractions=[],
                    parity=[])
        origin = Path(case["origin"])
        try:
            _batch_chain(store, case, model, inputs, reuse=True, producer=run)
            verified = dict(case, unit_ids=list(case["maps"]))
            del verified["maps"]
            owner = summaries[origin]
            if (verified != saved or dict(verified, reused=False)
                    != owner["pairs"][i]):
                raise ValueError("Changed pair, origin or C2.5 binding")
            children = {}
            for role, child in case["children"].items():
                path = Path(child["path"])
                fp.add(path / "run.json", child["sha256"]["run.json"])
                _producer_config(read_json(path / "run.json"), path)
                artifacts = _verified_child_artifacts(child, fp)
                if role == "layers" and "per_pair.csv" not in artifacts:
                    raise ValueError(f"Missing index: {path / 'per_pair.csv'}")
                children[path] = artifacts
            _check_matrix_owner(case, owners, children)
            windows = case["c25"]
            fp.add(windows["path"], windows["sha256"])
            plans.append(json.loads(_compression_bytes(
                windows["path"], windows["sha256"])))
            rows.extend(_matrix_rows(case))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"Invalid CD-010 pair {ids[i]}: {exc}") from exc
    if rows != summary["per_pair"]:
        raise ValueError(f"Changed CD-010 condition rows: {root}")
    return contract, plans, {r["unit_id"]: r for r in rows}


def _msdzip_tasks(contract):
    """Allow partial coverage and distinct H0 and H1 for one condition."""
    if "tasks" not in contract:
        raise ValueError("Missing MSDZip tasks")
    tasks = contract["tasks"]
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Expected a nonempty list of MSDZip tasks")
    declared = set()
    for task in tasks:
        if (not isinstance(task, list) or len(task) != 2
                or task[0] not in ("H0", "H1")
                or not isinstance(task[1], str) or not task[1].strip()):
            raise ValueError(f"Malformed MSDZip task: {task!r}")
        key = tuple(task)
        if key in declared:
            raise ValueError(f"Duplicate MSDZip task: {key}")
        declared.add(key)
    return declared


def _msdzip_record(root, row, pair, group, expected):
    """Match only saved H1 ABS evidence on the exact same RGB and support."""
    method = "msdzip_abs"
    pid = pair["pair_id"]
    condition = row["condition"]
    uid = digest([pid, method, "H1", condition])[:32]
    required = dict(unit_id=uid, pair_id=pid, status="completed",
                    method=method, variant="current_train", hypothesis="H1",
                    source_input_unit_id=pair["source_unit_id"],
                    source_artifact_sha256=pair["artifact_sha256"],
                    input_sha256=group["input_sha256"], output_kind="score",
                    artifact_path=f"maps/{uid}.npz")
    keys = ("sequence_id", "frame", "domain", "split", "mode", "target",
            "building_id")
    if (any(row.get(k) != v for k, v in required.items())
            or any(row[k] != pair[k] for k in keys)):
        raise ValueError(f"Wrong observation or condition for {uid}")
    _verify_metadata(expected, row["method_metadata"], method)
    marker = safe_path(root, f"units/{uid}.json")
    path = safe_path(root, required["artifact_path"])
    payload = marker.read_bytes()
    if json.loads(payload) != row:
        raise ValueError(f"Changed MSDZip marker: {marker}")
    with _compression_npz(path, row["artifact_sha256"]) as arrays:
        g, nll = arrays["support"], arrays["raw_scores"]
        validate_output(arrays, g, method)
        if (payload_sha256(arrays) != group["input_sha256"]
                or not np.isnan(nll[~g]).all() or np.any(nll[g] < 0)
                or not np.allclose(arrays["scores"][g], -np.expm1(-nll[g] / 8),
                                   rtol=0, atol=1e-6)):
            raise ValueError(f"Incompatible NLL or native support: {path}")
    return dict(path=str(path), sha256=row["artifact_sha256"],
                unit_path=str(marker),
                unit_sha256=hashlib.sha256(payload).hexdigest())


def _saved_msdzip(marker, batch, plans, fp):
    result = dict(available=False, entries={}, units="NLL bits/input byte")
    if not marker:
        return dict(result, reason="no_msdzip_run")
    errors = (ValueError, KeyError, OSError, EOFError, TypeError, IndexError,
              AttributeError)
    root = Path(marker).parent
    try:
        module = importlib.import_module("facade_change.2026-10-04_msdzip_h0")
        saved = _ConditionInputs()
        run = json.loads(_compression_bytes(marker, saved.add(marker)))
        report = root / "summary.json"
        summary = json.loads(_compression_bytes(report, saved.add(report)))
        contract = run["contract"]
        model = contract["models"]["msdzip_abs"]
        expected = model["expected_metadata"]
        checkpoint = expected["checkpoint_sha256"]
        manifest = str(Path(batch["config"]["prepared"]) / "manifest.json")
        log = root / "events.jsonl"
        with io.BytesIO(_compression_bytes(log, saved.add(log))) as events:
            starts = [entry["contract_sha256"]
                      for entry in map(json.loads, events)
                      if entry["event_type"] in ("started", "resumed")]
        if (Path(marker).name != "run.json" or run["schema_version"] != 1
                or not starts or set(starts) != {digest(contract)}
                or run["kind"] != "real_robustness_run"
                or run["status"] not in ("completed",
                                         "completed_with_failures")
                or summary["status"] != run["status"]
                or "msdzip_abs" not in contract["methods"]
                or contract["pair_ids"] != summary["pair_ids"]
                or contract["manifest_sha256"] != batch["inputs"][manifest]
                or contract["selection_sha256"] != batch["inputs"][
                    batch["config"]["selection"]]
                or not contract["code_sha256"]
                or any(not re.fullmatch("[0-9a-f]{64}", h)
                       for h in contract["code_sha256"].values())
                or expected["schema_version"] != 1
                or expected["kind"] != "original_msdzip_h0_frozen"
                or expected["representation"] != "abs"
                or expected["source_sha256"] != module.SOURCE_SHA256
                or expected["source_commit"] != module.SOURCE_COMMIT
                or expected["protocol"] != module.PROTOCOL
                or not re.fullmatch("[0-9a-f]{64}", checkpoint)
                or model["model_files_sha256"][expected["checkpoint_path"]]
                != checkpoint):
            raise ValueError("Incompatible MSDZip run, model or preparation")
        tasks = _msdzip_tasks(contract)
        result.update(checkpoint_sha256=checkpoint,
                      model_identity_sha256=digest(model_identity(expected)),
                      contract_sha256=digest(contract))
        rows = {}
        for row in summary["results"]:
            if row["method"] == "msdzip_abs" and row["hypothesis"] == "H1":
                key = row["pair_id"], row["condition"]
                if key in rows or key[0] not in contract["pair_ids"]:
                    raise ValueError(f"Ambiguous MSDZip observation: {key}")
                rows[key] = row
    except errors as exc:
        return dict(result, reason=f"{type(exc).__name__}: {exc}")
    for pair, plan in zip(batch["pairs"], plans):
        for condition, group in plan["conditions"].items():
            producer = "original" if condition == "shift_0" else condition
            key = pair["pair_id"], producer
            if key not in rows:
                continue
            try:
                if ("H1", producer) not in tasks:
                    raise ValueError(f"Undeclared MSDZip task: H1/{producer}")
                entry = _msdzip_record(root, rows[key], pair, group, expected)
            except errors as exc:
                entry = dict(reason=f"{type(exc).__name__}: {exc}")
            else:
                saved.add(entry["path"], entry["sha256"])
                saved.add(entry["unit_path"], entry["unit_sha256"])
                result["available"] = True
            result["entries"][group["grid_id"]] = entry
    if result["available"]:
        for path, checksum in saved.files.items():
            fp.add(path, checksum)
    else:
        result["reason"] = "no_compatible_msdzip_units"
    return result


_FUSIONS = {
    "b11": ("b11",),
    "b11_zstd": ("b11", "zstd_interleaved"),
    "b11_openzl": ("b11", "openzl_separate"),
    "b11_msdzip": ("b11", "msdzip_nll"),
    "b11_msdzip_openzl": ("b11", "msdzip_nll", "openzl_separate"),
}


def _compression_protocol():
    from facade_change.methods.compression import C25_PERMUTATION, C25_SEED

    return dict(
        seed=C25_SEED, permutation=C25_PERMUTATION,
        residual="abs(int16(late)-int16(early)), uint8, invisible bytes zero",
        aggregation="mean of covering windows at visible pixels",
        orientation="higher = more change evidence",
        units=dict(mean_abs="uint8 intensity", entropy="mean channel bits",
                   codecs="8*frame_bytes/3072", msdzip_nll="NLL bits/byte"),
        primary_zstd="zstd_interleaved", primary_openzl="openzl_separate",
        scale="native B11, mean_abs/255, entropy/8, 1-exp(-bits_per_byte/8) "
              "for measured lengths and NLL as in the frozen scorers, "
              "same scales for diagnostics and equal-weight fusion",
        fusion={k: dict(inputs=list(v), weights=[1 / len(v)] * len(v))
                for k, v in _FUSIONS.items()},
        population="separate by condition and available fusion membership, "
                   "common visible finite pixels, known labels only for AP "
                   "and stable diagnostics, equal building means",
        undefined="null AP without positives, null median without stable "
                  "pixels, unavailable signals excluded for the entire group",
        resources="perf_counter seconds per codec call including framing, "
                  "run cost wall seconds and process high-water RSS bytes")


def _comparison_scores(native):
    """Preserve raw measurements. Compare components on fixed scales."""
    scores = {}
    for name, value in native.items():
        if name == "b11":
            scores[name] = value
        elif name in ("mean_abs", "entropy"):
            scores[name] = value / (255 if name == "mean_abs" else 8)
        else:
            scores[name] = -np.expm1(-value / 8)
    for name, keys in _FUSIONS.items():
        if len(keys) > 1 and all(k in scores for k in keys):
            scores[name] = np.mean([scores[k] for k in keys], axis=0)
    return scores


def _compression_metrics(scores, common, masks, clean):
    from .robustness_report import batch_map_metrics

    known = common & masks["known"]
    labels = np.where(known, masks["labels"], 255)
    paired = common.copy()
    for name in scores:
        if name in clean:
            paired &= np.isfinite(clean[name])
    metrics = {}
    for name, score in scores.items():
        result = batch_map_metrics(dict(
            scores=score, support=common, method_support=common,
            labels=labels, evaluable=known))
        stable = result["stable_scores"]
        delta = None
        if name in clean and paired.any():
            differences = np.abs(score[paired] - clean[name][paired])
            delta = float(differences.mean(dtype=np.float64))
        metrics[name] = dict(
            ap=result["average_precision"],
            ap_reason=(result.get("average_precision_reason")
                       or result.get("reason")),
            stable=stable, median=stable["median"] if stable else None,
            mean_abs_delta_vs_shift_0=delta,
            supported_pixels=int(np.isfinite(score).sum()))
    for item in metrics.values():
        for key in ("ap", "median"):
            value = item[key]
            item[key + "_delta_vs_b11"] = (
                None if value is None else value - metrics["b11"][key])
    return metrics, known, int(paired.sum())


def _comparison_groups(rows):
    """Do not mix different available components or weight by crop count."""
    from collections import defaultdict

    groups = defaultdict(list)
    for row in rows:
        groups[row["condition"], tuple(row["variants"])].append(row)
    result = []
    for (condition, variants), group in groups.items():
        buildings = defaultdict(list)
        for row in group:
            buildings[row["building_id"]].append(row)
        fields = {k: "metrics" for k in (
            "ap", "ap_delta_vs_b11", "median", "median_delta_vs_b11",
            "mean_abs_delta_vs_shift_0")}
        if group[0].get("c25a"):
            fields["mean_delta_bytes"] = "c25a"
        by_building = {}
        for building, pairs in buildings.items():
            stats = {}
            for field, source in fields.items():
                names = group[0][source]
                eligible = [p for p in pairs if all(
                    p[source][name][field] is not None for name in names)]
                means = {k: float(np.mean([p[source][k][field]
                                           for p in eligible]))
                         for k in names} if eligible else None
                stats[field] = dict(pair_ids=[p["pair_id"] for p in eligible],
                                    count=len(eligible), means=means)
            by_building[building] = stats
        aggregate = {}
        for field, source in fields.items():
            names = group[0][source]
            included = {k: v[field]["means"] for k, v in by_building.items()
                        if v[field]["count"]}
            means = {k: float(np.mean([m[k] for m in included.values()]))
                     for k in names} if included else None
            aggregate[field] = dict(building_ids=list(included),
                                    count=len(included), means=means)
        result.append(dict(condition=condition, variants=list(variants),
                           comparison=group[0]["comparison"],
                           pair_ids=[p["pair_id"] for p in group],
                           count=len(group), buildings=by_building,
                           building_means=aggregate))
    return result


class _WindowTable:
    """Stream the table and hash the issued bytes, not a later snapshot."""

    def __init__(self, path):
        self.path = path
        self.digest = hashlib.sha256()
        self.stats = dict(path=path.name, count=0, padded=0, eligible=0,
                          empty=0, exclusions={}, codecs={})

    def write(self, stream, record):
        payload = (json.dumps(record, allow_nan=False) + "\n").encode()
        self.digest.update(payload)
        stream.write(payload)
        stats = self.stats
        stats["count"] += 1
        stats["eligible"] += int(record["eligible"])
        stats["padded"] += int(record["padded"])
        stats["empty"] += int(not record["visible_pixels"])
        reason = record["permutation_exclusion"]
        if reason:
            excluded = stats["exclusions"]
            excluded[reason] = excluded.get(reason, 0) + 1
        for name, item in record["measurements"].items():
            if "original" not in item:
                continue
            total = stats["codecs"].setdefault(name, dict(
                original_bytes=0, eligible_original_bytes=0, permuted_bytes=0,
                encode_seconds=0., decode_seconds=0., round_trips=0))
            total["original_bytes"] += item["original"]["bytes"]
            if "permuted" in item:
                total["eligible_original_bytes"] += item["original"]["bytes"]
                total["permuted_bytes"] += item["permuted"]["bytes"]
            for key in ("original", "permuted"):
                if key in item:
                    total["round_trips"] += 1
                    for field in ("encode_seconds", "decode_seconds"):
                        total[field] += item[key][field]


def _compression_condition(store, pair, condition, reference, group, units,
                           msd, clean, specs, codecs, write):
    from facade_change.methods.compression import compression_maps

    grid = group["grid_id"]
    row = dict(pair_id=pair["pair_id"], building_id=pair["building_id"],
               condition=condition, grid_id=grid, origin=pair["origin"],
               condition_input_sha256=group["input_sha256"])
    with _compression_npz(group["source"]["path"],
                          group["source"]["sha256"]) as data:
        source = data["source"]
    with _compression_npz(group["masks"]["path"],
                          group["masks"]["sha256"]) as data:
        masks = {k: data[k] for k in ("support", "synthetic_occlusion",
                                      "known", "labels", "evaluable")}
    visible = masks["support"] & ~masks["synthetic_occlusion"]
    deltas = {name: [] for name in codecs}

    def emit(window):
        write(dict(row, **window))
        for name in codecs:
            if window["eligible"]:
                item = window["measurements"][name]
                deltas[name].append(item["delta_bytes"])

    native, counts = compression_maps(reference, source, visible,
                                      group["windows"], specs, codecs, emit)
    unit = units[group["units"]["block_11"]]
    with _compression_npz(unit["artifact_path"],
                          unit["artifact_sha256"]) as data:
        b11 = data["scores"]
        method = data["method_support"]
    native["b11"] = np.where(visible & method, b11, np.nan)
    entry = msd["entries"].get(grid, {})
    unavailable = {n: s["reason"] for n, s in specs.items()
                   if not s["available"]}
    if "path" in entry:
        with _compression_npz(entry["path"], entry["sha256"]) as data:
            native["msdzip_nll"] = np.where(visible, data["raw_scores"],
                                            np.nan)
    else:
        unavailable["msdzip_nll"] = entry.get(
            "reason", msd.get("reason", "condition_not_saved"))
    scores = _comparison_scores(native)
    variants = [name for name in _FUSIONS if name in scores]
    common = visible.copy()
    for score in scores.values():
        common &= np.isfinite(score)
    if condition == "shift_0":
        clean.update(scores)
    metrics, evaluation, paired = _compression_metrics(
        scores, common, masks, clean)
    arrays = dict(masks, visible=visible, counts=counts, common=common,
                  evaluation=evaluation, b11_native=b11, b11_support=method,
                  **native)
    arrays.update({k: scores[k] for k in variants})
    date = store.record["started_utc"][:10]
    name = f"maps/{date}-{grid}.npz"
    path = store.out / name
    checksum = atomic_npz(path, arrays)
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != set(arrays) or any(
                saved[k].dtype != v.dtype
                or not np.array_equal(saved[k], v, equal_nan=True)
                for k, v in arrays.items()):
            raise ValueError(f"Wrong saved compression map: {path}")
    store.condition_hashes[name] = checksum
    row.update(
        artifact_path=name, artifact_sha256=checksum, variants=variants,
        comparison="full_five" if len(variants) == 5 else "reduced",
        unavailable=unavailable, metrics=metrics,
        geometric_pixels=int(masks["support"].sum()),
        occluded_pixels=int(masks["synthetic_occlusion"].sum()),
        visible_pixels=int(visible.sum()),
        covered_pixels=int((counts > 0).sum()),
        common_pixels=int(common.sum()),
        evaluation_pixels=int(evaluation.sum()),
        coverage=float(common.mean()), paired_clean_pixels=paired,
        c25a={k: dict(count=len(v), mean_delta_bytes=float(np.mean(v))
                      if v else None) for k, v in deltas.items()})
    return row


def _run_compression(store, fp, contract, _x1):
    from facade_change.methods.compression import window_codecs

    batch, plans, units = _read_compression_batch(store, fp)
    msd = _saved_msdzip(contract["config"]["msdzip_run"], batch, plans, fp)
    specs, codecs = window_codecs()
    contract.update(producer=batch, codecs=specs, msdzip=msd,
                    comparison=_compression_protocol())
    store.contract(contract)
    _bind_condition_json(store, "experiment_contract.json", contract)
    fp.verify()
    date = store.record["started_utc"][:10]
    table = _WindowTable(store.out / f"{date}-windows.jsonl")
    rows = []
    with table.path.open("xb") as stream:
        for pair, plan in zip(batch["pairs"], plans):
            early = plan["reference"]
            with _compression_npz(early["path"], early["sha256"]) as raw:
                reference = raw["reference"]
            clean = {}
            for condition in batch["config"]["conditions"]:
                group = plan["conditions"][condition]
                source = units[group["units"]["rgb_diff"]]
                case = dict(pair, origin=source["origin"])
                rows.append(_compression_condition(
                    store, case, condition, reference, group, units, msd,
                    clean, specs, codecs, partial(table.write, stream)))
    store.condition_hashes[table.path.name] = table.digest.hexdigest()
    _write_matrix_csv(store, rows)
    missing = {k: v["reason"] for k, v in specs.items() if not v["available"]}
    full = sum(r["comparison"] == "full_five" for r in rows)
    windows = table.stats
    comparisons = dict(
        c25="incomplete" if missing or windows["empty"] else "completed",
        c25a=("unavailable" if not windows["eligible"] else
              "incomplete" if missing else "completed"),
        five_variants="completed" if full == len(rows) else "unavailable",
        full_groups=full, reduced_groups=len(rows) - full, unavailable=missing)
    return dict(scope="frozen_cd010", comparisons=comparisons, codecs=specs,
                msdzip=msd, windows=windows, per_pair=rows,
                by_condition=_comparison_groups(rows),
                threshold_reason="no_authorised_frozen_threshold")


def score_compression(out_path, *, batch_run, msdzip_run=None):
    """Read completed CD-010 artifacts without opening model weights."""
    out = Path(out_path).expanduser().resolve()
    marker = Path(batch_run).expanduser().resolve()
    if marker.name != "run.json" or not marker.is_file():
        raise ValueError(f"Expected the CD-010 run.json file: {marker}")
    # Keep output creation outside every generation, including borrowers.
    seen = set()
    current = marker.parent
    while current not in seen:
        seen.add(current)
        _separate_batch_output(out, current)
        summary = current / "summary.json"
        if not summary.is_file():
            break
        link = read_json(summary).get("resume_from")
        if not isinstance(link, dict) or not isinstance(link.get("path"), str):
            break
        current = Path(link["path"]).resolve()
    if msdzip_run is not None:
        optional = Path(msdzip_run).expanduser().resolve()
        if optional.is_file():
            _separate_batch_output(out, optional.parent)
        msdzip_run = str(optional)
    config = dict(task="CD-011", mode="local", device="cpu",
                  batch_run=str(marker), msdzip_run=msdzip_run,
                  all_conditions=True)
    return _cpu_run(out, config, _COMPRESSION_KIND, _run_compression)
