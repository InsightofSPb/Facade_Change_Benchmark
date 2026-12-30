"""Compatibility for the in-flight TRAIN/VAL queue. Never replace a recorded contract."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from .history_features import digest
from .io import read_json, sha256

PACKAGE = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def reviewed():
    return read_json(PACKAGE.parent / "configs/2026-12-30-cd-resume.json")


def compatible_code(old, new):
    """Only exact, reviewed source transitions. All unlisted files must match byte for byte."""
    if old == new:
        return True
    changes = {key for key in old.keys() | new.keys() if old.get(key) != new.get(key)}
    for version in ("de0afdd", "2de5560", "2c4b245"):
        if all(key in reviewed() and reviewed()[key][version] == old.get(key)
               and reviewed()[key]["current"] == new.get(key) for key in changes):
            return True
    return False


def same_worker(old, new):
    if old == new:
        return True
    a, b = old.get("worker_environment", {}), new.get("worker_environment", {})
    return bool(a and b) and dict(old, worker_environment=b) == new and same_runtime(a, b)


def same_runtime(old, new):
    if old == new:
        return True
    return ("source_sha256" in old and "source_sha256" in new
            and dict(old, source_sha256=new["source_sha256"]) == new
            and compatible_code(old["source_sha256"], new["source_sha256"]))


def bind(store, live, *, enabled):
    """Retain the original key namespace on a verified upgrade, including a second interruption."""
    path = store.out / "experiment_contract.json"
    saved = read_json(path) if enabled and path.is_file() else live
    if saved != live:
        # Reconstruct the expected prior contract using only the reviewed file hashes.
        expected = live.copy()
        if "sources" in live:
            paths = ("crop_benchmark.py", "methods/2026-12-29_anomaly.py")
            before = {p: saved["sources"]["facade_change/" + p] for p in paths}
            after = {p: live["sources"]["facade_change/" + p] for p in paths}
            if compatible_code(before, after):
                expected["sources"] = {**live["sources"], **{"facade_change/" + p: h for p, h in before.items()}}
                expected["inputs"] = {**live["inputs"], **{str(PACKAGE / p): h for p, h in before.items()}}
        elif same_runtime(saved["environment"], live["environment"]):
            expected["environment"] = saved["environment"]
            if "code" in live and compatible_code(saved["code"], live["code"]):
                expected["code"] = saved["code"]
            if "source" in live:
                file = "research/2026-11-04_history_benchmark_data.py"
                if compatible_code({file: saved["source"]}, {file: live["source"]}):
                    expected["source"] = saved["source"]
        if expected != saved:
            raise ValueError("Resume data, weights, source code or environment changed; use a new output directory")
        store.event("compatible_source_update", previous=digest(saved), current=digest(live),
                    sources=live["sources"] if "sources" in live else live["environment"]["source_sha256"])
        store.record["resumed_contract_sha256"] = digest(live)
    store.contract(saved)
    return saved


def history_sources(out, config, contract, methods_path):
    """Find committed work from sibling CD subsets. Never import metrics, state or thresholds."""
    if not methods_path or out.parent / "prepared" != Path(config["prepared"]):
        return []
    current = out.parent / "configs" / f"2026-12-28-{out.name}.local.json"
    if Path(methods_path).resolve() != current or not out.name.startswith("history"):
        return []
    inputs = contract["inputs"].copy()
    if inputs.pop(str(current), None) != sha256(current):
        return []
    sources = []
    for folder in sorted(out.parent.glob("history*")):
        if folder == out or folder.is_symlink() or not (folder / "experiment_contract.json").is_file():
            continue
        try:
            record = read_json(folder / "run.json")
            request = read_json(folder / "request.json")
            methods = request["methods"]
            if (record["kind"] != "canonical_history_benchmark" or request != record["config"]
                    or digest(request) != record["config_sha256"]
                    or folder.name not in ("history", "history-" + digest(methods)[:10])
                    or any(request[k] != config[k] for k in ("pilot", "prepared", "modes", "device", "trust_checkpoint"))):
                continue
            prior = read_json(folder / "experiment_contract.json")
            settings = out.parent / "configs" / f"2026-12-28-{folder.name}.local.json"
            if (prior["protocol"] != contract["protocol"] or prior["selection"] != contract["selection"]
                    or prior["inputs"] != {**inputs, str(settings): sha256(settings)}
                    or not same_runtime(prior["environment"], contract["environment"])
                    or not compatible_code(prior["code"], contract["code"])):
                continue
            sources.append((folder, request, prior["code"]))
        except (KeyError, OSError, TypeError, ValueError) as error:
            print(f"Пропускаю источник карт · {folder.name} · {error}", flush=True)
    return sources


def pair_sources(sources, method, settings, identity, options):
    for folder, request, code in sources:
        path = folder / "method_contracts" / (method + ".json")
        if (method not in request["methods"] or not path.is_file()
                or request["options"].get(method, {}) != options.get(method, {})):
            continue
        previous = read_json(path)
        if same_worker(previous, identity):
            yield folder, digest([code, method, settings, previous])
