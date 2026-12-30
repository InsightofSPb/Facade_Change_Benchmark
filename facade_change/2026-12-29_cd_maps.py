"""Isolated current-pipeline inference. Workers never calibrate or train."""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from tqdm import tqdm

from . import crop_benchmark as benchmark
from . import history_features as features
from .history_features import digest
from .io import read_json, sha256
from .methods.remote import RemotePool, RemoteScorer

cd = importlib.import_module(".2026-12-28_cd_all", __package__)
spatial = importlib.import_module(".research.2026-10-25_spatial_change", __package__)
Store = importlib.import_module(".2026-10-14_temporal_experiment", __package__).RunStore
read_unit = cd.canonical.read_unit


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def pair_model(name, folder, source, pool):
    adapter = benchmark.TRAINED_ADAPTERS.get(name, name)
    config = folder / "configs" / f"2026-12-28-{name}.local.json"
    options = read_json(config)["methods"][name] if name not in ("rgb_diff", "ssim") or config.exists() else {}
    options.update(device="cpu" if name in cd.CLASSICAL else cd.DEVICE)
    if name in cd.ALIGNED_METHODS:
        return benchmark.aligned_scorer(name, options)
    if name == "dinov2":
        options["export_layers"] = True
    if name in cd.compression.CODECS:
        return cd.compression.OpenZLScorer(name)
    if name.startswith("msdzip_"):
        options.pop("dataset_fingerprint", None)
        options["evaluation_split"] = read_json(source / "crops/split.json")
    if adapter not in {"semantic_dino", "geoscd"}:
        options.setdefault("trust_checkpoint", False)
    use_worker = adapter in benchmark.EXTERNAL_METHODS or (
        name.startswith("msdzip_") and bool(options.get("worker_python")))
    if adapter not in benchmark.EXTERNAL_METHODS:
        allowed = {"device", "trust_checkpoint", "checkpoint_path", "compression_tile_size",
                   "compression_stride", "zstd_level", "lzma_preset", "evaluation_split"}
        if name.startswith("msdzip_"):
            allowed.update(benchmark.MSDZIP_OPTIONS)
        if use_worker:
            allowed.update(("worker_python", "worker_timeout"))
        options = {k: v for k, v in options.items() if k in allowed}
    if use_worker:
        model = RemoteScorer(adapter, options, pool)
        model.activate()
        return model
    return benchmark.make_scorer(adapter, **options)


def pair_maps(model, name, job, inputs, cfg):
    a, b, support = (inputs[k] for k in ("first", "rgb", "geometry"))
    if name.startswith("anomalydino"):
        past = []
        if name == "anomalydino_history":
            for obs in cfg["past"][job["event_id"]]:
                past.append(dict(obs, support=benchmark._mask(obs["support"], support.shape)))
        values = model.score_aligned(a, b, support, dict(
            building_id=job["building"], images=job["images"], year=job["year"], past=past,
            reference_sha256=array_hash(a), source_sha256=array_hash(b)))
    else:
        values = model(a.copy(), b.copy(), support.copy())
    arrays = {name: np.asarray(values)}
    if name == "dinov2":
        arrays.update({k: model.auxiliary_arrays[k] for k in benchmark.LAYER_MAPS})
    if name == "dinomaly2_b":
        arrays.update(model.evidence)
    if name == "semantic_dino" and cfg["context"]:
        order = {c["id"]: i for i, c in enumerate(model.metadata["categories"])}
        endpoints = []
        for image, mask in ((a, inputs["early"]), (b, inputs["mask"])):
            model(image, image, mask)
            probs = model.auxiliary_arrays["probabilities_reference"]
            endpoints.append(probs[[order[c["id"]] for c in cfg["categories"]]].astype(np.float16))
        arrays["context"] = np.maximum(*endpoints)
    if name.startswith("anomalydino"):
        arrays.update(model.evidence)
    return arrays


def cached_pair(root, uid, inputs):
    if not uid:
        return None
    record, arrays = read_unit(root, uid)
    hashes = [array_hash(inputs[k]) for k in ("first", "rgb", "geometry")]
    if record["input_sha256"] != digest([record["signature"], inputs["first"].shape, hashes]):
        return None
    return arrays["scores"]


def intervention(item, condition):
    # Reorder contents, never timestamps. Deletion retains actual remaining years.
    n = len(item["years"])
    if condition == "reverse":
        indices = [*reversed(range(n - 2)), n - 2, n - 1]
    elif condition.startswith("drop_"):
        remove = int(condition.split("_")[1]) - 1
        indices = [i for i in range(n) if i != remove]
    elif condition == "last_two":
        indices = [n - 2, n - 1]
    else:
        return
    for key in ("features", "support", "available", "extra", "years"):
        if key != "years" or condition != "reverse":
            item[key] = item[key][indices]


class Spatial:
    def __init__(self, cfg, names):
        import torch
        shared, folder = Path(cfg["inputs"]), Path(cfg["shared"])
        self.data = spatial.data_module.SpatialData(cd.gate.feature_dir(shared), shared / "labels", (cfg["part"],))
        self.rows = {r["event_id"]: r for r in self.data.samples}
        self.models = {}
        root = folder / "spatial"
        bundle = read_json(root / "models.json")
        if bundle["identity"] != self.data.identity:
            raise ValueError("Spatial model and data identity mismatch")
        net = importlib.import_module(spatial.NETWORK)
        if bundle["networks_sha256"] != sha256(net.__file__):
            raise ValueError("Spatial network version differs from training")
        for record in bundle["models"]:
            key = record["name"]
            if key not in names:
                continue
            path = root / record["checkpoint"]
            if sha256(path) != record["checkpoint_sha256"]:
                raise ValueError(f"Spatial checkpoint changed · {path}")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            model = net.SpatialChangeModel(**record["spec"])
            model.load_state_dict(payload["model"])
            self.models[key] = model.to(cd.DEVICE).eval()
        if set(self.models) != set(names):
            raise ValueError("Нет готовых пространственных моделей · workflow train cd-history")
        self.encoder = None
        config = "configs/2026-12-28-dinov2.local.json"
        if any(j["condition"].startswith(("past_", "shift_", "shadow_", "occlusion_", "exposure_", "blur_", "jpeg_"))
               for j in cfg["jobs"]):
            settings = features.read_dino_config(folder / config if (folder / config).exists()
                                                 else Path(cfg["dev"]) / config)
            self.encoder = features.DinoEncoder(settings, cd.DEVICE, self.data.history.index["encoder"])
        self.cached = Path(cfg["spatial_cache"])

    def score(self, job, inputs):
        import torch
        row = self.rows[job["event_id"]]
        condition = job["condition"]
        item = self.data.load(row)
        intervention(item, condition)
        cached = {}
        if condition == "clean" and job["trial"] != "H0":
            for name in self.models:
                unit = read_unit(self.cached, "spatial-" + digest([name, row["event_id"]]))
                if unit:
                    meta, arr = unit
                    if (meta["event_id"] != row["event_id"] or meta["bbox_xywh"] != row["bbox_xywh"]
                            or not np.array_equal(item["target"], arr["target"])
                            or not np.array_equal(item["geometry"], arr["geometry"])):
                        raise ValueError("Spatial cache grid/labels differ")
                    cached[name] = arr["probabilities"]
        elif condition == "clean":
            for key in ("features", "support"):
                item[key][-1] = item[key][-2]
        elif "rgb" in inputs:
            position = -3 if job["trial"] == "past" else -1
            patch = self.encoder.encode([inputs["rgb"]], [inputs["mask"]], True)[0]
            item["features"][position] = patch["patch_tokens"].T.reshape(item["features"][position].shape)
            item["support"][position] = patch["patch_support"].reshape(item["support"][position].shape)
        arrays = dict(cached)
        with torch.inference_mode():
            for name, model in self.models.items():
                if name not in cached:
                    arrays[name] = model(**spatial.tensors(item, cd.DEVICE)).sigmoid()[0].cpu().numpy()
        return arrays, len(cached) == len(self.models)


def worker(path, name):
    cfg = read_json(path)
    if cfg["part"] not in cd.gate.parts():
        raise ValueError("Partition differs from cd-all")
    out = path.parent / name
    store = Store(out, dict(request=sha256(path), method=name), resume=out.exists())
    network = name not in cd.CLASSICAL
    model, pool = None, RemotePool()
    timings, loading, peak, hits, initial = [], 0., None, 0, 0
    try:
        if network:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("Нужна cuda:0")
            torch.cuda.set_device(cd.DEVICE)
            torch.cuda.reset_peak_memory_stats(cd.DEVICE)
        for job in tqdm(cfg["jobs"], desc=name, unit="пар"):
            uid = job["unit_id"]
            if store.read_unit(uid):
                initial += 1
                continue
            _, inputs = read_unit(path.parent / "inputs", uid)
            saved = None
            if name in cfg["reuse"]:
                info = cfg["reuse"][name]
                saved = cached_pair(Path(info["root"]), info["units"].get(uid), inputs)
            if saved is not None:
                store.save_unit(dict(unit_id=uid, cached=True), {name: saved})
                hits += 1
                continue
            if model is None:
                start = time.perf_counter()
                if name == "spatial":
                    model = Spatial(cfg, cfg["networks"])
                else:
                    model = pair_model(name, Path(cfg["dev"]), Path(cfg["source"]), pool)
                    contract = Path(cfg["dev"]) / "methods" / name / "method_contracts" / (name + ".json")
                    identity = benchmark._identity(model.metadata)
                    if name in benchmark.TRAINED_ADAPTERS:
                        identity.update(method=name, adapter=benchmark.TRAINED_ADAPTERS[name])
                    if name not in ("rgb_diff", "ssim") or contract.exists():
                        expected = read_json(contract)
                    else:
                        expected = identity
                    if not benchmark.recovery.same_worker(expected, json.loads(json.dumps(identity))):
                        raise ValueError(f"Отличаются настройки модели {name} от основного запуска")
                if network:
                    torch.cuda.synchronize()
                loading += time.perf_counter() - start
            start = time.perf_counter()
            if name == "spatial":
                arrays, reused = model.score(job, inputs)
            else:
                arrays = pair_maps(model, name, job, inputs, cfg)
                reused = False
            valid = inputs["geometry"]
            for key, scores in arrays.items():
                if key in {"neighbor_crop", "neighbor_patch", "patch_valid", "anomaly_signed"}:
                    continue
                if scores.shape[-2:] != valid.shape or not np.isfinite(scores[..., valid]).all():
                    raise ValueError(f"Grid or support mismatch · {key} · {uid}")
            if network:
                torch.cuda.synchronize()
                peak = max(peak or 0, torch.cuda.max_memory_allocated() / 2**30)
                remote = getattr(model, "metadata", {}).get("cuda_peak") or {}
                if isinstance(remote, dict):
                    peak = max(peak, (remote.get("allocated_bytes") or 0) / 2**30)
            elapsed = time.perf_counter() - start
            hits += int(reused)
            if not reused:
                timings.append(elapsed)
            meta = dict(unit_id=uid, cached=reused, seconds=None if reused else elapsed)
            if name.startswith("anomalydino"):
                meta["neighbor_origins"] = model.provenance
            store.save_unit(meta, arrays)
        store.finish("completed", calls=len(timings), hits=hits, resumed=initial, load_seconds=loading,
                     inference_seconds=sum(timings), peak_gib=peak)
    except BaseException as exc:
        store.finish("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        raise
    finally:
        pool.release()
        store.close()


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])
