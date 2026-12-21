"""Isolated semantic inference protocol: native uint8 RGB in, class maps out.

Only RNS imports the upstream model in preflight. Ordinary predict accepts RGB alone.
Only refine_boxes accepts predicted prompts. Evaluator arrays stay in the parent.
Only predict_rns accepts approved TRAIN images and single-label support maps.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from facade_change.methods.remote import _json_value
from scripts.real_eval.robustness_common import atomic_npz, digest, sha256
from scripts.real_eval.semantic_cache import hash_array


EXTRA_PREFIX = "extra__"
MAX_BOXES_PER_CLASS = 16


def validate_rgb(rgb):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1):
        raise ValueError("Semantic inference requires native uint8 H,W,3 RGB")
    return rgb


def validate_proposals(batch, rgb, vocabulary):
    """The two source contracts are mutually exclusive."""
    common = {"rgb_sha256", "confidence", "boxes"}
    if not isinstance(batch, dict):
        raise ValueError("Unexpected proposal fields")
    if set(batch) == common | {"lposs_sha256"}:
        hashes = ["lposs_sha256"]
    elif set(batch) == common | {"yoloe_sha256", "yoloe_cache_key", "vocabulary_sha256"}:
        if batch["vocabulary_sha256"] != digest(vocabulary):
            raise ValueError("Stale YOLOE vocabulary binding")
        hashes = ["yoloe_sha256", "yoloe_cache_key"]
    else:
        raise ValueError("Unexpected proposal fields")
    height, width = validate_rgb(rgb).shape[:2]
    if batch["rgb_sha256"] != hash_array(rgb):
        raise ValueError("Stale proposal RGB binding")
    for key in hashes:
        if not isinstance(batch[key], str) or not re.fullmatch("[0-9a-f]{64}", batch[key]):
            raise ValueError(f"Invalid parent hash: {key}")
    threshold = batch["confidence"]
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("Invalid refinement confidence")
    if not isinstance(batch["boxes"], list):
        raise ValueError("Expected a list of proposals")
    counts = [0] * len(vocabulary)
    for box in batch["boxes"]:
        if not isinstance(box, dict) or set(box) != {"channel", "name", "xyxy"}:
            raise ValueError("Unexpected box fields")
        channel = box["channel"]
        if (type(channel) is not int or not 0 <= channel < len(counts)
                or box["name"] != vocabulary[channel]["name"]):
            raise ValueError("Box class differs from the frozen vocabulary")
        counts[channel] += 1
        if counts[channel] > MAX_BOXES_PER_CLASS:
            raise ValueError("Too many boxes for one class")
        coords = box["xyxy"]
        if (not isinstance(coords, list) or len(coords) != 4
                or any(type(value) is not int for value in coords)):
            raise ValueError("Expected four integer XYXY coordinates")
        x0, y0, x1, y1 = coords
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("Empty or out-of-bounds native box")


def validate_prediction(result, shape):
    if not isinstance(result, dict):
        raise ValueError("Semantic adapter must return a dictionary")
    names = result.get("class_names")
    if (not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(names) != len(set(names))):
        raise ValueError("Semantic output needs distinct nonempty class_names")
    if not isinstance(result.get("score_kind"), str) or not result["score_kind"]:
        raise ValueError("Semantic output needs an explicit score_kind")
    scores = result.get("scores")
    if (not isinstance(scores, np.ndarray) or scores.dtype != np.float32
            or scores.shape != (len(names), *shape)
            or not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1)):
        raise ValueError("Semantic scores must be finite native-grid float32 C,H,W in [0,1]")
    extras = result.get("extra_arrays", {})
    if not isinstance(extras, dict):
        raise ValueError("Semantic extra_arrays must be a dictionary")
    for name, value in extras.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise ValueError("Invalid semantic extra array name")
        if (not isinstance(value, np.ndarray) or value.dtype.kind not in "biufc"
                or value.dtype.hasobject or not np.isfinite(value).all()):
            raise ValueError(f"Semantic extra array {name} must be finite numeric/boolean, no pickle")
    return result


def _make_segmenter(config, vocabulary):
    if config.get("kind") == "rns":
        module = importlib.import_module(".2026-12-21_rns_worker", __package__)
        return module.Segmenter(config, vocabulary)
    from scripts.real_eval.semantic_adapters import make_segmenter
    return make_segmenter(config, vocabulary)


def _synchronize():
    # Do not import Torch or initialize CUDA in a CPU-only worker.
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.synchronize()


def _environment():
    packages = {}
    for name in ("numpy", "Pillow", "torch", "torchvision", "sam3", "mmcv", "mmcv-full",
                 "mmsegmentation", "open-clip-torch", "timm", "omegaconf", "hydra-core",
                 "scipy", "cupy", "cupy-cuda11x", "cupy-cuda12x", "faiss-cpu", "faiss-gpu"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "executable": sys.executable,
            "packages": packages, "worker_source_sha256": sha256(__file__)}


def preflight_once(requests, responses):
    """Resolve assets in this interpreter. Only RNS imports the pinned model here."""
    from scripts.real_eval.semantic_adapters import preflight
    config = json.load(requests)
    if not isinstance(config, dict):
        raise ValueError("Preflight config must be a JSON object")
    if config.get("kind") == "rns":
        module = importlib.import_module(".2026-12-21_rns_worker", __package__)
        result = module.preflight(config)
    else:
        result = preflight(config)
    if result["config"].get("kind") == "sam3" and not result.get("sources", {}).get("sam3"):
        result["ok"] = False
        result["errors"].append("SAM3 source package unavailable in selected worker environment")
    result["environment"] = _environment()
    responses.write(json.dumps(result, default=_json_value, allow_nan=False) + "\n")
    responses.flush()


def serve(requests, responses):
    """Serve explicit streams; tests patch only the adapter factory."""
    segmenter, worker_environment, init_seconds = None, None, None
    try:
        for line in requests:
            request_id, operation, close = None, None, False
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError("Worker request must be an object")
                request_id = request.get("id")
                operation = request.get("operation")
                if operation == "init":
                    if set(request) != {"id", "operation", "config", "vocabulary"}:
                        raise ValueError("Unexpected semantic init fields")
                    if segmenter is not None:
                        raise ValueError("Worker already initialized; close before changing model")
                    started = time.perf_counter()
                    config, vocabulary = request["config"], request["vocabulary"]
                    segmenter = _make_segmenter(config, vocabulary)
                    _synchronize()
                    init_seconds = time.perf_counter() - started
                    worker_environment = _environment()
                    payload = {"metadata": {**segmenter.metadata,
                                            "worker_environment": worker_environment,
                                            "init_seconds": init_seconds}}
                elif operation in ("predict", "refine_boxes", "detect_boxes", "encode_visual",
                                   "detect_visual", "predict_rns"):
                    fields = {"id", "operation", "input_path", "output_path"}
                    if operation == "detect_visual":
                        fields.add("channels")
                    if operation == "refine_boxes":
                        if set(request) != fields | {"proposals"}:
                            raise ValueError("Unexpected refine_boxes fields")
                    elif set(request) != fields:
                        raise ValueError("Predict accepts only RGB archive paths")
                    if segmenter is None:
                        raise ValueError("Worker is not initialized")
                    if (operation == "predict_rns") != (config.get("kind") == "rns"):
                        raise ValueError("RNS requires its own TRAIN request")
                    detector = operation in ("detect_boxes", "encode_visual", "detect_visual")
                    if detector != (config.get("kind") == "yoloe"):
                        raise ValueError("Only a YOLOE worker can serve detector requests")
                    extra = {"encode_visual": "mask", "detect_visual": "embeddings"}.get(operation)
                    if detector and bool(extra) != bool(config.get("s1_visual")):
                        raise ValueError("YOLOE worker condition differs from request")
                    with np.load(request["input_path"], allow_pickle=False) as archive:
                        expected = ["rgb", extra] if extra else ["rgb"]
                        if operation == "predict_rns":
                            for i in range(len(config["support"])):
                                expected.extend([f"train_{i}", f"map_{i}"])
                        if archive.files != expected:
                            raise ValueError("Semantic input archive must contain only rgb")
                        rgb = validate_rgb(archive["rgb"].copy())
                        auxiliary = archive[extra] if extra else None
                    if operation == "refine_boxes":
                        if config.get("kind") != "sam3":
                            raise ValueError("Only SAM3 accepts predicted boxes")
                        batch = request["proposals"]
                        validate_proposals(batch, rgb, vocabulary)
                        if not callable(getattr(segmenter, "refine_boxes", None)):
                            raise NotImplementedError("SAM3 worker lacks geometric prompt support")
                    _synchronize()
                    memory = None
                    if config.get("s1_measure") and config["device"].startswith("cuda"):
                        torch = sys.modules.get("torch")
                        if torch is not None and torch.cuda.is_initialized():
                            memory = torch.cuda
                            memory.reset_peak_memory_stats(config["device"])
                    started = time.perf_counter()
                    if operation == "encode_visual":
                        arrays, details = segmenter.encode_visual(rgb, auxiliary)
                    elif operation == "detect_visual":
                        arrays, details = segmenter.detect_visual(
                            rgb, auxiliary, request["channels"])
                    elif operation == "detect_boxes":
                        arrays, details = segmenter.detect_boxes(rgb)
                    elif operation == "predict_rns":
                        with np.load(request["input_path"], allow_pickle=False) as archive:
                            result = segmenter.predict_rns(rgb, archive)
                        details = result["metadata"]
                    else:
                        result = (segmenter.predict(rgb) if operation == "predict"
                                  else segmenter.refine_boxes(rgb, batch))
                        details = result.get("metadata", {})
                    _synchronize()
                    elapsed = time.perf_counter() - started
                    metadata = {**segmenter.metadata, **details,
                                "worker_environment": worker_environment,
                                "init_seconds": init_seconds}
                    if memory is not None:
                        peak = memory.max_memory_allocated(config["device"])
                        metadata["peak_memory_bytes"] = peak
                    payload = {"metadata": metadata, "elapsed_seconds": elapsed}
                    if operation in ("detect_boxes", "detect_visual"):
                        from scripts.real_eval.semantic_adapters import yoloe
                        yoloe.validate(arrays, metadata, rgb, vocabulary, request.get("channels"))
                    elif operation != "encode_visual":
                        validate_prediction(result, rgb.shape[:2])
                        arrays = {"scores": result["scores"],
                                  **{EXTRA_PREFIX + name: value
                                     for name, value in result.get("extra_arrays", {}).items()}}
                        if operation == "refine_boxes":
                            metadata["proposals_sha256"] = digest(batch)
                        if "softmax_scale" in result:
                            metadata["softmax_scale"] = result["softmax_scale"]
                        payload.update(class_names=result["class_names"],
                                       score_kind=result["score_kind"])
                        del result
                    atomic_npz(Path(request["output_path"]), arrays)
                    # Free potentially large text-instance arrays before the next box batch.
                    del arrays, rgb, auxiliary
                elif operation == "close":
                    if set(request) != {"id", "operation"}:
                        raise ValueError("Unexpected close fields")
                    if segmenter is not None:
                        segmenter.close()
                        segmenter = None
                    payload, close = {}, True
                else:
                    raise ValueError(f"Unknown worker operation: {operation}")
                encoded = json.dumps({"id": request_id, "ok": True, **payload},
                                     default=_json_value, allow_nan=False)
            except Exception as error:
                traceback.print_exc(file=sys.stderr)
                reason = f"{type(error).__name__}: {error}"
                if ((operation == "refine_boxes" and isinstance(error, NotImplementedError))
                        or (operation == "predict_rns" and isinstance(
                            error, getattr(segmenter, "MissingSupport", ())))):
                    encoded = json.dumps({"id": request_id, "ok": True, "blocked": reason})
                else:
                    encoded = json.dumps({"id": request_id, "ok": False, "error": reason})
            responses.write(encoded + "\n")
            responses.flush()
            if close:
                break
    finally:
        if segmenter is not None:
            segmenter.close()


def main():
    # Both Python prints and native model logs must stay off the JSON control pipe.
    control = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1, encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    try:
        if sys.argv[1:] == ["--preflight"]:
            preflight_once(sys.stdin, control)
        elif sys.argv[1:]:
            raise ValueError("Only --preflight is accepted by semantic worker")
        else:
            serve(sys.stdin, control)
    finally:
        control.close()


if __name__ == "__main__":
    main()
