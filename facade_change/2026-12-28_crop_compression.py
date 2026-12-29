"""Use the CD-011 window measurements and fixed fusions on native crop pairs."""
from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np

from scripts.real_eval.robustness_run import _FUSIONS, _comparison_scores, _window_grid

from .alignment_session import artifact
from .history_features import digest
from .io import read_json
from .methods.compression import C25_SIZE, compression_maps, window_codecs


BLOCK_VERSION = importlib.import_module(".methods.2026-12-28_msdzip_blocks", __package__).VERSION
CODECS = ("openzl_joint", "openzl_separate")
COMPONENTS = {"b11": "dinov2", "msdzip_nll": "msdzip_abs", "openzl_separate": "openzl_separate"}
FUSIONS = {name: tuple(COMPONENTS[key] for key in _FUSIONS[name])
           for name in ("b11_openzl", "b11_msdzip_openzl")}
METHODS = (*CODECS, *FUSIONS)  # CPU codecs and fixed fusions only
LEARNED = "dinov2_learned"
FUSIONS[LEARNED] = ("dinov2",)


class OpenZLScorer:
    def __init__(self, method):
        specs, codecs = window_codecs()
        if method not in codecs:
            raise RuntimeError(f"{method} needs openzl==0.3.0: {specs[method]['reason']}")
        self.method = method
        self.specs, self.codecs = {method: specs[method]}, {method: codecs[method]}
        self.grid = dict(size=C25_SIZE, stride=16, padding="bottom_right_zero")
        self.metadata = dict(method=method, output_kind="score", device="cpu", codec=specs[method],
                             representation="abs", settings=self.grid, score_formula="1-exp(-mean_bpb/8)")

    def __call__(self, reference, source, support):
        masks = dict(support=support, synthetic_occlusion=np.zeros_like(support), evaluable=support)
        grid = _window_grid("crop", "clean", None, masks, self.grid)
        maps, _ = compression_maps(reference, source, support, grid["windows"], self.specs, self.codecs)
        self.raw_scores = maps[self.method]
        return _comparison_scores(maps)[self.method]


class CachedFusion:
    """Join verified source archives by method, branch and crop ID. Never read predictions or labels."""

    def __init__(self, method, root, data, out):
        self.method = method
        self.sources = {}
        self.fp = data.fp
        hashes = {}
        keys = ("b11",) if method == LEARNED else _FUSIONS[method]
        self.metadata = dict(method=method, output_kind="score", device="cpu",
                             settings=dict(inputs=list(keys), run_sha256=hashes,
                                           reduction="equal mean of CD-011 scores"))
        for key in keys:
            parent = COMPONENTS[key]
            folder = (Path(root).expanduser() / parent).resolve()
            if folder == out or out in folder.parents or folder in out.parents:
                raise ValueError("Fusion output must be separate from component runs")
            hashes[parent] = self.fp.add(folder / "run.json")
            run = read_json(folder / "run.json")
            if (run.get("kind") != data.kind or run.get("status") != "completed"
                    or run["config"]["methods"] != [parent]):
                raise ValueError(f"Expected a completed crop run for {parent}")
            inputs = read_json(artifact(folder, run, "verified_inputs.json", self.fp.files))
            selection = read_json(artifact(folder, run, "selection.json", self.fp.files))
            if (selection != data.selection or
                    any(inputs.get(str(p)) != self.fp.files[str(p)]
                        for p in (data.root / "run.json", data.target_root / "run.json"))):
                raise ValueError(f"Different crop selection, geometry or targets for {parent}")
            if parent == "msdzip_abs":
                contract = read_json(artifact(folder, run, f"method_contracts/{parent}.json", self.fp.files))
                self.metadata["settings"]["msdzip_protocol"] = contract.get("protocol", {}).get("id", "rows")
                if "evaluation_split_audit" in contract:
                    self.metadata["evaluation_split_audit"] = contract["evaluation_split_audit"]
            self.sources[key] = (folder, run)

    def archive(self, key, case):
        folder, run = self.sources[key]
        identity = [COMPONENTS[key], case["branch"], case["case_id"]]
        uid = digest(identity)
        unit = read_json(artifact(folder, run, f"units/{uid}.json", self.fp.files))
        name = f"maps/{uid}.npz"
        if (unit["unit_id"] != uid or [unit["method"], unit["branch"], unit["case_id"]] != identity
                or unit["artifact_path"] != name or unit["artifact_sha256"] != run["artifact_sha256"][name]):
            raise ValueError(f"Mismatched component map for {identity}")
        return artifact(folder, run, name, self.fp.files)

    def score_case(self, case, support):
        native = {}
        for key in self.sources:
            with np.load(self.archive(key, case), allow_pickle=False) as archive:
                value = archive["scores" if key == "b11" else "raw_scores"]
            if (value.shape != support.shape or value.dtype != np.float32
                    or not np.isfinite(value[support]).all() or not np.isnan(value[~support]).all()
                    or np.any(value[support] < 0) or (key == "b11" and np.any(value[support] > 1))):
                raise ValueError(f"Invalid component scores or support for {case['case_id']}")
            native[key] = value
        return _comparison_scores(native)[self.method]
