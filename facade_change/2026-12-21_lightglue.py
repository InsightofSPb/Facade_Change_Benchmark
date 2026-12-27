"""Local-only SuperPoint + LightGlue for explicit registration comparisons."""
from __future__ import annotations

import hashlib
import importlib.util
import io
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

from .alignment import MatcherUnavailable, Matches, valid_locations
from .io import sha256, strict_json_decoder


REVISION = "5a650c444718caffc2669dc0094cde908f42dd73"
ARXIV_MATCHER_SHA256 = "6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a"
# Check installed code before invoking either constructor. Upstream reports
# version 0.0 across revisions, which alone cannot identify the adapter API.
SOURCES = {
    "__init__.py": "cf4322abb908f69282198931fb23c09a1ef1101b066d57842402e6436a92eaa3",
    # The package initializer imports these four additional modules eagerly.
    "aliked.py": "bf579653b2d1b5b4d0c88cefd87113b4ea8ce1ad094fa07e2db41c9bc47b178e",
    "disk.py": "90940a3f8b22d9b63c48a559fb664b0e211f0f1d0d290e67e7b340096a9d0826",
    "dog_hardnet.py": "912694f65277380b7ba9cc633af00a0a0114aa9dfb4a18b98dcbc0ebca4c4b7b",
    "sift.py": "df01ab3252fa6296afaf6a773381f14951600c180ce2ef2c6318668515ce3c0b",
    "superpoint.py": "9842cbe5db75c6398950723df410d0223448cecc0d56baa13cf4de327498f733",
    "lightglue.py": "dcb75b9cad1985c5e7a537c512d4318d47fbcc99df75b39a513de60e027c039f",
    "utils.py": "82c7336f56853e26bd0a7cf69e1706f32910d9ac53a059e19820e0a8a7ccaa8a",
}
THRESHOLD = .1


def _local_files(config_path):
    if not config_path:
        raise FileNotFoundError("Supply --lightglue-config with both reviewed files")
    path = Path(config_path).expanduser().resolve()
    raw = path.read_bytes()
    config = strict_json_decoder().decode(raw.decode("utf-8"))
    if (not isinstance(config, dict) or set(config) != {"revision", "detector", "matcher"}
            or config["revision"] != REVISION):
        raise ValueError(f"Expected revision {REVISION} and detector/matcher pins")
    payloads = {}
    for name in ("detector", "matcher"):
        entry = config[name]
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
            raise ValueError(f"Missing reviewed {name} path or SHA-256")
        file = Path(entry["path"]).expanduser()
        if not file.is_absolute() or not file.is_file():
            raise FileNotFoundError(f"Expected absolute local {name} file: {file}")
        # Deserialize these very bytes. No second open, cache lookup or pickle fallback.
        payloads[name] = file.read_bytes()
        if hashlib.sha256(payloads[name]).hexdigest() != entry["sha256"]:
            raise ValueError(f"{name} checkpoint SHA-256 mismatch")
    return payloads, {**config, "config_sha256": hashlib.sha256(raw).hexdigest()}


def verify_sources(package):
    for name, digest in SOURCES.items():
        if sha256(package / name) != digest:
            raise ValueError(f"Unsupported LightGlue source {package / name}, require {REVISION}")


def _classes():
    spec = importlib.util.find_spec("lightglue")
    if spec is None or not spec.origin or Path(spec.origin).name != "__init__.py":
        raise ImportError("Install the reviewed optional LightGlue package")
    verify_sources(Path(spec.origin).parent)
    from lightglue.lightglue import LightGlue
    from lightglue.superpoint import SuperPoint
    return SuperPoint, LightGlue


def _detector(cls, state):
    # This revision exposes no weights=None on SuperPoint. Bind only this
    # constructor's torch.hub lookup to the checked state. Neither the original
    # function globals nor torch.hub are ever assigned to, even temporarily.
    init = cls.__init__
    hub = SimpleNamespace(load_state_dict_from_url=lambda url: state)
    scope = dict(init.__globals__, torch=SimpleNamespace(hub=hub))
    local_init = FunctionType(init.__code__, scope, closure=init.__closure__)
    detector = cls.__new__(cls)
    local_init(detector, origin="center", max_num_keypoints=2048)
    return detector


def _matcher(cls, state):
    # Both URL and package-local loading branches are disabled.
    model = cls(features=None, weights=None, flash=False, filter_threshold=THRESHOLD)
    renamed = {}
    for key, value in state.items():
        # v0.1_arxiv stores self_attn.i.* and cross_attn.i.*.
        parts = key.split(".", 2)
        if len(parts) == 3 and parts[0] in ("self_attn", "cross_attn"):
            key = f"transformers.{parts[1]}.{parts[0]}.{parts[2]}"
        if key in renamed:
            raise ValueError("Duplicate LightGlue parameter after key normalization")
        renamed[key] = value
    # Older releases predate this deterministic, non-learned buffer.
    renamed.setdefault("confidence_thresholds", model.confidence_thresholds)
    model.load_state_dict(renamed, strict=True)
    return model


def _load_components(torch, config_path, device):
    payloads, metadata = _local_files(config_path)
    if device != "cpu":
        if not device.startswith("cuda") or not torch.cuda.is_available():
            raise MatcherUnavailable(f"Unavailable LightGlue device {device}")
        if device == "cuda":
            device = f"cuda:{torch.cuda.current_device()}"
        free, total = torch.cuda.mem_get_info(device)
        metadata.update(cuda_memory_before_model_bytes={"free": free, "total": total},
                        cuda_device_name=torch.cuda.get_device_name(device))
    # Upstream sets these backend flags on import and Attention construction.
    cudnn = torch.backends.cudnn
    cuda = torch.backends.cuda
    deterministic, flash = cudnn.deterministic, cuda.flash_sdp_enabled()
    try:
        sp, lg = _classes()
        states = {name: torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                  for name, raw in payloads.items()}
        for state in states.values():
            if not isinstance(state, dict) or not state or not all(
                    isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
                raise ValueError("Expected plain string-to-tensor state_dict")
        detector = _detector(sp, states["detector"])
        if metadata["matcher"]["sha256"] == ARXIV_MATCHER_SHA256:
            # The verified v0.1_arxiv artifact includes nine unused 1.0 tensors.
            # The pinned MatchAssignment has no r parameter or buffer.
            metadata["ignored_matcher_keys"] = [f"log_assignment.{i}.r" for i in range(9)]
            for key in metadata["ignored_matcher_keys"]:
                del states["matcher"][key]
        matcher = _matcher(lg, states["matcher"])
    finally:
        cudnn.deterministic = deterministic
        cuda.enable_flash_sdp(flash)
    metadata.update(id="superpoint_lightglue", source_sha256=SOURCES,
                    detector_config=vars(detector.conf), matcher_config=vars(matcher.conf),
                    device=device, torch_version=torch.__version__, resize=None,
                    checkpoint_load="local_weights_only_strict")
    return detector.eval().to(device), matcher.eval().to(device), metadata


class SuperPointLightGlue:
    def __init__(self, config_path, device="cpu"):
        import torch
        self.torch = torch
        self.detector, self.matcher, self.metadata = _load_components(
            torch, config_path, device)
        self.device = self.metadata["device"]

    def match(self, source_gray, reference_gray, source_support, reference_support):
        torch = self.torch
        features = {}
        with torch.inference_mode():
            for i, gray in enumerate((source_gray, reference_gray)):
                image = torch.from_numpy(gray).to(self.device).float()[None, None] / 255
                features[f"image{i}"] = self.detector.extract(image, resize=None)
            result = self.matcher(features)
        outputs = (features["image0"]["keypoints"], features["image1"]["keypoints"],
                   result["matches"][0], result["scores"][0])
        if any(str(t.device) != self.device for t in outputs):
            raise RuntimeError(f"SuperPoint or LightGlue returned matches outside {self.device}")
        # Compact, original (unpruned) indices. Unlike matches0 these have no -1.
        indices = result["matches"][0].detach().cpu().numpy()
        scores = result["scores"][0].detach().cpu().numpy()
        if (indices.shape != (len(scores), 2) or indices.dtype.kind not in "iu"
                or scores.ndim != 1 or not np.isfinite(scores).all()
                or np.any((scores < 0) | (scores > 1))):
            raise ValueError("Invalid LightGlue indices or confidence")
        points = []
        for i in (0, 1):
            xy = features[f"image{i}"]["keypoints"][0].detach().cpu().numpy()
            column = indices[:, i]
            if (xy.ndim != 2 or xy.shape[1] != 2 or np.any(column < 0)
                    or np.any(column >= len(xy)) or len(np.unique(column)) != len(column)):
                raise ValueError("Invalid or repeated LightGlue keypoint index")
            points.append(xy[column])
        source, reference = points
        keep = ((scores > THRESHOLD) & valid_locations(source, source_support)
                & valid_locations(reference, reference_support))
        return Matches(source[keep], reference[keep], {
            **self.metadata, "raw_matches": len(indices), "forward_device": str(outputs[-1].device),
            "confidence_threshold": THRESHOLD,
            "mean_kept_confidence": float(scores[keep].mean()) if keep.any() else None,
        })
