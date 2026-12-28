"""Find the author RSCD files locally. Network access requires --setup-rscd."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from http.client import HTTPException
from pathlib import Path

from .io import read_json, sha256

UPSTREAM = "https://github.com/ChadLin9596/Robust-Scene-Change-Detection"
REVISION = "4c9bca71754f140f0af378fb88d5a71e308a8739"
HEADS = {"rscd_cmu": "CMU", "rscd_diff_cmu": "Diff-CMU", "rscd_pscd": "PSCD"}
MODEL = "src/robust_scene_change_detect/models/backbone_dinov2.py"
UTILS = "src/py_utils/utils_torch.py"


def _checkout(target):
    """Keep existing clones untouched, including clones missing the submodule."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix="2026-12-28-rscd-") as tmp:
        repo = Path(tmp) / target.name
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        for args in (["fetch", "--depth=1", UPSTREAM + ".git", REVISION],
                     ["checkout", "--detach", "-q", REVISION],
                     ["submodule", "update", "--init", "--recursive", "thirdparties/py_utils"]):
            subprocess.run(["git", "-C", str(repo), *args], check=True)
        if not (repo / MODEL).is_file() or not (repo / "thirdparties/py_utils" / UTILS).is_file():
            raise RuntimeError("Неполные исходники RSCD или py_utils")
        repo.rename(target)


def _download_head(target):
    url = f"{UPSTREAM}/releases/download/v0.0.0/{target.name}"
    target.parent.mkdir(parents=True, exist_ok=True)
    print("RSCD · загрузка", url, flush=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix="2026-12-28-rscd-") as tmp:
        staged = Path(tmp) / target.name
        with urllib.request.urlopen(url, timeout=90) as response, staged.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        # Reject error pages and truncated PyTorch archives before publishing to the cache.
        with zipfile.ZipFile(staged) as archive:
            if not any(n.endswith("/data.pkl") for n in archive.namelist()) or archive.testzip():
                raise ValueError(f"Повреждённый архив {target.name}")
        print("RSCD · SHA256", sha256(staged))
        os.link(staged, target)  # Atomic, never replace another process's weights.


def _legacy_options(data):
    """Only recover paths from previous local runs, never thresholds or trust settings."""
    paths = {}
    for saved in sorted((data / "runs").glob("*/run.json"), reverse=True):
        try:
            record = read_json(saved)
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict) or record.get("kind") != "hypothesis_benchmark":
            continue
        for name, options in record.get("config", {}).get("method_options", {}).items():
            if name not in HEADS or not isinstance(options, dict):
                continue
            for key in ("source_root", "py_utils_root", "checkpoint_path", "dino_root", "dino_checkpoint"):
                value = options.get(key)
                if isinstance(value, str) and Path(value).is_absolute() and Path(value).exists():
                    paths.setdefault(name, {}).setdefault(key, value)
    return paths


def prepare(sources, repo, prior, drive, checkpoint, *, setup=False, methods=HEADS):
    """Populate only RSCD paths and list every missing dependency in one pass."""
    configured, defaults, offline, data = sources
    legacy = _legacy_options(data)
    cached = Path.home() / ".cache/facade-change" / f"RSCD-{REVISION}"
    hub = Path.home() / ".cache/torch/hub"
    roots = [root / suffix for root in (data, repo, prior, drive, Path.home())
             for suffix in ("benchmark/sources", "sources", "third_party", "external", "models", "")]
    clones = [base / name for base in roots for name in ("rscd", "Robust-Scene-Change-Detection")]
    clones.extend((hub / "ChadLin9596_Robust-Scene-Change-Detection_master", cached))
    shared = [config.get(m, {}) for config in (configured, legacy) for m in HEADS]
    tried_checkout = False
    missing, shown = set(), set()

    def locate(test, candidates):
        return next((Path(p) for p in candidates if p and (Path(p) / test).is_file()), None)

    for name in methods:
        variant = HEADS[name]
        opt = configured.setdefault(name, {})
        choices = (opt, legacy.get(name, {}), defaults[name])
        src = locate(MODEL, [o.get("source_root") for o in (*choices, *shared)] + clones)
        utils = locate(UTILS, [opt.get("py_utils_root"), src and src / "thirdparties/py_utils",
                               *(o.get("py_utils_root") for o in (*choices[1:], *shared)),
                               *(base / "py_utils" for base in roots), cached / "thirdparties/py_utils"])
        if setup and (not src or not utils) and not tried_checkout:
            tried_checkout = True
            try:
                print("RSCD · получение исходников и py_utils", REVISION, flush=True)
                _checkout(cached)
                src, utils = cached, cached / "thirdparties/py_utils"
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                print("RSCD · ошибка Git", exc)
        dino = configured.get("dinov2", {})
        backbone = locate("hubconf.py", [opt.get("dino_root"), dino.get("source_root"),
                                        *(o.get("dino_root") for o in (*choices[1:], *shared)),
                                        *(base / "dinov2" for base in roots), hub / "facebookresearch_dinov2_main"])
        filename = f"dinov2.2CrossAttn.{variant}.pth"
        found = {"source_root": src, "py_utils_root": utils, "dino_root": backbone}
        for field, file, key in (("dino_checkpoint", "dinov2_vits14_pretrain.pth", "d2"),
                                 ("checkpoint_path", filename, variant.lower())):
            candidates = [o.get(field) for o in choices]
            if key == "d2":
                candidates.insert(1, dino.get("checkpoint_path"))
                candidates.extend(o.get(field) for o in shared)
            if src:
                candidates.extend([src / file, src / "checkpoints" / file])
            try:
                found[field] = checkpoint(data, file, candidates, offline, key)
            except FileNotFoundError:
                found[field] = None
                if setup and key != "d2":
                    target = data / "models" / file
                    try:
                        _download_head(target)
                        found[field] = target
                    except (OSError, ValueError, HTTPException, zipfile.BadZipFile) as exc:
                        print(f"RSCD · ошибка загрузки {file} · {exc}")
        for field, path in found.items():
            label = name if field == "checkpoint_path" else field
            if path:
                opt[field] = str(path)
            else:
                opt.pop(field, None)
                missing.add(name)
            if (label, path) not in shown:
                shown.add((label, path))
                absent = "не найден " + filename if label == name else "не найден"
                print("RSCD ·", label, "·", path or absent)
    return missing
