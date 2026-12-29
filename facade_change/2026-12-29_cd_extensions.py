"""Offline paths for the aligned CD baselines. Only --setup-extensions can fetch assets."""
from __future__ import annotations

import importlib
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

from tqdm import tqdm

from .io import read_json, sha256, write_json
from .methods.dinov2 import _source_provenance

SOURCES = {
    "dinov2": ("facebookresearch/dinov2", "7764ea0f912e53c92e82eb78a2a1631e92725fc8"),
    "dinomaly2_b": ("guojiajeremy/Dinomaly2", "d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17"),
    "gescf": ("AutoCompSysLab/towards-generalizable-scene-change-detection",
              "98e5987fae51327197d5c292448487ec1b21e1ca"),
}
WEIGHTS = {
    "dinov2": ("dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth", "d2"),
    "dinomaly2_b": ("dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth", None),
    "gescf": ("segment_anything/sam_vit_h_4b8939.pth", "vit-h"),
}
FITTED = {"dinomaly2_b": "2026-12-29-best.pt", "anomalydino_train": "2026-12-29-bank.pt"}
SMOKE = "2026-12-29-smoke-extensions"
FIT = "facade_change.2026-12-29_anomaly_fit"


def _checkout(name, cache):
    repo, commit = SOURCES[name]
    folder = cache / f"{name}-{commit[:12]}"
    if not folder.exists():
        print(f"{repo} · {commit}", flush=True)
        with tempfile.TemporaryDirectory(dir=cache) as temporary:
            tmp = Path(temporary) / "source"
            subprocess.run(["git", "init", "-q", tmp], check=True)
            git = ["git", "-C", tmp]
            subprocess.run([*git, "fetch", "--depth=1", f"https://github.com/{repo}.git", commit], check=True)
            subprocess.run([*git, "checkout", "-q", "--detach", commit], check=True)
            tmp.rename(folder)
    git = ["git", "-C", str(folder)]
    if (subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != commit
            or subprocess.check_output([*git, "status", "--porcelain"], text=True).strip()):
        raise ValueError(f"Изменилась ревизия или локальные исходники · {folder}")
    return folder


def _download(relative, path):
    url = "https://dl.fbaipublicfiles.com/" + relative
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with urllib.request.urlopen(url, timeout=120) as stream, staged.open("wb") as out:
            size = int(stream.headers.get("Content-Length", 0))
            with tqdm(desc=path.name, total=size or None, unit="B", unit_scale=True) as bar:
                while chunk := stream.read(1024 * 1024):
                    out.write(chunk)
                    bar.update(len(chunk))
        if (size and staged.stat().st_size != size) or not zipfile.is_zipfile(staged):
            raise ValueError(f"Неполный файл весов · {url}")
        with zipfile.ZipFile(staged) as archive:
            if not any(n.endswith("/data.pkl") for n in archive.namelist()) or archive.testzip():
                raise ValueError(f"Ошибка архива · {url}")
        staged.rename(path)


def index_path(data):
    return data / "configs/2026-12-29-cd-extensions.local.json"


def setup(cd, sources):
    configured, defaults, offline, data = sources
    parent = cd.DRIVE if Path("/mnt/d").is_mount() or cd.DRIVE.is_dir() else data / "models"
    cache = parent / "2026-12-29-cd"
    cache.mkdir(parents=True, exist_ok=True)
    index = {}
    for name, (relative, key) in WEIGHTS.items():
        local = [options.get(name, {}) for options in (configured, defaults)]
        files = [opt.get("checkpoint_path") for opt in local]
        if name == "gescf":
            files += [configured.get("anychange", {}).get("checkpoint_path"),
                      configured.get("geoscd", {}).get("sam_checkpoint")]
        filename = Path(relative).name
        files.append(cache / filename)
        try:
            path = Path(cd.checkpoint(data, filename, files, offline, key))
        except FileNotFoundError:
            path = cache / filename
            _download(relative, path)
        folder = None
        if name == "dinov2":
            dirs = [Path(opt["source_root"]) for opt in local if opt.get("source_root")]
            for root in [*dirs, data / "models/dinov2/source", cd.REPO / "models/dinov2/source"]:
                hub = root / "hubconf.py"
                if hub.is_file() and "dinov2_vitb14_reg" in hub.read_text(encoding="utf-8"):
                    folder = root
                    break
        folder = folder or _checkout(name, cache)
        index[name] = dict(source_root=str(folder.resolve()), checkpoint_path=str(path.resolve()),
                           checkpoint_sha256=sha256(path), code=_source_provenance(folder))
        print(f"{name} · {path} · {index[name]['checkpoint_sha256']}", flush=True)
    target = index_path(data)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, index)
    print("Индекс моделей", target)


def options(data, method):
    path = index_path(data)
    if not path.is_file():
        raise FileNotFoundError("Сначала выполните workflow benchmark cd-all --setup-extensions")
    index = read_json(path)
    name = "dinov2" if method.startswith("anomalydino") else method
    result = dict(index[name])
    if name == "dinomaly2_b":
        result.update(dino_root=index["dinov2"]["source_root"], encoder_code=index["dinov2"]["code"])
    return result


def verify(options):
    if (sha256(options["checkpoint_path"]) != options["checkpoint_sha256"]
            or _source_provenance(options["source_root"]) != options["code"]
            or ("dino_root" in options and _source_provenance(options["dino_root"]) != options["encoder_code"])):
        raise ValueError("Исходники или веса изменились после --setup-extensions")


def python(cd, name):
    dependencies = "import torch, torchvision, tqdm, cv2, numpy, PIL, pycocotools.mask, facade_change.crop_benchmark"
    if name == "gescf":
        dependencies += ", scipy.stats, einops, skimage.measure, matplotlib.pyplot"
    return cd.choose_python([*cd.workers(), sys.executable],
                            dependencies + "; assert torch.cuda.is_available(), 'CUDA недоступна'")


def fit(cd, source, out, name, smoke, no_training):
    folder = out / "training" / name
    module = importlib.import_module(FIT)
    config = module.request(source, name, smoke)
    record = folder / "run.json"
    if not record.exists() or read_json(record)["status"] != "completed":
        if no_training and name == "dinomaly2_b":
            raise ValueError("Для --no-training сначала обучите dinomaly2_b через cd-all --full")
        command = [python(cd, name), "-s", "-B", "-u", "-m", FIT, str(source), str(folder), name]
        subprocess.run([*command, *(["--smoke"] if smoke else [])], cwd=cd.REPO, check=True)
    run = read_json(record)
    if run["status"] != "completed" or run["config"] != config:
        raise ValueError(f"Другие входные данные или параметры обучения · {folder}")
    if sha256(folder / FITTED[name]) != run["artifact_sha256"][FITTED[name]]:
        raise ValueError(f"Повреждены веса · {folder}")
    return run["summary"]


def inference(data, out, method):
    opts = options(data, method)
    if method in FITTED:
        folder = out / "training" / method
        record = read_json(folder / "run.json")
        expected_smoke = out.resolve() != (data / "pipeline_full/cd").resolve()
        expected = importlib.import_module(FIT).request(data / "pipeline_full", method, expected_smoke)
        if record["status"] != "completed" or record["config"] != expected:
            raise ValueError(f"Нужна завершённая подготовка · {folder}")
        opts.update(head_checkpoint=str(folder / FITTED[method]),
                    head_sha256=record["artifact_sha256"][FITTED[method]], training_run=str(folder))
    return opts
