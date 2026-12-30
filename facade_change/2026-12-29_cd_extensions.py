"""Offline paths for the aligned CD baselines. Only --setup-extensions can fetch assets."""
from __future__ import annotations

from collections import Counter
import csv
from http.client import HTTPException
import importlib
from pathlib import Path
import socket
import ssl
import subprocess
import sys
import tempfile
from typing import NamedTuple
from urllib.error import URLError
import urllib.request
import zipfile

from tqdm import tqdm

from .io import read_json, sha256, write_json
from .methods.dinov2 import _source_provenance


class Weight(NamedTuple):
    relative: str
    offline_key: str | None
    size: int
    sha256: str


SOURCES = {
    "dinov2": ("facebookresearch/dinov2", "7764ea0f912e53c92e82eb78a2a1631e92725fc8"),
    "dinomaly2_b": ("guojiajeremy/Dinomaly2", "d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17"),
    "gescf": ("AutoCompSysLab/towards-generalizable-scene-change-detection",
              "98e5987fae51327197d5c292448487ec1b21e1ca"),
}
# The CDN and the public Meta bucket serve identical objects. Pins apply to downloads only.
DOWNLOAD_ROOTS = (
    "https://dl.fbaipublicfiles.com/",
    "https://s3.us-west-2.amazonaws.com/dl.fbaipublicfiles.com/",
)
WEIGHTS = {
    "dinov2": Weight(
        "dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth", "d2", 88_283_115,
        "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"),
    "dinomaly2_b": Weight(
        "dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth", None, 346_393_545,
        "73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71"),
    "gescf": Weight(
        "segment_anything/sam_vit_h_4b8939.pth", "vit-h", 2_564_550_879,
        "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e"),
}
FITTED = {"dinomaly2_b": "2026-12-29-best.pt", "anomalydino_train": "2026-12-29-bank.pt"}
SMOKE = "2026-12-29-smoke-extensions"
FIT = "facade_change.2026-12-29_anomaly_fit"
UNAVAILABLE = "2026-12-30-unavailable.csv"


class NoTrainReference(ValueError):
    """A valid query can have no independent, strictly earlier bank entry."""


def train_gaps(folder, record, summary, scored):
    """Only explicit TRAIN exclusions may fill a gap in the AnomalyDINO pair inventory."""
    from .alignment_session import artifact

    def saved(name):
        return artifact(folder, record, name, {})

    selection = read_json(saved("selection.json"))
    with saved(UNAVAILABLE).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    missing = {r["dataset_crop_id"] for r in rows}
    counts = Counter(scored.values())
    counts["train"] += len(missing)
    if (summary["methods"] != ["anomalydino_train"]
            or any(r["split"] != "train" or r["reason"] != "no_eligible_train_reference" for r in rows)
            or not missing or len(missing) != len(rows) or len(missing) != summary["unavailable_train_pairs"]
            or len(scored) != summary["case_method_evaluations"] or scored.keys() & missing
            or scored.keys() | missing != set(selection["pair_ids"])
            or dict(counts) != selection["selected_by_split"]
            or len(scored) + len(missing) != summary["selected_pair_count"]):
        raise ValueError(f"Неполный или противоречивый учёт пар AnomalyDINO TRAIN · {folder}")
    return missing


def checkout_source(name, cache, repo, commit):
    """Fetch one pinned source tree into a separate cache, or verify the local copy."""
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


def _transfer(url, part, size):
    offset = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url)
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with urllib.request.urlopen(request, timeout=15) as stream:
        if stream.status == 200:
            offset = 0  # A server ignoring Range sent the entire file. Never append it.
        elif stream.status != 206 or stream.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}":
            raise ValueError("Сервер вернул неверный диапазон байтов")
        if int(stream.headers.get("Content-Length", size - offset)) != size - offset:
            raise ValueError("Сервер вернул неверный размер весов")
        with part.open("ab" if offset else "wb") as out, tqdm(
                desc=part.stem, initial=offset, total=size, unit="B", unit_scale=True) as bar:
            received = offset
            while received < size:
                chunk = stream.read1(min(64 * 1024, size - received))
                if not chunk:
                    raise HTTPException(f"Получено {received} из {size} байт")
                out.write(chunk)
                bar.update(len(chunk))
                if received == offset:
                    bar.refresh()  # Show the first bytes even if the next read stalls.
                received += len(chunk)


def _download(weight, path):
    part = path.with_name(path.name + ".part")
    attempts = DOWNLOAD_ROOTS * 2
    for attempt, base in enumerate(attempts, 1):
        try:
            if not part.exists() or part.stat().st_size < weight.size:
                url = base + weight.relative
                print(f"Загрузка {attempt}/{len(attempts)} · {url}", flush=True)
                _transfer(url, part, weight.size)
            print(f"Проверка SHA-256 и архива · {path.name}", flush=True)
            if part.stat().st_size != weight.size or sha256(part) != weight.sha256:
                part.unlink()
                raise ValueError("Размер или SHA-256 весов не совпадает, загрузка с начала")
            break
        except (URLError, HTTPException, ConnectionError, TimeoutError, socket.timeout, ssl.SSLError, ValueError) as exc:
            print(f"{path.name} · {exc}", file=sys.stderr, flush=True)
            if attempt == len(attempts):
                raise RuntimeError(f"Не удалось скачать {path.name}. Повторите --setup-extensions.") from exc
    try:
        with zipfile.ZipFile(part) as archive:
            if not any(n.endswith("/data.pkl") for n in archive.namelist()) or archive.testzip():
                raise ValueError(f"Ошибка архива · {path.name}")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Ошибка архива · {path.name}") from exc
    part.rename(path)


def index_path(data):
    return data / "configs/2026-12-29-cd-extensions.local.json"


def setup(cd, sources):
    configured, defaults, offline, data = sources
    parent = cd.DRIVE if Path("/mnt/d").is_mount() or cd.DRIVE.is_dir() else data / "models"
    cache = parent / "2026-12-29-cd"
    cache.mkdir(parents=True, exist_ok=True)
    index = {}
    for name, weight in WEIGHTS.items():
        local = [options.get(name, {}) for options in (configured, defaults)]
        files = [opt.get("checkpoint_path") for opt in local]
        if name == "gescf":
            files += [configured.get("anychange", {}).get("checkpoint_path"),
                      configured.get("geoscd", {}).get("sam_checkpoint")]
        filename = Path(weight.relative).name
        files.append(cache / filename)
        try:
            path = Path(cd.checkpoint(data, filename, files, offline, weight.offline_key))
        except FileNotFoundError:
            path = cache / filename
            with cd.cache_lock(cache):
                if not path.is_file():
                    _download(weight, path)
        folder = None
        if name == "dinov2":
            dirs = [Path(opt["source_root"]) for opt in local if opt.get("source_root")]
            for root in [*dirs, data / "models/dinov2/source", cd.REPO / "models/dinov2/source"]:
                hub = root / "hubconf.py"
                if hub.is_file() and "dinov2_vitb14_reg" in hub.read_text(encoding="utf-8"):
                    folder = root
                    break
        folder = folder or checkout_source(name, cache, *SOURCES[name])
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


def same_fit(saved, expected):
    """The empty-reference check only affects inference, never the bank or reconstruction fit."""
    if saved == expected:
        return True
    recovery = importlib.import_module(".2026-12-30_cd_resume", __package__)
    source = "methods/2026-12-29_anomaly.py"
    return (expected["method"] in FITTED and "model_code" in saved
            and dict(saved, model_code=expected["model_code"]) == expected
            and recovery.compatible_code({source: saved["model_code"]}, {source: expected["model_code"]}))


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
    if run["status"] != "completed" or not same_fit(run["config"], config):
        raise ValueError(f"Другие входные данные или параметры обучения · {folder}")
    if sha256(folder / FITTED[name]) != run["artifact_sha256"][FITTED[name]]:
        raise ValueError(f"Повреждены веса · {folder}")
    return run["summary"]


def inference(data, out, method):
    opts = options(data, method)
    if method in FITTED:
        folder = out / "training" / method
        record = read_json(folder / "run.json")
        expected_smoke = out.name in {SMOKE, "2026-12-28-smoke-epoch"}
        expected = importlib.import_module(FIT).request(data / "pipeline_full", method, expected_smoke)
        if record["status"] != "completed" or not same_fit(record["config"], expected):
            raise ValueError(f"Нужна завершённая подготовка · {folder}")
        opts.update(head_checkpoint=str(folder / FITTED[method]),
                    head_sha256=record["artifact_sha256"][FITTED[method]], training_run=str(folder))
    return opts
