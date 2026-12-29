"""Resolve the S1 smoke configuration and optionally prepare the stock LPOSS source."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import subprocess
import sys

from scripts.real_eval.semantic_config import STOCK_SIBLING_NAMES, _vocabularies, inspect_stock_root
from .io import read_json, sha256

cd = importlib.import_module(".2026-12-28_cd_all", __package__)
STOCK_COMMIT = "f4691b751d16123aae5a76f8ba6bc32bea98718d"


def stock_source(stock, *, setup, plus):
    """An old LPOSS training tree may have configs and weights but no ovs_heritage."""
    cache = Path.home() / ".cache/facade-change"
    cached = cache / f"lposs-{STOCK_COMMIT[:12]}"
    config = stock.get("model_config", "configs/stock_lposs.yaml")
    root = Path(stock["source_root"]).expanduser().resolve()

    def missing(folder):
        paths = [v["path"] for v in inspect_stock_root(folder, config)["missing"]]
        extra = folder / "configs/stock_lposs_plus.yaml"
        if plus and not extra.is_file():
            paths.append(str(extra))
        return paths

    absent = missing(root)
    if absent and (setup or cached.is_dir()):
        print(f"LPOSS · отсутствует {absent[0]} · проверяю отдельную копию", flush=True)
        cache.mkdir(parents=True, exist_ok=True)
        root = cd.extensions.checkout_source("lposs", cache, "InsightofSPb/Compress_to_prevent", STOCK_COMMIT)
        absent = missing(root)
    if absent:
        raise ValueError(f"Неполные исходники LPOSS · {absent[0]} · добавьте --setup-lposs")
    stock["source_root"] = str(root)
    print(f"LPOSS · {root} · окружение {stock['worker_python']}", flush=True)


def existing_config(root, explicit):
    if explicit:
        return explicit.expanduser().resolve(strict=True)
    for folder in (root / "configs", cd.REPO / "configs"):
        for filename in ("segmentation.local.json", "semantic.local.json"):
            if (folder / filename).is_file():
                return folder / filename
        paths = [p for p in sorted(folder.glob("*.local.json"))
                 if ("semantic" in p.name or "segmentation" in p.name) and "segmenters" in read_json(p)]
        if len(paths) > 1:
            raise ValueError(f"Укажите один --config из {paths}")
        if paths:
            return paths[0]
    return None


def runtime(executable):
    """Snapshot the local RNS stack for the smoke worker, preserving any explicit pins."""
    probe = """
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import faiss, json
pkg = Path(find_spec('open_clip').origin).parent
versions = {k: version(k) for k in ('torch', 'torchvision', 'open-clip-torch')}
print(json.dumps(dict(versions=dict(versions, faiss=faiss.__version__),
                      bpe=str(pkg / 'bpe_simple_vocab_16e6.txt.gz'))))
"""
    proc = subprocess.run([executable, "-s", "-B", "-c", probe], text=True, capture_output=True,
                          timeout=60, cwd=cd.REPO)
    if proc.returncode:
        raise ValueError(f"{executable} · {(proc.stderr or 'RNS imports failed').strip().splitlines()[-1]}")
    return json.loads(proc.stdout.splitlines()[-1])


def resolve(root, data, explicit):
    path = existing_config(root, explicit)
    local = read_json(path) if path else {}
    if path:
        print("Настройки сегментации", path)
    segmenters = local.get("segmenters", {})
    home = Path.home()
    models = root / "models"
    caches = (models, cd.REPO / "models", cd.DRIVE, home / ".cache/torch/hub")
    paths = {}
    for index in sorted((cd.DRIVE / "local-pr48").glob("*/*-index.json"), reverse=True):
        for value in read_json(index).get("paths", {}).values():
            if isinstance(value, str) and Path(value).is_file():
                paths.setdefault(Path(value).name, value)

    def file(name, fallback=None):
        if name in paths:
            return paths[name]
        extra = (home / ".cache/clip",)
        if name == "open_clip_pytorch_model.bin":
            extra += (home / ".cache/huggingface/hub/models--laion--CLIP-ViT-B-16-laion2B-s34B-b88K",)
        for directory in (*extra, *caches):
            if (directory / name).is_file():
                return str(directory / name)
            hits = sorted(directory.rglob(name)) if directory.is_dir() else []
            if len(hits) == 1:
                return str(hits[0])
        return fallback or str(models / name)

    def source(marker, *names):
        for directory in (home, *caches, cd.DRIVE / "sources", models / "sources", cd.REPO / "third_party"):
            for name in names:
                for candidate in sorted(directory.glob(name)):
                    if (candidate / marker).is_file():
                        return str(candidate)
        return str(home / names[0])

    def python(*names):
        for name in names:
            exe = cd.ENVIRONMENTS / name / "bin/python"
            if exe.is_file():
                return str(exe)
        return sys.executable

    domain = local.get("vocabularies", {}).get("domain") or _vocabularies(data.categories, None)[0]
    if [v["name"] for v in domain] != [c["name"] for c in data.categories]:
        raise ValueError("Для seg-all нужен словарь всех классов в порядке COCO ID")
    clip = file("open_clip_pytorch_model.bin", "auto")
    dino = source("hubconf.py", "dino", "facebookresearch_dino_*", "dino/source")
    stock = dict(kind="stock_lposs", source_root=source("ovs_heritage/stock_features.py",
                 "LPOSS", *STOCK_SIBLING_NAMES, "LPOSS*"), model_config="configs/stock_lposs.yaml",
                 worker_python=python("lposs"), clip_checkpoint=clip, dino_source_root=dino
                 if Path(dino).is_dir() else "auto", dino_checkpoint=file("dino_vitbase16_pretrain.pth", "auto"))
    stock.update(segmenters.get("lposs_stock", {}))
    gla = dict(kind="gla_clip", worker_python=python("gla-clip", "gla_clip", "lposs"),
               source_root=source("gla_clip_segmentor.py", "GLA-CLIP", "gla-clip*"),
               clip_checkpoint=file("ViT-B-16.pt"), dino_source_root=dino,
               dino_checkpoint=file("dino_vitbase8_pretrain.pth"))
    gla.update(segmenters.get("gla_clip", {}))
    sam = dict(kind="sam3", device=cd.DEVICE, worker_python=python("sam3", "facade-sam3", "lposs"),
               checkpoint=file("sam3.pt"), precision="bfloat16", confidence_threshold=.25, mask_threshold=.5)
    sam_root = Path(source("sam3/model_builder.py", "sam3", "SAM3", "sam3*"))
    if (sam_root / "sam3/model_builder.py").is_file():
        sam["source_root"] = str(sam_root)
    sam.update(segmenters.get("sam3", {}))
    detector = dict(worker_python=python("yoloe", "facade-yoloe", "lposs"), confidence=.25,
                    source_root=source("ultralytics/cfg/default.yaml", "yoloe", "YOLOE", "yoloe*"),
                    checkpoint=file("yoloe-v8l-seg.pt"), text_checkpoint=file("mobileclip_blt.pt"))
    detector.update(local.get("detectors", {}).get("yoloe", {}))
    rns = dict(kind="rns", worker_python=python("rns", "facade-rns", "lposs"), worker_timeout=1800,
               source_root=source("core/rns.py", "Retrieve-and-Segment", "retrieve-and-segment*"),
               clip_checkpoint=stock["clip_checkpoint"],
               labels={str(c["id"]): v["prompts"][0] for c, v in zip(data.categories, domain)})
    rns.update(segmenters.get("rns", {}))
    current = rns.pop("variant", "patch")
    sam_fields = {key: rns.pop(key) for key in list(rns) if key.startswith("sam")}
    sam3_root = Path(sam.get("source_root", sam_root))
    variants = dict(patch={}, sam21=dict(sam_checkpoint=file("sam2.1_hiera_large.pt")),
                    sam3=dict(sam_checkpoint=sam["checkpoint"], sam3_root=str(sam3_root),
                              sam3_bpe=sam.get("bpe_path", str(sam3_root / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"))))
    if current in ("sam21", "sam3"):
        variants[current].update(sam_fields)
    for key in variants:
        variants[key].update(local.get("rns_variants", {}).get(key, {}))
    return dict(device=cd.DEVICE, segmenters=dict(lposs_stock=stock, gla_clip=gla, sam3=sam, rns=rns),
                detectors=dict(yoloe=detector), vocabularies=dict(domain=domain), rns_variants=variants,
                origin=dict(path=str(path), sha256=sha256(path)) if path else None)


def rns_spec(config, variant, runtime_info):
    spec = {**config["segmenters"]["rns"], **config["rns_variants"][variant], "variant": variant}
    if "versions" not in spec or "bpe_sha256" not in spec:
        exe = spec["worker_python"]
        if exe not in runtime_info:
            runtime_info[exe] = runtime(exe)
        info = runtime_info[exe]
        spec.setdefault("versions", info["versions"])
        if "bpe_sha256" not in spec:
            spec["bpe_sha256"] = sha256(info["bpe"])
    for field, pin in (("clip_checkpoint", "clip_sha256"), ("sam_checkpoint", "sam_sha256"),
                       ("sam3_bpe", "sam3_bpe_sha256")):
        if field in spec and pin not in spec:
            spec[pin] = sha256(Path(spec[field]).expanduser())
    return spec
