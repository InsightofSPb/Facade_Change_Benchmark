"""Resolve the S1 worker configuration and optionally prepare pinned sources."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.real_eval.semantic_config import STOCK_SIBLING_NAMES, _vocabularies, inspect_stock_root
from .io import read_json, sha256

cd = importlib.import_module(".2026-12-28_cd_all", __package__)
STOCK_COMMIT = "f4691b751d16123aae5a76f8ba6bc32bea98718d"
# Approved ViT-B/8 weight inventory, independent of the file found locally.
DINO_B8 = "575f0efc4838938314afa09897a62ed2b87919928b5edcd133abb907328995eb"


def pinned_source(path, repo, revision, marker, *, explicit=False):
    """Leave local checkouts untouched. Torch Hub archives lack the required Git history."""
    folder = Path(path).expanduser().resolve()
    if (folder / marker).is_file() and (folder / ".git").exists():
        git = ["git", "-C", str(folder)]
        head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
        if (head.returncode == 0 and head.stdout.strip() == revision
                and not subprocess.check_output([*git, "status", "--porcelain"], text=True).strip()):
            return str(folder)
    if explicit:
        raise ValueError(f"Проверьте явный путь {folder} · нужен чистый {repo} @ {revision}")
    cache = Path.home() / ".cache/facade-change"
    cache.mkdir(parents=True, exist_ok=True)
    folder = cd.extensions.checkout_source(repo.split("/")[-1].lower(), cache, repo, revision)
    if not (folder / marker).is_file():
        raise FileNotFoundError(folder / marker)
    return str(folder)


def worker_modules(executable, modules):
    """Check installed modules and required attention APIs without loading any weights."""
    probe = """
import importlib.util, json, sys
found = [m for m in sys.argv[1:] if '.' not in m and importlib.util.find_spec(m) is not None]
if 'mmseg' in found and 'mmseg.structures' in sys.argv[1:]:
    try:
        from mmseg.structures import SegDataSample
        from mmseg.models.segmentors import BaseSegmentor
        from mmseg.models.data_preprocessor import SegDataPreProcessor
        found.append('mmseg.structures')
    except Exception:
        pass
if 'torch' in found and {'torch-SDPA', 'torch-SAM3'}.intersection(sys.argv[1:]):
    try:
        import torch
        if hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
            found.append('torch-SDPA')
        if hasattr(getattr(torch, 'compiler', None), 'is_dynamo_compiling'):
            from torch.nn.attention import sdpa_kernel
            from torchvision.transforms import v2
            found.append('torch-SAM3')
    except Exception:
        pass
if 'faiss' in found:
    try:
        import faiss
        if hasattr(faiss, 'StandardGpuResources') and hasattr(faiss, 'GpuIndexFlatIP'):
            found.append('faiss-gpu')
    except Exception:
        pass
print(json.dumps(found))
"""
    proc = subprocess.run([executable, "-s", "-B", "-c", probe, *sorted(modules)], cwd=cd.REPO,
                          env=dict(os.environ, PYTHONPATH=str(cd.REPO), HF_HUB_OFFLINE="1"),
                          text=True, capture_output=True, timeout=30, check=True)
    return set(json.loads(proc.stdout.splitlines()[-1]))


def choose_workers(jobs):
    """Prefer the configured worker. Only fall back for automatically selected interpreters."""
    common = {"torch", "torchvision", "numpy", "PIL", "tqdm"}
    modules = common.union(*(required for _, _, _, required in jobs)) - {"faiss-gpu"}
    candidates = [sys.executable, *map(str, sorted(cd.ENVIRONMENTS.glob("*/bin/python")))]
    found = {}
    errors = []
    for label, spec, explicit, required in jobs:
        options = [str(Path(spec["worker_python"]).expanduser())]
        if not explicit:
            options.extend(candidates)
        best = None
        for exe in dict.fromkeys(options):
            if exe not in found:
                try:
                    found[exe] = worker_modules(exe, modules)
                except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
                    print(f"Пропущен Python · {exe} · {type(exc).__name__}")
                    found[exe] = set()
            missing = (common | required) - found[exe]
            if best is None or len(missing) < len(best[1]):
                best = (exe, missing)
            if not missing:
                break
        exe, missing = best
        if missing:
            errors.append(f"{label} · {exe} · отсутствуют модули {', '.join(sorted(missing))}")
        else:
            spec["worker_python"] = exe
            print(f"{label} · Python · {exe}", flush=True)
    return errors


def setup_sources(config, names, s1, *, setup_workers=False):
    """Fetch only sources used by the selected smoke routes. Do not fetch checkpoints."""
    selected = set(names)
    segments = config["segmenters"]
    gla, sam, rns = (segments[k] for k in ("gla_clip", "sam3", "rns"))
    yolo = config["detectors"]["yoloe"]
    user = read_json(config["origin"]["path"]) if config["origin"] else {}
    overrides = {**user.get("segmenters", {}), "yoloe": user.get("detectors", {}).get("yoloe", {})}
    errors, jobs = [], []
    sam_packages = {"timm", "ftfy", "regex", "iopath", "huggingface_hub", "einops",
                    "torch-SDPA", "torch-SAM3"}

    def worker(key, spec, modules):
        jobs.append((key, spec, "worker_python" in overrides.get(key, {}), modules))

    def prepare(key, spec, repo, rev, marker, field="source_root"):
        settings = overrides.get(key, {})
        try:
            path = spec.get(field, Path.home() / repo.split("/")[-1])
            spec[field] = pinned_source(path, repo, rev, marker, explicit=field in settings)
            print(f"{key} · {repo} @ {rev[:12]} · {spec[field]}", flush=True)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            errors.append(f"{repo} · {exc}")

    if "gla_clip" in selected:
        prepare("gla_clip", gla, "2btlFe/GLA-CLIP", s1.adapters.gla_clip.REVISION, "gla_clip_segmentor.py")
        prepare("gla_clip", gla, "facebookresearch/dino", s1.adapters.gla_clip.DINO_REVISION,
                "hubconf.py", "dino_source_root")
        worker("gla_clip", gla, {"cv2", "mmengine", "mmcv", "mmseg", "mmseg.structures", "timm",
                                 "ftfy", "regex", "ipdb", "matplotlib", "openpyxl", "scipy"})
        for key in ("clip_checkpoint", "dino_checkpoint"):
            if not Path(gla[key]).expanduser().is_file():
                errors.append(f"GLA-CLIP · нет весов {gla[key]}")
        checkpoint = Path(gla["dino_checkpoint"]).expanduser()
        if checkpoint.is_file() and sha256(checkpoint) != gla["dino_sha256"]:
            errors.append(f"GLA-CLIP · контрольная сумма ViT-B/8 не совпадает · {gla['dino_checkpoint']}")
    if "sam3" in selected or "rns_sam3" in selected:
        prepare("sam3", sam, "facebookresearch/sam3", s1.rns.SAM3_REVISION, "sam3/model_builder.py")
        if sam.get("source_root"):
            bpe = Path(sam["source_root"]) / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"
            sam.setdefault("bpe_path", str(bpe))
            variant = config["rns_variants"]["sam3"]
            supplied = user.get("rns_variants", {}).get("sam3", {})
            if overrides.get("rns", {}).get("variant") == "sam3":
                supplied = {**overrides["rns"], **supplied}
            if "sam3_root" not in supplied:
                variant["sam3_root"] = sam["source_root"]
            if "sam3_bpe" not in supplied:
                variant["sam3_bpe"] = (str(Path(variant["sam3_root"]) / "sam3/assets" / bpe.name)
                                       if "sam3_root" in supplied else sam["bpe_path"])
    if "yoloe_sam3" in selected:
        prepare("yoloe", yolo, "THU-MIG/yoloe", s1.adapters.yoloe.REVISION, "ultralytics/cfg/default.yaml")
        worker("yoloe", yolo, {"cv2", "clip", "open_clip", "timm"})
        for key in ("checkpoint", "text_checkpoint"):
            if not Path(yolo[key]).expanduser().is_file():
                errors.append(f"YOLOE · нет весов {yolo[key]}")
    if "sam3" in selected:
        worker("sam3", sam, sam_packages)
        for key in ("checkpoint", "bpe_path"):
            if key in sam and not Path(sam[key]).expanduser().is_file():
                errors.append(f"SAM3 · нет файла {sam[key]}")
    if selected.intersection(("rns_patch", "rns_sam21", "rns_sam3")):
        prepare("rns", rns, "TilemahosAravanis/Retrieve-and-Segment", s1.rns.REVISION, "core/rns.py")
        modules = {"cv2", "faiss", "faiss-gpu", "open_clip", "hydra", "omegaconf"}
        for mode in ("patch", "sam21", "sam3"):
            if "rns_" + mode not in selected:
                continue
            variant = config["rns_variants"][mode]
            explicit = "worker_python" in variant or "worker_python" in overrides.get("rns", {})
            variant.setdefault("worker_python", rns["worker_python"])
            variant.setdefault("source_root", rns["source_root"])
            required = modules | sam_packages if mode == "sam3" else modules
            if mode == "sam21":
                required = modules | {"torch-SDPA"}
            jobs.append(("rns_" + mode, variant, explicit, required))
            for key in ("sam_checkpoint", "sam3_bpe"):
                if key in variant and not Path(variant[key]).expanduser().is_file():
                    errors.append(f"RNS {mode} · нет файла {variant[key]}")
    if setup_workers:
        if not errors:
            workers = importlib.import_module(".2026-12-29_seg_workers", __package__)
            errors.extend(workers.prepare(jobs, cd))
    else:
        errors.extend(choose_workers(jobs))
    if errors:
        raise ValueError("Подготовка Seg до обучения и инференса ·\n" + "\n".join(errors))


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
import json, torch
import faiss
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
        extra = (home / ".cache/clip", cd.DRIVE / "weights")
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
               dino_checkpoint=file("dino_vitbase8_pretrain.pth"), dino_sha256=DINO_B8)
    gla.update(segmenters.get("gla_clip", {}))
    sam = dict(kind="sam3", device=cd.DEVICE,
               worker_python=python("sam3", "facade-sam3", "sam3_facades_20260907", "lposs"),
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
