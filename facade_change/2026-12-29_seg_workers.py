"""Opt-in, private S1 dependencies. Never install into a user's Conda environment."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


CLIP_REVISION = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
GLA_IMPORTS = """from mmseg.structures import SegDataSample
from mmseg.models.segmentors import BaseSegmentor
from mmseg.models.data_preprocessor import SegDataPreProcessor
from mmengine.structures import PixelData
from mmseg.registry import MODELS
"""
# Import name -> distribution. Torch, torchvision, CUDA and NumPy always come from the base.
PACKAGES = {
    "ipdb": "ipdb==0.13.13", "openpyxl": "openpyxl==3.1.2", "einops": "einops==0.8.1",
    "iopath": "iopath==0.1.10", "ftfy": "ftfy==6.1.1", "regex": "regex==2024.11.6",
    "huggingface_hub": "huggingface-hub==0.30.2", "safetensors": "safetensors==0.5.3",
    "timm": "timm==1.0.17", "open_clip": "open-clip-torch==2.32.0",
    "hydra": "hydra-core==1.3.2", "omegaconf": "omegaconf==2.3.0", "yaml": "PyYAML==6.0.2",
    "prettytable": "prettytable==3.14.0", "addict": "addict==2.4.0", "yapf": "yapf==0.40.1",
    "psutil": "psutil==6.1.1", "cpuinfo": "py-cpuinfo==9.0.0", "cv2": "opencv-python-headless==4.11.0.86",
    "pkg_resources": "setuptools==80.9.0", "tqdm": "tqdm==4.67.1", "packaging": "packaging==24.2",
    "pycocotools": "pycocotools==2.0.8", "scipy": "scipy==1.13.1", "matplotlib": "matplotlib==3.9.4",
    "pandas": "pandas==2.2.3", "seaborn": "seaborn==0.13.2", "requests": "requests==2.32.5",
    "networkx": "networkx==3.2.1", "jinja2": "Jinja2==3.1.6",
    "rich": "rich==13.9.4", "termcolor": "termcolor==2.5.0",
}


def run(python, *args, quiet=False):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", YOLO_OFFLINE="true",
               YOLO_AUTOINSTALL="false", MPLBACKEND="Agg", PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    for key in ("PYTHONHOME", "PIP_TARGET", "PIP_PREFIX", "PIP_USER"):
        env.pop(key, None)
    proc = subprocess.run([str(python), "-s", "-B", *args], env=env, text=True,
                          capture_output=quiet, timeout=120 if quiet else 1200)
    if proc.returncode:
        reason = (proc.stderr or proc.stdout or "").strip().splitlines()
        raise ValueError(reason[-1] if reason else f"{python} · код {proc.returncode}")
    return proc.stdout


def snapshot(python):
    probe = """
import importlib.util, json, sys, sysconfig
import numpy, torch, torchvision
found = [key for key in sys.argv[1:] if importlib.util.find_spec(key)]
try:
    import faiss, faiss.contrib.torch_utils
    if hasattr(faiss, 'StandardGpuResources') and hasattr(faiss, 'GpuIndexFlatIP'):
        found.append('faiss-gpu')
except Exception:
    pass
print(json.dumps(dict(prefix=sys.prefix, site=sysconfig.get_path('purelib'), python=sys.version.split()[0],
                      torch=torch.__version__, torchvision=torchvision.__version__, cuda=torch.version.cuda,
                      numpy=numpy.__version__, found=found,
                      sdpa=hasattr(torch.nn.functional, 'scaled_dot_product_attention'),
                      sam3=hasattr(getattr(torch, 'compiler', None), 'is_dynamo_compiling')
                           and importlib.util.find_spec('torch.nn.attention') is not None)))
"""
    return json.loads(run(python, "-c", probe, *PACKAGES, "clip", quiet=True).splitlines()[-1])


def requirements(names):
    need = {"tqdm", "packaging"}
    if "gla_clip" in names:
        need.update(("ipdb", "openpyxl", "scipy", "matplotlib", "cv2", "einops", "timm", "ftfy", "regex"))
    if "yoloe" in names:
        need.update(("clip", "open_clip", "cv2", "cpuinfo", "psutil", "requests", "scipy",
                     "pandas", "seaborn", "matplotlib"))
    if any(n.startswith("rns_") for n in names):
        need.update(("faiss-gpu", "open_clip", "addict", "prettytable", "yapf", "cv2", "hydra",
                     "omegaconf", "packaging", "scipy", "einops"))
    if names.intersection(("sam3", "rns_sam3")):
        need.update(("psutil", "pkg_resources", "pycocotools", "iopath", "einops", "timm",
                     "scipy", "networkx", "jinja2"))
    if "open_clip" in need or "timm" in need:
        need.update(("ftfy", "regex", "huggingface_hub", "timm", "yaml", "safetensors"))
    return need


def faiss_wheel(info):
    major, minor = map(int, info["cuda"].split(".")[:2])
    if major not in (11, 12) or minor < {11: 8, 12: 1}[major]:
        raise ValueError(f"Нужна готовая GPU FAISS для CUDA {info['cuda']}")
    version = "1.12.0" if info["numpy"].startswith("1.") else "1.13.2"
    return f"faiss-gpu-cu{major}=={version}"


def mmcv_wheel(info):
    """OpenMMLab publishes wheels per Torch minor, using the x.y.0 directory."""
    cuda = "cu" + info["cuda"].replace(".", "") if info["cuda"] else "cpu"
    torch = ".".join(info["torch"].split(".")[:2]) + ".0"
    tag = "cp" + "".join(info["python"].split(".")[:2])
    url = (f"https://download.openmmlab.com/mmcv/dist/{cuda}/torch{torch}/"
           f"mmcv-2.1.0-{tag}-{tag}-manylinux1_x86_64.whl")
    hashes = {
        ("cu113", "1.12.0", "cp39"): "58bd1e75b0b7ad4290450b302b69bf0d21b635278dc8f031b64dd37c08b58f1d",
        ("cpu", "1.12.0", "cp39"): "ca78cea02e155ce92c01970925e4e308c2feb884577b7e5516e67f031e4fa60f",
    }
    digest = hashes.get((cuda, torch, tag))
    return url + ("#sha256=" + digest if digest else "")


def overlay(base, info, needed, cd, *, gla_parent=None):
    cache = Path.home() / ".cache/facade-change"
    core = {key: info[key] for key in ("python", "torch", "torchvision", "cuda", "numpy")}
    key = hashlib.sha256(json.dumps([str(base), core]).encode()).hexdigest()[:12]
    folder = cache / (f"seg-worker-{key}-gla" if gla_parent else f"seg-worker-{key}")
    python = folder / "bin/python"
    if not python.is_file():
        run(base, "-m", "venv", "--system-site-packages", "--without-pip", str(folder))
    probe = "import sys, sysconfig; print(sys.prefix); print(sysconfig.get_path('purelib'))"
    prefix, purelib = run(python, "-c", probe, quiet=True).strip().splitlines()[-2:]
    site = Path(purelib)
    if (Path(prefix) != folder or not site.resolve().is_relative_to(folder.resolve())
            or site.resolve() == Path(info["site"]).resolve()):
        raise ValueError(f"Некорректное изолированное окружение · {folder}")
    # A nested venv only inherits its base interpreter's site-packages, not its parent's.
    inherited = [info["site"]]
    if gla_parent and str(gla_parent) != str(base):
        inherited.insert(0, str(Path(gla_parent).parent.parent / site.relative_to(folder)))
    (site / "2026-12-29-parent.pth").write_text("\n".join(inherited) + "\n")
    current = snapshot(python)
    if any(current[k] != v for k, v in core.items()):
        raise ValueError(f"Python, Torch или NumPy не совпадают с {base}")
    missing = needed.difference(current["found"])
    clip_path = site / "2026-12-29-openai-clip.pth"
    if "clip" in missing or ("clip" in needed and clip_path.is_file()):
        source = cd.extensions.checkout_source("openai-clip", cache, "openai/CLIP", CLIP_REVISION)
        clip_path.write_text(str(source) + "\n")
        missing.discard("clip")
    pip = ["-m", "pip", "--isolated", "install", "--disable-pip-version-check", "--no-user",
           "--prefix", str(folder), "--prefer-binary"]
    # Install CUDA-aware wheels without dependency resolution to keep the original Torch stack.
    direct = [PACKAGES[k] for k in ("open_clip", "timm") if k in missing]
    if "faiss-gpu" in missing:
        direct.append(faiss_wheel(current))
    deps = [PACKAGES[k] for k in sorted(missing - {"open_clip", "timm", "faiss-gpu"})]
    if deps:
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            limits = Path(temp) / "2026-12-29-base.txt"
            limits.write_text("".join(f"{k}=={core[k]}\n" for k in ("numpy", "torch", "torchvision")))
            run(python, *pip, "-c", str(limits), *deps)
    if direct:
        run(python, *pip, "--no-deps", "--only-binary=:all:", *direct)
    if gla_parent:
        try:
            run(python, "-c", GLA_IMPORTS, quiet=True)
        except ValueError:
            # Shadow legacy mmseg/mmcv-full only inside this private interpreter.
            run(python, *pip, "--no-deps", "--only-binary=:all:", "--ignore-installed",
                "mmengine==0.10.7", "mmsegmentation==1.2.2", mmcv_wheel(info))
            run(python, "-c", GLA_IMPORTS, quiet=True)
    return str(python)


def gla_worker(python, base, info, cd):
    try:
        run(python, "-c", GLA_IMPORTS, quiet=True)
        return python
    except ValueError:
        print("GLA-CLIP · для MMSegmentation 1.x подключаю отдельное окружение", flush=True)
    return overlay(base, info, {"addict", "yapf", "prettytable", "rich", "termcolor", "yaml"},
                   cd, gla_parent=python)


def verify(python, name, spec):
    """Import the selected upstream entry points without building models or loading checkpoints."""
    root = spec.get("source_root", "")
    code = ["import sys, torch, torchvision", "sys.path.insert(0,sys.argv[1])"]
    if name == "gla_clip":
        code += ["sys.path.insert(1,sys.argv[2])", "from mmseg.structures import SegDataSample",
                 "import importlib, ipdb, openpyxl, cfg",
                 "importlib.import_module('scripts.real_eval.2026-12-18_gla_clip').prepare_myutils(sys.argv[1])",
                 "import gla_clip_segmentor"]
    if name == "yoloe":
        code += ["import tempfile, os", "tmp=tempfile.TemporaryDirectory()",
                 "os.environ['YOLO_CONFIG_DIR']=tmp.name",
                 "sys.path.insert(1,sys.argv[1]+'/third_party/ml-mobileclip')",
                 "from clip import tokenize", "from ultralytics import YOLOE", "import mobileclip"]
    if name.startswith("rns_"):
        code += ["import os; os.chdir(sys.argv[1])",
                 "import faiss, faiss.contrib.torch_utils, open_clip, hydra, main_eval",
                 "if not hasattr(faiss,'GpuIndexFlatIP') or faiss.get_num_gpus() < 1: "
                 "raise RuntimeError('GPU FAISS не видит CUDA')"]
    if name == "rns_sam21":
        code += ["from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator"]
    if name in ("sam3", "rns_sam3"):
        code += ["sys.path.insert(0,sys.argv[3])", "from sam3.model_builder import build_sam3_image_model",
                 "from sam3.model.sam3_image_processor import Sam3Processor"]
    run(python, "-c", "\n".join(code), root, spec.get("dino_source_root", ""),
        spec.get("sam3_root", root), quiet=True)


def prepare(jobs, cd):
    """Share a modern Torch stack across the SAM and RNS routes and keep LPOSS separate."""
    groups = defaultdict(list)
    for name, spec, explicit, _ in jobs:
        modern = name.startswith("rns_") or name == "sam3"
        groups[(modern, spec["worker_python"] if explicit or not modern else None)].append((name, spec))
    errors = []
    for (modern, chosen), group in groups.items():
        names = {name for name, _ in group}
        label = ", ".join(sorted(names))
        options = [Path(chosen).expanduser()] if chosen else [
            cd.ENVIRONMENTS / k / "bin/python" for k in ("sam3_facades_20260907", "sam3", "facade-sam3",
                                                         "scd_bench", "facade-geoscd")]
        if not chosen:
            options.extend([Path(sys.executable), *(Path(spec["worker_python"]) for _, spec in group)])
            options.extend(sorted(cd.ENVIRONMENTS.glob("facade_classifiers_*/bin/python")))
        try:
            needed = requirements(names)
            failures = []
            for base in dict.fromkeys(options):
                if not base.is_file():
                    continue
                try:
                    info = snapshot(base)
                    if not info["cuda"]:
                        raise ValueError("нужен PyTorch с CUDA")
                    if names.intersection(("sam3", "rns_sam3", "rns_sam21")) and not info["sdpa"]:
                        raise ValueError("нужен PyTorch с CUDA и поддержкой SDPA для SAM")
                    if names.intersection(("sam3", "rns_sam3")) and not info["sam3"]:
                        raise ValueError("нет torch.nn.attention или torch.compiler")
                    if "faiss-gpu" in needed and "faiss-gpu" not in info["found"]:
                        faiss_wheel(info)
                    break
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    failures.append(f"{base} · {exc}")
            else:
                raise ValueError("Нет совместимого Python · " + " · ".join(failures))
            print(f"{label} · {base} · Torch {info['torch']} · CUDA {info['cuda']}", flush=True)
            python = overlay(base, info, needed, cd) if needed.difference(info["found"]) else str(base)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            errors.append(f"{label} · {exc}")
            continue
        for name, spec in group:
            worker = python
            try:
                if name == "gla_clip":
                    worker = gla_worker(python, base, info, cd)
                print(f"{name} · проверка импортов · {worker}", flush=True)
                verify(worker, name, spec)
                spec["worker_python"] = worker
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                errors.append(f"{name} · {worker} · {exc}")
    return errors
