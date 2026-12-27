"""One local comparison of registered homographies and dense GeoSCD geometry."""
from __future__ import annotations

import argparse
import csv
import gc
import importlib
import importlib.util
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path

from PIL import Image

from .batch import batch_pairs, comparison_page, run_batch
from .data import EXTENSIONS
from .io import finish_record, new_directory, read_json, run_record, sha256, write_json
from .pipeline import ALIGNMENT_METHODS, require_digest
from .preparation import temporal_pairs, validate_partitions

DENSE = "geoscd_geometry"
SPLITS = ("train", "val", "test")


def folder_manifest(root, catalog, policy):
    """The folders select photos and diagnostic groups. Only reviewed bytes identify observations."""
    if catalog is None:
        choices = list(root.glob("*-selection.csv"))
        if len(choices) != 1:
            raise ValueError(f"Expected one *-selection.csv in {root} or --catalog PATH")
        catalog = choices[0]
    digest = sha256(catalog)
    if catalog.suffix.lower() == ".csv":
        with catalog.open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
    else:
        records = [r for r in read_json(catalog)["images"]
                   if r.get("metadata_status") == "reviewed" and r.get("image_status") == "ready"
                   and r.get("temporal_eligible", True)]
    require_digest(catalog, digest, "Reviewed photo catalog")
    by_hash = defaultdict(list)
    for row in records:
        by_hash[row["sha256"]].append(row)

    images, seen = [], set()
    for part in SPLITS:
        folder = root / part
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing selection folder: {folder}")
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            key = sha256(path)
            if len(by_hash[key]) != 1:
                raise ValueError(f"{path}: expected one reviewed SHA-256 match. "
                                 "For added photos use --catalog /path/to/prepared/manifest.json")
            row = by_hash[key][0]
            image_id = str(row["image_id"])
            if not re.fullmatch(r"[0-9]{4}", str(row["year"])):
                raise ValueError(f"Invalid reviewed year for {path}")
            year = int(row["year"])
            if (not re.fullmatch(r"[0-9]+", image_id) or not 1800 <= year <= 2100
                    or row["split"] not in SPLITS or not row["building_id"] or not row["view_id"]):
                raise ValueError(f"Invalid reviewed identity, split or year for {path}")
            if key in seen:
                raise ValueError(f"Duplicate photo in selection: {path}")
            seen.add(key)
            with Image.open(path) as photo:
                width, height = photo.size
            images.append(dict(image_id=image_id, file_name=path.name, image_path=str(path),
                               sha256=key, width=width, height=height, year=year,
                               view_id=row["view_id"], building_id=row["building_id"],
                               split=part, original_split=row["split"], temporal_eligible=True,
                               metadata_status="reviewed", image_status="ready"))
    validate_partitions(images)
    validate_partitions([dict(r, split=r["original_split"]) for r in images])
    pairs, excluded = temporal_pairs(images, policy)
    moves = {r["building_id"]: [r["original_split"], r["split"]]
             for r in images if r["original_split"] != r["split"]}
    print(f"{len(images)} photos. Folder changes (diagnostic only): {moves}", flush=True)
    return dict(images=images, pairs=pairs, excluded_pairs=excluded,
                preparation=dict(mode="folder_diagnostic", catalog=str(catalog),
                                 catalog_sha256=digest, pair_policy=policy,
                                 moved_buildings=moves, evaluation_ready=False))


def local_weights(args, root, out):
    """Use only local files. The LightGlue adapter verifies both pins before loading."""
    import torch

    folders = [args.weights_dir, root.parent / "models", Path("/mnt/d/FacadeModels/weights"),
               Path(torch.hub.get_dir()) / "checkpoints", Path.home() / ".cache/torch/hub/checkpoints"]

    def locate(*names):
        return next((folder / name for folder in folders if folder for name in names
                     if (folder / name).is_file()), None)

    loftr = args.checkpoint or locate("loftr_outdoor.ckpt", "outdoor_ds.ckpt")
    config = args.lightglue_config
    if not config:
        sp = locate("superpoint_v1.pth")
        lg = locate("superpoint_lightglue.pth", "superpoint_lightglue_v0-1_arxiv.pth")
        if sp and lg:
            config = out / (datetime.now().date().isoformat() + "-lightglue.local.json")
            adapter = importlib.import_module(".2026-12-21_lightglue", __package__)
            write_json(config, {
                "revision": adapter.REVISION,
                "detector": {"path": str(sp),
                             "sha256": "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e"},
                "matcher": {"path": str(lg),
                            "sha256": "6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a"},
            })
    vggt = args.vggt_checkpoint or locate("vggt_1b.pt") or args.geoscd_root / "src/pretrained/model.pt"
    print(f"LoFTR: {loftr or 'auto'} | LightGlue: {config or 'unavailable'} | VGGT: {vggt}", flush=True)
    return loftr or "auto", config, vggt


def check_cuda(device):
    import torch

    if not torch.cuda.is_available() or int(device.split(":")[1]) >= torch.cuda.device_count():
        raise RuntimeError(f"{device} unavailable in {sys.executable}. CPU fallback disabled.")
    torch.cuda.set_device(device)
    free, total = torch.cuda.mem_get_info(device)
    name = torch.cuda.get_device_name(device)
    print(f"{device} {name}: {free / 2**30:.2f} / {total / 2**30:.2f} GiB free", flush=True)
    return dict(name=name, free_bytes=free, total_bytes=total, torch_cuda=torch.version.cuda)


@contextmanager
def matcher_sources():
    """Keep the CVG package local to this process. GeoSCD uses its own LightGlue fork."""
    try:
        import kornia
        from kornia.feature import LoFTR
    except ImportError as exc:
        raise RuntimeError(f"Cannot import Kornia LoFTR in {sys.executable}: {exc}. "
                           "Use the facade-geoscd environment with kornia==0.8.1.") from exc

    print(f"Kornia {kornia.__version__}: {LoFTR.__name__}", flush=True)
    adapter = importlib.import_module(".2026-12-21_lightglue", __package__)
    spec = importlib.util.find_spec("lightglue")
    if spec and spec.origin and Path(spec.origin).name == "__init__.py":
        try:
            adapter.verify_sources(Path(spec.origin).parent)
        except (OSError, ValueError):
            if "lightglue" in sys.modules:
                raise RuntimeError("Another LightGlue is already imported. Start a fresh Python process.")
        else:
            print(f"Using verified LightGlue: {spec.origin}", flush=True)
            yield
            return

    cache = Path.home() / ".cache/facade-change" / f"LightGlue-{adapter.REVISION}"
    package = cache / "lightglue"
    if not package.exists():
        print(f"Fetching cvg/LightGlue source {adapter.REVISION} (no weights)", flush=True)
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            git = ["git", "-C", tmp, "-c", "core.autocrlf=false"]
            subprocess.run([*git, "init", "-q"], check=True)
            subprocess.run([*git, "fetch", "--depth=1", "--no-tags",
                            "https://github.com/cvg/LightGlue.git", adapter.REVISION], check=True)
            subprocess.run([*git, "checkout", adapter.REVISION, "--", "lightglue"], check=True)
            adapter.verify_sources(Path(tmp) / "lightglue")
            (Path(tmp) / "lightglue").rename(package)
    adapter.verify_sources(package)
    print(f"Using verified LightGlue: {package}", flush=True)
    sys.path.insert(0, str(cache))
    try:
        yield
    finally:
        sys.path.remove(str(cache))


def dense_rows(args, manifest, out, pairs, vggt):
    """Run the existing VGGT entry point in its own Python environment after the batch."""
    import torch

    gc.collect()
    torch.cuda.empty_cache()
    dense = out / "dense"
    command = [str(args.geoscd_python), "-s", "-B", "-u", "-m", "facade_change", "geoscd",
               "--manifest", str(manifest), "--comparison-run", str(out / "homographies"),
               "--checkpoint", str(vggt), "--geoscd-root", str(args.geoscd_root),
               "--split", args.split, "--limit", str(args.limit), "--device", args.device,
               "--out", str(dense)]
    try:
        if not vggt.is_file() or not (args.geoscd_root / "src/pixel_match.py").is_file():
            raise FileNotFoundError(f"Check --vggt-checkpoint {vggt} and --geoscd-root {args.geoscd_root}")
        result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1])
    except OSError as exc:
        status, error = "unavailable", str(exc)
    else:
        record = read_json(dense / "run.json") if (dense / "run.json").is_file() else {}
        if record.get("status") == "interrupted" or result.returncode in (-2, 130):
            raise KeyboardInterrupt
        if (result.returncode in (0, 2)
                and record.get("status") in ("completed_needs_review", "completed_with_issues")):
            require_digest(dense / "results.json", record["artifact_sha256"]["results.json"], "GeoSCD")
            rows = read_json(dense / "results.json")
            if ([r["pair_id"] for r in rows] != [p["pair_id"] for p in pairs]
                    or record["config"]["device"] != args.device
                    or record["config"]["manifest_sha256"] != sha256(manifest)):
                raise ValueError("GeoSCD returned a different selection or device")
            return [dict(r, path="dense/" + r["path"]) for r in rows]
        status = "failed"
        error = record.get("error", f"GeoSCD exited with code {result.returncode} in {args.geoscd_python}")
    print(f"{DENSE} {status}: {error}", file=sys.stderr)
    return [dict(pair_id=p["pair_id"], method=DENSE, status=status, error=error) for p in pairs]


def report(out, pairs, images, rows, config):
    """Keep actual inference devices and failures visible in a single per-pair table."""
    by_id = {r["image_id"]: r for r in images}
    lookup = {(r["pair_id"], r["method"]): r for r in rows}
    fields = ("pair_id split original_split building_id view_id reference_file source_file method "
              "selected_method device status inliers inlier_reprojection_median_px "
              "overlap_fraction_of_reference_support path error").split()
    with (out / "results.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for pair in pairs:
            ref, src = (by_id[pair[k]] for k in ("reference_id", "source_id"))
            for method in config["methods"]:
                row = lookup[pair["pair_id"], method]
                metrics = row.get("diagnostics", {})
                device = ""
                if metrics:
                    if metrics["selected_method"] == "sift":
                        device = "cpu"
                    else:
                        device = metrics.get("forward_device")
                        if device != config["device"]:
                            raise ValueError(f"{pair['pair_id']} {method}: missing or wrong CUDA device")
                writer.writerow({**pair, **row, **metrics, "original_split": ref["original_split"],
                                 "reference_file": ref["file_name"], "source_file": src["file_name"],
                                 "device": device})
    comparison_page(out, pairs, config["methods"], rows, {})


def compare(args):
    print(f"Alignment Python: {sys.executable}", flush=True)
    root = args.input_dir
    data = folder_manifest(root, args.catalog, args.pair_policy)
    pairs = batch_pairs(data, limit=args.limit, split=args.split)
    print(f"{len(pairs)} pairs, {args.pair_policy}: {dict(Counter(p['split'] for p in pairs))}", flush=True)
    gpu = check_cuda(args.device)
    stamp = datetime.now().strftime("%Y-%m-%d-%H%M%S-%f")
    out = new_directory(args.out or root / "alignment" / stamp)
    print(f"Run: {out}", flush=True)
    manifest = out / f"{stamp[:10]}-manifest.json"
    write_json(manifest, data)
    config = dict(manifest_sha256=sha256(manifest), device=args.device, split=args.split, limit=args.limit,
                  python=sys.executable, setup_matchers=args.setup_matchers,
                  methods=[*ALIGNMENT_METHODS, DENSE], geoscd_python=str(args.geoscd_python))
    record = run_record("alignment_comparison", config)
    record["gpu"] = gpu
    write_json(out / "run.json", record)
    try:
        checkpoint, lightglue_config, vggt = local_weights(args, root, out)
        batch = out / "homographies"
        with matcher_sources() if args.setup_matchers else nullcontext():
            summary = run_batch(manifest, batch, methods=ALIGNMENT_METHODS, device=args.device,
                                checkpoint=checkpoint, lightglue_config=lightglue_config,
                                split=args.split, limit=args.limit, preload_matchers=args.setup_matchers)
        batch_record = read_json(batch / "run.json")
        require_digest(manifest, config["manifest_sha256"], "Comparison manifest")
        require_digest(batch / "results.json", batch_record["artifact_sha256"]["results.json"], "Batch")
        rows = [dict(r, path="homographies/" + r["path"]) for r in read_json(batch / "results.json")]
        dense = dense_rows(args, manifest, out, pairs, vggt)
        require_digest(manifest, config["manifest_sha256"], "Comparison manifest")
        rows.extend(dense)
        report(out, pairs, data["images"], rows, config)
        counts = {**summary["method_counts"], DENSE: dict(Counter(r["status"] for r in dense))}
        write_json(out / "summary.json", dict(eligible_pairs=len(pairs), method_counts=counts))
        record["method_counts"] = counts
        for method, totals in counts.items():
            print(f"{method}: {totals}", flush=True)
        issues = (summary["failed_runs"] or summary["unavailable_runs"] or summary["rejected_runs"]
                  or any(r["status"] != "computed_needs_review" for r in dense))
        finish_record(out, record, "completed_with_issues" if issues else "completed_needs_review",
                      progress_desc="Verify alignment outputs")
        print(f"Comparison: {out / 'comparison.html'}", flush=True)
        return 2 if issues else 0
    except KeyboardInterrupt:
        finish_record(out, record, "interrupted", "User interrupted comparison")
        raise
    except Exception as exc:
        finish_record(out, record, "failed", str(exc))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(prog="facade workflow prepare align-all", allow_abbrev=False,
                                     description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path,
                        help="Contains train/, val/, test/ and *-selection.csv")
    parser.add_argument("--catalog", type=Path, help="Explicit selection CSV or reviewed preparation manifest.json")
    parser.add_argument("--out", type=Path, help="New run directory (default INPUT/alignment/TIMESTAMP)")
    parser.add_argument("--pair-policy", choices=["first-anchor", "adjacent", "all"], default="first-anchor")
    parser.add_argument("--split", choices=["all", *SPLITS], default="all")
    parser.add_argument("--limit", type=int, default=0, help="0 runs all eligible pairs")
    parser.add_argument("--device", default="cuda:0", help="CUDA device for all learned models")
    parser.add_argument("--setup-matchers", action="store_true",
                        help="Check Kornia, cache pinned CVG LightGlue code if needed and load both "
                             "matchers before pair 1. Never downloads weights.")
    parser.add_argument("--weights-dir", type=Path, help="First directory to check for existing weights")
    parser.add_argument("--checkpoint", type=Path, help="Local LoFTR outdoor weights")
    parser.add_argument("--lightglue-config", type=Path, help="Local SuperPoint and LightGlue pins")
    parser.add_argument("--vggt-checkpoint", type=Path)
    parser.add_argument("--geoscd-root", type=Path, default=Path.home() / "GeoSCD-facade")
    sibling = Path(sys.prefix).parent / "facade-geoscd/bin/python"
    parser.add_argument("--geoscd-python", type=Path,
                        default=sibling if sibling.is_file() else Path(sys.executable))
    args = parser.parse_args(argv)
    if not re.fullmatch(r"cuda:(0|[1-9][0-9]*)", args.device):
        parser.error("--device must be cuda:N, e.g. cuda:0")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().absolute())
    try:
        return compare(args)
    except KeyboardInterrupt:
        print("Alignment interrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
