"""One local comparison of registered homographies and dense GeoSCD geometry."""
from __future__ import annotations

import argparse
import csv
import gc
import importlib
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
from statistics import fmean

from PIL import Image
from tqdm import tqdm

from .batch import batch_pairs, comparison_counts, comparison_page, run_batch
from .data import EXTENSIONS
from .io import finish_record, new_directory, read_json, run_record, sha256, write_json
from .pipeline import ALIGNMENT_METHODS, read_json_snapshot, require_digest
from .preparation import temporal_pairs, validate_partitions

review = importlib.import_module(".2026-12-27_alignment_review", __package__)
DENSE = review.DENSE
SPLITS = ("train", "val", "test")
METRICS = {"coverage": "Cover↑", "directional_chamfer_px": "DCh(px)↓", "edge_f1_3px": "F1@3↑",
           "gradient_ncc": "GradNCC↑", "ssim": "SSIM↑", "rgb_diff": "RGB-DIFF↓"}
QUALITY_PROTOCOL = dict(grid="native reference", support="intersection of all completed outputs including warnings",
                        aggregation="mean by pair within building, then mean across buildings",
                        edge="Gaussian 5x5 sigma 1, Sobel 3x3, Canny L2 50/100, 4px interior",
                        chamfer="symmetric L2 + 1px per 22.5 degrees, 8 unsigned bins",
                        edge_f1_radius_px=3, gradient="Pearson correlation of Sobel magnitudes",
                        appearance="benchmark native RGB-DIFF and support-weighted RGB SSIM",
                        interpretation="alignment diagnostics, no ground-truth correspondences")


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
                "matcher": {"path": str(lg), "sha256": adapter.ARXIV_MATCHER_SHA256},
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


def dense_rows(args, manifest, out, pairs, vggt, *, partial=False):
    """Run the existing VGGT entry point in its own Python environment after the batch."""
    import torch

    gc.collect()
    torch.cuda.empty_cache()
    dense = out / "dense"
    command = [str(args.geoscd_python), "-s", "-B", "-u", "-m", "facade_change", "geoscd",
               "--manifest", str(manifest),
               "--checkpoint", str(vggt), "--geoscd-root", str(args.geoscd_root),
               "--split", args.split, "--limit", str(args.limit), "--device", args.device,
               "--out", str(dense)]
    if partial:
        for pair in pairs:
            command.extend(["--pair", f"{pair['reference_id']}:{pair['source_id']}"])
    else:
        command.extend(["--comparison-run", str(out / "homographies")])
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


def prepare_gallery(root, out, pairs, images, rows, config, index):
    """Render saved warps in a common frame, optionally measuring their quality."""
    evaluator = importlib.import_module(".2026-12-21_alignment_evaluation", __package__)
    (out / "previews").mkdir(exist_ok=True)
    date = datetime.now().date().isoformat()
    by_id = {r["image_id"]: r["sha256"] for r in images}
    lookup = {(r["pair_id"], r["method"]): r for r in rows}
    desc = "Reference previews" if config.get("review_only") else "Alignment quality and previews"
    for pair in tqdm(pairs, desc=desc, unit="pair", dynamic_ncols=True):
        selected = {}
        for method in config["methods"]:
            row = lookup[pair["pair_id"], method]
            if review.available(method, row["status"]):
                selected[method] = row
        if not selected:
            continue
        expected = tuple(by_id[pair[role + "_id"]] for role in ("reference", "source"))
        render = {m: r for m, r in selected.items() if not r.get("preview_prefix")}
        for method, (overlay, residual) in evaluator.reference_previews(root, render, index, expected):
            prefix = f"previews/{date}-{pair['pair_id']}-{method}"
            overlay.save(out / f"{prefix}-overlay.jpg", quality=92)
            residual.save(out / f"{prefix}-residual.jpg", quality=92)
            selected[method].update(preview_prefix=prefix, preview_size=overlay.size)
        if config.get("review_only") or all("quality" in r for r in selected.values()):
            continue
        scores = evaluator.alignment_scores(root, selected, index, expected)
        for method, row in selected.items():
            coverage = row["diagnostics"]["overlap_fraction_of_reference_support"]
            row["quality"] = dict(scores[method], coverage=coverage)


def quality_summary(pairs, methods, rows):
    """Common columns exclude a pair for every method if any value is undefined."""
    buildings = {p["pair_id"]: p["building_id"] for p in pairs}
    groups = {name: {} for name in methods}
    for row in rows:
        quality = row.get("quality", {})
        if quality.get("common_pixels"):
            groups[row["method"]][row["pair_id"]] = quality
    shared = set.intersection(*(set(group) for group in groups.values()))
    summary = {"common_pairs": len(shared), "common_buildings": len({buildings[k] for k in shared}),
               "available": {}, "common": {}}
    for scope in ("available", "common"):
        for name, group in groups.items():
            ids = sorted(shared if scope == "common" else group)
            result = {"pairs": len(ids), "buildings": len({buildings[k] for k in ids}), "metric_pairs": {}}
            for metric in (*METRICS, "common_fraction"):
                values = defaultdict(list)
                for key in ids:
                    value = group[key][metric]
                    if value is None or (scope == "common" and any(g[key][metric] is None for g in groups.values())):
                        continue
                    values[buildings[key]].append(value)
                result["metric_pairs"][metric] = sum(map(len, values.values()))
                result[metric] = fmean(map(fmean, values.values())) if values else None
            summary[scope][name] = result
    return summary


def quality_tables(summary):
    counts, quality = summary["method_counts"], summary["quality"]
    total, shared = summary["eligible_pairs"], quality["common_pairs"]
    header = ["Method", "Computed/N", "Pass", "Warn", "Fail", "Unavail", "Scored", *METRICS.values()]
    note = ("Computed includes warnings. *GeoSCD has no homography gate. Equal weight per building. "
            "Counts in parentheses exclude undefined scores.")
    scopes = []
    if any(v["pairs"] != shared for v in quality["available"].values()) or not shared:
        scopes.append(("available", f"Available pairs per method | {shared}/{total} shared by all four"))
    if shared:
        area = next(iter(quality["common"].values()))["common_fraction"]
        scopes.append(("common", f"Same pairs and pixels | {shared}/{total} pairs, "
                       f"{quality['common_buildings']} buildings, {area:.1%} shared area"))
    for scope, title in scopes:
        lines = []
        for method, metrics in quality[scope].items():
            stats = counts[method]
            computed = (stats.get("computed_needs_review", 0) if method == DENSE
                        else stats["passed"] + stats["rejected"])
            line = [review.LABELS[method], f"{computed}/{total}", str(stats.get("passed", "-")),
                    str(stats.get("rejected", "-")), str(stats.get("failed", 0)),
                    str(stats.get("unavailable", 0)), str(metrics["pairs"])]
            for name in METRICS:
                value, n = metrics[name], metrics["metric_pairs"][name]
                cell = "-" if value is None else (f"{value:.1%}" if name == "coverage" else f"{value:.4f}")
                line.append(f"{cell} ({n})" if 0 < n < metrics["pairs"] else cell)
            lines.append(line)
        yield title, header, lines, note


def print_tables(tables):
    for title, header, lines, _ in tables:
        print(f"\n{title}")
        widths = [max(map(len, column)) for column in zip(header, *lines)]
        for row in (header, *lines):
            print("  ".join([row[0].ljust(widths[0]), *(s.rjust(w) for s, w in zip(row[1:], widths[1:]))]))
    for note in dict.fromkeys(table[-1] for table in tables if table[-1]):
        print(note, flush=True)


def report(out, pairs, images, rows, config, *, tables=(), review_html=""):
    """Keep actual inference devices and failures visible in a single per-pair table."""
    by_id = {r["image_id"]: r for r in images}
    lookup = {(r["pair_id"], r["method"]): r for r in rows}
    fields = ("pair_id split original_split building_id view_id reference_file source_file method "
              "selected_method device status gate_reasons").split() + [
                  *review.GATE_METRICS, "inlier_reprojection_median_px", "path", "error", "common_pixels",
                  "common_fraction", "compared_methods", "score_note", *METRICS,
                  "suggested_method", "suggestion_reason", "structure_rank_sum", "same_as"]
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
                writer.writerow({**pair, **row, **metrics, **row.get("quality", {}),
                                 "gate_reasons": " | ".join(metrics.get("quality_gate", {}).get("reasons", [])),
                                 "original_split": ref["original_split"],
                                 "reference_file": ref["file_name"], "source_file": src["file_name"],
                                 "device": device})
    comparison_page(out, pairs, config["methods"], rows, {}, tables=tables, review_html=review_html)


def publish(root, out, record, pairs, images, rows, index, *, initial_review=None):
    config = record["config"]
    methods = config["methods"]
    catalog = review.candidates(pairs, rows, index, config["manifest_sha256"])
    if initial_review is not None:
        decisions = review.validate_review(catalog, initial_review)
        catalog.update(initial_decisions=decisions, review_sha256=config.get("review_sha256") or record["review_sha256"])
        chosen = sum(d["selected"] is not None for d in decisions.values())
        print(f"Loaded review: {chosen}/{len(pairs)} chosen. You can edit these decisions in the gallery.")
    counts = comparison_counts(pairs, review.HOMOGRAPHIES, rows)["method_counts"]
    counts[DENSE] = dict(Counter(r["status"] for r in rows if r["method"] == DENSE))
    summary = dict(eligible_pairs=len(pairs), method_counts=counts, review_key=catalog["key"],
                   method_overlap=review.overlap(catalog["options"]))
    tables = list(review.overlap_tables(summary))
    prepare_gallery(root, out, pairs, images, rows, config, index)
    if config.get("quality") == QUALITY_PROTOCOL:
        summary["quality"] = quality_summary(pairs, methods, rows)
        summary["suggestions"] = review.add_suggestions(catalog, rows, index)
        tables = [*quality_tables(summary), *tables, review.suggestion_table(summary["suggestions"])]
    else:
        print("No saved quality metrics. Run --from-run without --review-only for suggestions.", flush=True)
    if root != out:
        for row in rows:
            if row.get("path"):
                row["path"] = Path(os.path.relpath(root / row["path"], out)).as_posix()
    report(out, pairs, images, rows, config, tables=tables, review_html=review.controls(catalog))
    write_json(out / "summary.json", summary)
    record["method_counts"] = counts
    issues = any(not review.available(r["method"], r["status"]) for r in rows)
    finish_record(out, record, "completed_with_issues" if issues else "completed_needs_review",
                  progress_desc="Verify alignment outputs")
    print(f"Comparison: {out / 'comparison.html'}", flush=True)
    print_tables(tables)
    return 2 if issues and not config.get("review_only") else 0


def saved_quality(item):
    quality = {k: float(item[k]) if item[k] else None for k in (*METRICS, "common_fraction")}
    quality.update(common_pixels=int(item["common_pixels"]), compared_methods=int(item["compared_methods"]))
    if item["score_note"]:
        quality["score_note"] = item["score_note"]
    return quality


def score_saved(args):
    """Read only a finished align-all run. Never replace its indexed artifacts."""
    root = args.from_run.resolve()
    digest = sha256(root / "run.json")
    original = read_json(root / "run.json")
    if (original["kind"] != "alignment_comparison"
            or original["status"] not in ("completed_needs_review", "completed_with_issues")):
        raise ValueError("--from-run requires a completed align-all directory")
    config = original["config"]
    old_run = config["methods"] == [*ALIGNMENT_METHODS, DENSE]
    if not old_run and config["methods"] != list(review.LABELS):
        raise ValueError("Unexpected methods in saved comparison")
    apply_review = args.review_file is not None and not args.review_only
    payload, legacy = None, False
    if args.review_file:
        payload, review_digest = read_json_snapshot(args.review_file)
        if not isinstance(payload, dict):
            raise ValueError("Expected an exported review JSON object")
        legacy = apply_review and old_run and payload.get("schema") == review.LEGACY_SCHEMA
    elif args.review_only and original.get("review_sha256"):
        carried, = root.glob("*-carried-review.json")
        payload, review_digest = read_json_snapshot(carried)
        if review_digest != original["review_sha256"]:
            raise ValueError("Carried review changed")
    index = original["artifact_sha256"]
    manifest, = root.glob("*-manifest.json")
    require_digest(manifest, config["manifest_sha256"], "Saved manifest")
    data = read_json(manifest)
    pairs = batch_pairs(data, limit=config["limit"], split=config["split"])
    require_digest(root / "results.csv", index["results.csv"], "Saved comparison")
    reuse_scores = args.review_only and not old_run and config.get("quality") == QUALITY_PROTOCOL
    rows = []
    with (root / "results.csv").open(encoding="utf-8", newline="") as stream:
        for item in csv.DictReader(stream):
            row = {key: item[key] for key in ("pair_id", "method", "status", "path", "error")}
            if old_run and not legacy and row["method"] == "cascade":
                continue
            if row["path"]:
                expected = ("dense/geoscd" if row["method"] == DENSE else "homographies/" + row["method"])
                if row["path"] != f"{expected}/pair-{row['pair_id']}" and not (
                        config.get("prepared_split_sha256") and
                        row["path"] == f"reused/{row['method']}/pair-{row['pair_id']}"):
                    raise ValueError("Unexpected saved pair directory")
            if review.available(row["method"], row["status"]):
                for name in ("run.json", "diagnostics.json", "overlay_preview.jpg", "residual_preview.jpg",
                             "gallery.html"):
                    filename = row["path"] + "/" + name
                    require_digest(root / filename, index[filename], "Saved alignment")
                row["diagnostics"] = read_json(root / row["path"] / "diagnostics.json")
            if reuse_scores and review.available(row["method"], row["status"]):
                row["quality"] = saved_quality(item)
            rows.append(row)
    suffix = "reviewed" if apply_review else "review" if args.review_only else "quality"
    target = args.out or root.parent / (datetime.now().strftime("%Y-%m-%d-%H%M%S-%f-") + suffix)
    if target.resolve().is_relative_to(root):
        raise ValueError("Save the new report outside the original run")
    require_digest(root / "run.json", digest, "Saved comparison record")
    source = dict(source_run=str(root), source_run_sha256=digest, manifest_sha256=config["manifest_sha256"])
    if apply_review:
        catalog = review.candidates(pairs, rows, index, config["manifest_sha256"], legacy=legacy)
        record = run_record("reviewed_alignment_selection", dict(source, review_sha256=review_digest,
                                                                 review_key=catalog["key"]))
    elif args.review_only:
        gallery = dict(source, review_only=True, methods=list(review.LABELS), device=config["device"])
        if payload is not None:
            gallery["review_sha256"] = review_digest
        if reuse_scores:
            gallery.update(quality=QUALITY_PROTOCOL, suggestions=review.SUGGESTION_PROTOCOL)
        record = run_record("alignment_review_gallery", gallery)
    else:
        record = run_record("alignment_quality", dict(config, **source, methods=list(review.LABELS),
                                                     quality=QUALITY_PROTOCOL,
                                                     suggestions=review.SUGGESTION_PROTOCOL))
    if apply_review and not args.out and config.get("prepared_split_sha256"):
        cache = importlib.import_module(".2026-12-28_alignment_cache", __package__)
        return cache.select_review(root, record, manifest, data, pairs, rows, catalog, payload)
    out = new_directory(target)
    write_json(out / "run.json", record)
    try:
        if apply_review:
            return review.save_session(root, out, record, manifest, data, pairs, rows, catalog, payload)
        return publish(root, out, record, pairs, data["images"], rows, index, initial_review=payload)
    except KeyboardInterrupt:
        finish_record(out, record, "interrupted", "User interrupted alignment reporting")
        raise
    except Exception as exc:
        finish_record(out, record, "failed", str(exc))
        raise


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
                  python=sys.executable, setup_matchers=args.setup_matchers, quality=QUALITY_PROTOCOL,
                  suggestions=review.SUGGESTION_PROTOCOL,
                  methods=list(review.LABELS), geoscd_python=str(args.geoscd_python))
    record = run_record("alignment_comparison", config)
    record["gpu"] = gpu
    write_json(out / "run.json", record)
    try:
        checkpoint, lightglue_config, vggt = local_weights(args, root, out)
        batch = out / "homographies"
        with matcher_sources() if args.setup_matchers else nullcontext():
            run_batch(manifest, batch, methods=review.HOMOGRAPHIES, device=args.device,
                      checkpoint=checkpoint, lightglue_config=lightglue_config,
                      split=args.split, limit=args.limit, preload_matchers=args.setup_matchers)
        batch_record = read_json(batch / "run.json")
        require_digest(manifest, config["manifest_sha256"], "Comparison manifest")
        require_digest(batch / "results.json", batch_record["artifact_sha256"]["results.json"], "Batch")
        rows = [dict(r, path="homographies/" + r["path"]) for r in read_json(batch / "results.json")]
        dense = dense_rows(args, manifest, out, pairs, vggt)
        require_digest(manifest, config["manifest_sha256"], "Comparison manifest")
        rows.extend(dense)
        index = {"homographies/" + k: v for k, v in batch_record["artifact_sha256"].items()}
        if any(r["status"] == "computed_needs_review" for r in dense):
            artifacts = read_json(out / "dense/run.json")["artifact_sha256"]
            index.update({"dense/" + k: v for k, v in artifacts.items()})
        return publish(out, out, record, pairs, data["images"], rows, index)
    except KeyboardInterrupt:
        finish_record(out, record, "interrupted", "User interrupted comparison")
        raise
    except Exception as exc:
        finish_record(out, record, "failed", str(exc))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(prog="facade workflow prepare align-all", allow_abbrev=False,
                                     description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-dir", type=Path, help="Contains train/, val/, test/ and *-selection.csv")
    source.add_argument("--from-run", type=Path, help="Score or review a completed align-all run without inference")
    source.add_argument("--inspect-split", type=Path, help="Inspect a prepared dataset and compare local manifests")
    source.add_argument("--prepared", type=Path, help="Align a frozen prepared dataset incrementally")
    parser.add_argument("--workspace", type=Path, help="Parent of data, pipeline_full_tests and pipeline_full")
    parser.add_argument("--freeze-split", type=Path, help="Save a reviewed building split exported by --inspect-split")
    parser.add_argument("--expect-split-sha256", help="Check the exact source split before opening it")
    parser.add_argument("--reuse-session", type=Path, help="Reuse compatible results from a reviewed pilot")
    parser.add_argument("--plan-only", action="store_true", help="Print missing work for --prepared without inference")
    parser.add_argument("--review-only", action="store_true", help="Rebuild previews and reuse saved scores")
    parser.add_argument("--review-file", type=Path,
                        help="With --review-only, preload decisions for editing. Alone, create a reviewed session.")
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
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.inspect_split:
        if not args.workspace:
            parser.error("--inspect-split requires --workspace")
        allowed = {"--inspect-split", "--workspace", "--freeze-split", "--expect-split-sha256"}
        if any(a.split("=")[0] not in allowed for a in argv if a.startswith("--")):
            parser.error("Split review does not take alignment options")
    elif args.freeze_split or args.workspace:
        parser.error("--freeze-split and --workspace require --inspect-split")
    if (args.plan_only or args.reuse_session) and not args.prepared:
        parser.error("--plan-only and --reuse-session require --prepared")
    if args.expect_split_sha256 and not (args.inspect_split or args.prepared):
        parser.error("--expect-split-sha256 requires --inspect-split or --prepared")
    if args.prepared and (args.catalog or args.limit or args.split != "all" or args.pair_policy != "first-anchor"):
        parser.error("--prepared uses all first-anchor pairs from the reviewed manifest")
    if (args.review_only or args.review_file) and not args.from_run:
        parser.error("--review-only and --review-file require --from-run")
    allowed = ("--from-run", "--out", "--review-only", "--review-file")
    if args.from_run and any(arg.split("=")[0] not in allowed for arg in argv if arg.startswith("--")):
        parser.error("--from-run uses the recorded selection. Only --out and review options are allowed.")
    if not re.fullmatch(r"cuda:(0|[1-9][0-9]*)", args.device):
        parser.error("--device must be cuda:N, e.g. cuda:0")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().absolute())
    try:
        if args.inspect_split:
            return importlib.import_module(".2026-12-28_split_review", __package__).inspect_split(args)
        if args.prepared:
            return importlib.import_module(".2026-12-28_alignment_cache", __package__).align_prepared(args)
        return score_saved(args) if args.from_run else compare(args)
    except KeyboardInterrupt:
        print("Alignment interrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
