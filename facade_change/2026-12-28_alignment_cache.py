"""Incremental four-method comparisons, with immutable evidence and a single current index."""
from __future__ import annotations

import csv
import importlib
import os
import tempfile
from collections import Counter
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from .alignment_session import IDENTITY, load_session
from .batch import batch_pairs
from .geoscd import GEOSCD_COMMIT
from .io import environment, finish_record, new_directory, read_json, run_record, sha256, write_json
from .pipeline import read_json_snapshot, require_digest

runner = importlib.import_module(".2026-12-27_align_all", __package__)
splits = importlib.import_module(".2026-12-28_split_review", __package__)
review = runner.review
DENSE = review.DENSE
METHODS = list(review.LABELS)


@contextmanager
def _lock(root):
    import fcntl

    root.mkdir(exist_ok=True, parents=True)
    with (root / ".alignment.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Alignment already running in {root}") from exc
        yield


def _point(link, destination):
    if link.exists() and not link.is_symlink():
        raise ValueError(f"Existing directory left untouched: {link}")
    temporary = link.with_name(f".{link.name}-{os.getpid()}")
    temporary.symlink_to(destination.relative_to(link.parent), target_is_directory=True)
    os.replace(temporary, link)


def select_review(root, record, manifest, data, pairs, rows, catalog, payload):
    """Reuse the reviewed session on repeated import. A new review changes metadata only."""
    review.validate_review(catalog, payload)
    base = root.parent.parent
    with _lock(base):
        if (base / "current").resolve() != root:
            raise ValueError("This report is no longer current. Select the current run or use --out.")
        key = record["config"]["review_sha256"]
        target = root.with_name(root.name.removesuffix("-run") + "-selected-" + key[:16])
        if target.exists():
            if read_json(target / "run.json")["config"] != record["config"]:
                raise ValueError("Saved review provenance differs")
            load_session(target)
        else:
            with tempfile.TemporaryDirectory(dir=base) as tmp:
                stage = Path(tmp) / target.name
                stage.mkdir()
                write_json(stage / "run.json", record)
                review.save_session(root, stage, record, manifest, data, pairs, rows, catalog, payload, quiet=True)
                stage.rename(target)
        _point(base / "selected", target)
        summary = read_json(target / "summary.json")
        print(f"Reviewed session: {base / 'selected'}")
        print(f"{summary['chosen']}/{summary['eligible_pairs']} chosen, {summary['excluded']} excluded, "
              f"{summary['pending']} pending")
        return 0


def _manifest(args):
    folder, _, data = splits.prepared_data(args.prepared, args.expect_split_sha256)
    images = []
    for row in data["images"]:
        if not row.get("temporal_eligible") or row.get("split") not in splits.PARTS:
            continue
        if not str(row["image_id"]).isascii() or not str(row["image_id"]).isdecimal():
            raise ValueError(f"Expected a numeric COCO ID: {row['image_id']}")
        images.append(dict(row, image_path=str((folder / row["image_path"]).resolve()),
                           original_split=row["split"]))
    prepared = dict(images=images, pairs=data["pairs"], preparation=dict(
        mode="prepared", pair_policy="first-anchor", manifest=str(folder / "manifest.json"),
        catalog_sha256=sha256(folder / "manifest.json"), split_file=str(folder / "split.json"),
        split_sha256=sha256(folder / "split.json")))
    pairs = batch_pairs(prepared, limit=0)
    if any(p.get("pair_policy", "first-anchor") != "first-anchor" for p in prepared["pairs"]):
        raise ValueError("Mixed prepared pair policies")
    used = {p[k] for p in pairs for k in ("reference_id", "source_id")}
    for row in tqdm(images, desc="Verify original RGB", unit="photo"):
        if row["image_id"] in used:
            require_digest(Path(row["image_path"]), row["sha256"], "Prepared photograph")
    return prepared, pairs


def _weights(args, base, tmp):
    checkpoint, config, vggt = runner.local_weights(args, base.parent, tmp)
    if checkpoint == "auto" or not config or not vggt.is_file():
        raise FileNotFoundError("Expected local LoFTR, LightGlue and VGGT files. Check --weights-dir.")
    adapter = importlib.import_module(".2026-12-21_lightglue", __package__)
    _, pins = adapter._local_files(config)
    return (checkpoint, config, vggt), {
        "sift": None, "loftr": sha256(checkpoint), DENSE: sha256(vggt),
        "superpoint_lightglue": [pins[n]["sha256"] for n in ("detector", "matcher")]}


def _signature(env, method, weight, device):
    # Reporting/UI changes do not affect a warp. Keep matcher and warp code and libraries pinned.
    names = ["io.py", "geometry.py"]
    names += ["geoscd.py"] if method == DENSE else ["alignment.py", "pipeline.py"]
    if method == "superpoint_lightglue":
        names.append("2026-12-21_lightglue.py")
    libraries = ["opencv-python-headless", "opencv-python", "numpy", "Pillow"]
    if method != "sift":
        libraries += ["torch", "torchvision"]
    if method == "loftr":
        libraries.append("kornia")
    return dict(code={n: env["source_sha256"][n] for n in names},
                packages={n: env["packages"].get(n) for n in libraries}, weights=weight,
                device="cpu" if method == "sift" else device, version=1)


def _compatible(child, method, signature):
    cfg = child["config"]
    matcher = child.get("matcher") or next((a["matcher"] for a in child.get("attempts", [])
                                           if a.get("matcher")), {})
    weight = None
    if method == DENSE:
        if (child["kind"] != "geoscd_geometry_pair" or cfg.get("resolution") != 518
                or child.get("upstream", {}).get("commit") != GEOSCD_COMMIT):
            return False
        weight = cfg.get("checkpoint_sha256")
    else:
        if child["kind"] != "pair_alignment" or cfg.get("method") != method:
            return False
        params = dict(max_side=1024, ransac_threshold=3., confidence=.4, max_canvas_pixels=50_000_000,
                      max_canvas_side=16000, quality_thresholds=dict(min_inliers=30, min_inlier_ratio=.2,
                      min_hull_fraction=.1, min_overlap_fraction=.2))
        if any(cfg.get(k) != v for k, v in params.items()):
            return False
        if method == "loftr":
            weight = matcher.get("checkpoint_sha256")
        if method == "superpoint_lightglue":
            weight = [matcher.get(n, {}).get("sha256") for n in ("detector", "matcher")]
    return cfg.get("seed") == 42 and _signature(child["environment"], method, weight, cfg["device"]) == signature


def _identity(images, pair):
    return tuple(tuple(images[str(pair[r + "_id"])][k] for k in IDENTITY) for r in ("reference", "source"))


def _load_source(root, signatures, wanted, cache):
    record, digest = read_json_snapshot(root / "run.json")
    config, index = record["config"], record["artifact_sha256"]
    if (record["kind"] != "alignment_comparison" or config["methods"] != METHODS
            or record["status"] not in ("completed_needs_review", "completed_with_issues")):
        raise ValueError(f"Expected a completed four-method comparison: {root}")
    require_digest(root / "results.csv", index["results.csv"], "Saved comparison")
    with (root / "results.csv").open(newline="", encoding="utf-8") as stream:
        results = list(csv.DictReader(stream))
    for item in results:
        m, status, path = item["method"], item["status"], item["path"]
        if not (review.available(m, status) or (status == "failed" and item["error"].startswith("ValueError:"))):
            continue
        if status == "failed" and (not path or path + "/run.json" not in index):
            continue
        prefix = "dense/geoscd" if m == DENSE else "homographies/" + m
        pid = item["pair_id"]
        allowed = {f"{prefix}/pair-{pid}", f"reused/{m}/pair-{pid}"}
        if (m not in METHODS or path not in allowed or (root / path).resolve() != root / path
                or (root / path).parent.parent.parent != root):
            raise ValueError(f"Unexpected cached pair path: {path}")
        child, child_hash = read_json_snapshot(root / path / "run.json")
        if child_hash != index[path + "/run.json"]:
            raise ValueError(f"Changed cached child: {path}")
        if status == "failed" and "observations" not in child:
            continue
        identity = tuple(tuple(child["observations"][r][k] for k in IDENTITY) for r in ("reference", "source"))
        pid = wanted.get(identity)
        if (not pid or (pid, m) in cache or not _compatible(child, m, signatures[m])
                or config.get("model_signatures", {}).get(m, signatures[m]) != signatures[m]):
            continue
        if status == "failed":
            if child["status"] != "failed" or child.get("error") != item["error"]:
                raise ValueError("Invalid cached failure")
        elif child["status"] != ("completed_rejected" if status == "rejected" else "completed_needs_review"):
            raise ValueError("Unexpected cached alignment state")
        files = {**child["artifact_sha256"], "run.json": child_hash}
        for name, value in files.items():
            if Path(name).name != name or (root / path / name).is_symlink() or index.get(f"{path}/{name}") != value:
                raise ValueError(f"Changed child index: {path}/{name}")
        cache[pid, m] = (root, item, files, config.get("quality") == runner.QUALITY_PROTOCOL)
    require_digest(root / "run.json", digest, "Saved comparison")
    return digest


def _reuse_rows(cache, out, index, complete):
    """Link immutable local evidence. Never copy RGB or change the source run's record."""
    rows = []
    previews = {}
    for root in {entry[0] for entry in cache.values()}:
        files = read_json(root / "run.json")["artifact_sha256"]
        for path in files:
            if path.startswith("previews/") and path.endswith("-overlay.jpg"):
                name = Path(path).name[11:-len("-overlay.jpg")]
                previews[root, name] = (path.removesuffix("-overlay.jpg"), files)
    for (pid, m), (root, item, files, scores) in tqdm(cache.items(), desc="Reuse alignments", unit="result"):
        path = f"reused/{m}/pair-{pid}"
        (out / path).mkdir(parents=True)
        for name, digest in files.items():
            origin = root / item["path"] / name
            require_digest(origin, digest, "Cached method evidence")
            os.link(origin, out / path / name)
            index[path + "/" + name] = digest
        row = dict(pair_id=pid, method=m, path=path, status=item["status"], error=item["error"])
        if review.available(m, row["status"]):
            row["diagnostics"] = read_json(out / path / "diagnostics.json")
            preview = previews.get((root, f"{item['pair_id']}-{m}"))
            if preview:
                prefix, hashes = preview
                dest = f"previews/{Path(prefix).name[:10]}-{pid}-{m}"
                (out / "previews").mkdir(exist_ok=True)
                for suffix in ("-overlay.jpg", "-residual.jpg"):
                    digest = hashes[prefix + suffix]
                    require_digest(root / (prefix + suffix), digest, "Saved reference preview")
                    os.link(root / (prefix + suffix), out / (dest + suffix))
                    index[dest + suffix] = digest
                with Image.open(out / (dest + "-overlay.jpg")) as image:
                    row.update(preview_prefix=dest, preview_size=image.size)
            if scores and pid in complete:
                row["quality"] = runner.saved_quality(item)
        rows.append(row)
    return rows


def _carry_decisions(session, wanted, cache, decisions):
    """Keep human ratings only for the same verified method evidence. Never promote a suggestion."""
    images = {str(r["image_id"]): r for r in session.manifest["images"]}
    with (session.path / "review.csv").open(newline="", encoding="utf-8") as stream:
        ratings = {(r["pair_id"], DENSE if r["method"] == "geoscd" else r["method"]): r
                   for r in csv.DictReader(stream)}
    for pair in session.pairs:
        pid = wanted.get(_identity(images, pair))
        if not pid or pid in decisions:
            continue
        if pair["review_status"] == "excluded" and any((pid, m) not in cache for m in METHODS):
            continue
        choice = dict(selected=None, excluded=pair["review_status"] == "excluded", usable=[], rejected=[], note="")
        for method in METHODS:
            rating = ratings[pair["pair_id"], method]
            hit = cache.get((pid, method))
            if not hit or hit[2]["run.json"] != rating["alignment_run_sha256"]:
                continue
            choice["note"] = rating["notes"]
            if rating["decision"] == "accept":
                choice["selected"] = method
            elif rating["decision"] == "reject":
                choice["rejected"].append(method)
            elif rating["manual_quality"] == "usable":
                choice["usable"].append(method)
        decisions[pid] = choice


def _carry_pending(root, wanted, cache, decisions):
    """Keep earlier reviewed choices even if the latest gallery has not yet been exported."""
    record = read_json(root / "run.json")
    if not record.get("review_sha256"):
        return
    path, = root.glob("*-carried-review.json")
    payload, digest = read_json_snapshot(path)
    if digest != record["review_sha256"]:
        raise ValueError("Carried review changed")
    path, = root.glob("*-manifest.json")
    manifest, digest = read_json_snapshot(path)
    if digest != record["config"]["manifest_sha256"]:
        raise ValueError("Alignment manifest changed")
    images = {str(r["image_id"]): r for r in manifest["images"]}
    for pair in batch_pairs(manifest, limit=0):
        pid = wanted.get(_identity(images, pair))
        if not pid:
            continue
        choice = payload["decisions"][pair["pair_id"]]
        kept = {m for m in METHODS if (pid, m) in cache and cache[pid, m][0] == root}
        if choice["selected"] not in kept:
            choice["selected"] = None
        if len(kept) != len(METHODS):
            choice["excluded"] = False
        for field in ("usable", "rejected"):
            choice[field] = [m for m in choice.get(field, []) if m in kept]
        if choice["selected"] or choice["excluded"] or choice["usable"] or choice["rejected"] or choice["note"]:
            decisions[pid] = choice


def _compute(args, manifest, out, pairs, missing, weights, index):
    """Only submit missing pair/method combinations to the existing CUDA runners."""
    checkpoint, config, vggt = weights
    todo = {pid: [m for m in methods if m != DENSE] for pid, methods in missing.items()}
    todo = {pid: methods for pid, methods in todo.items() if methods}
    rows = []
    if todo:
        batch = out / "homographies"
        methods = [m for m in review.HOMOGRAPHIES if any(m in names for names in todo.values())]
        setup = args.setup_matchers and any(m != "sift" for m in methods)
        with runner.matcher_sources() if setup else nullcontext():
            runner.run_batch(manifest, batch, methods=methods, device=args.device,
                             checkpoint=checkpoint, lightglue_config=config, preload_matchers=setup,
                             pairs=[pid.replace("-", ":") for pid in todo], limit=0, pending_methods=todo)
        record = read_json(batch / "run.json")
        require_digest(batch / "results.json", record["artifact_sha256"]["results.json"], "New alignments")
        rows.extend(dict(r, path="homographies/" + r["path"]) for r in read_json(batch / "results.json"))
        index.update({"homographies/" + k: v for k, v in record["artifact_sha256"].items()})
    dense = [p for p in pairs if DENSE in missing[p["pair_id"]]]
    if dense:
        results = runner.dense_rows(args, manifest, out, dense, vggt, partial=True)
        rows.extend(results)
        if any(r["status"] == "computed_needs_review" for r in results):
            index.update({"dense/" + k: v for k, v in read_json(out / "dense/run.json")["artifact_sha256"].items()})
    return rows


def _execute(args, base, data, pairs, tmp):
    weights, digests = _weights(args, base, tmp)
    env = environment()
    signatures = {m: _signature(env, m, digests[m], args.device) for m in METHODS}
    images = {str(row["image_id"]): row for row in data["images"]}
    wanted = {_identity(images, pair): pair["pair_id"] for pair in pairs}
    if len(wanted) != len(pairs):
        raise ValueError("Ambiguous duplicate observation pair")
    current, selected = base / "current", base / "selected"
    for link in (current, selected):
        if ((link.exists() and not link.is_symlink()) or
                (link.is_symlink() and link.resolve(strict=True).parent != base / ".versions")):
            raise ValueError(f"Unmanaged output left intact: {link}")
    cache, decisions, sources, sessions = {}, {}, {}, []
    if current.is_symlink():
        root = current.resolve(strict=True)
        sources[str(root)] = _load_source(root, signatures, wanted, cache)
        if not selected.is_symlink():
            _carry_pending(root, wanted, cache, decisions)
    for path in (selected if selected.is_symlink() else None, args.reuse_session):
        if path is None:
            continue
        session = load_session(path)
        record = read_json(session.path / "run.json")
        if record["kind"] != "reviewed_alignment_selection":
            raise ValueError("Reuse requires an exported four-method selection")
        root = Path(record["config"]["source_run"]).resolve()
        if str(root) not in sources:
            sources[str(root)] = _load_source(root, signatures, wanted, cache)
        if sources[str(root)] != record["config"]["source_run_sha256"]:
            raise ValueError("Source comparison changed since manual review")
        _carry_decisions(session, wanted, cache, decisions)
        sessions.append(dict(path=str(session.path), sha256=sha256(session.path / "run.json")))
    missing = {pid: [m for m in METHODS if (pid, m) not in cache] for pid in wanted.values()}
    counts = Counter(m for methods in missing.values() for m in methods)
    chosen = sum(r["selected"] is not None for r in decisions.values())
    print(f"{len(pairs)} first-anchor pairs. Reusable decisions: {chosen}.")
    for m in METHODS:
        print(f"{m:23} reuse {len(pairs) - counts[m]:4}  compute {counts[m]:4}")
    if args.plan_only:
        print("Plan only. No inference or report created.")
        return 0
    prep = data["preparation"]
    if current.is_symlink() and not counts:
        previous = read_json(current / "run.json")
        cfg = previous["config"]
        if (cfg.get("prepared_split_sha256") == prep["split_sha256"]
                and cfg.get("prepared_manifest_sha256") == prep["catalog_sha256"]
                and cfg.get("quality") == runner.QUALITY_PROTOCOL
                and cfg.get("suggestions") == review.SUGGESTION_PROTOCOL
                and (not args.reuse_session or sessions[-1] in cfg.get("review_sources", []))):
            for name, digest in tqdm(previous["artifact_sha256"].items(), desc="Verify existing report", unit="file"):
                require_digest(current / name, digest, "Existing report")
            print(f"Unchanged. Comparison: {current.resolve() / 'comparison.html'}")
            if selected.is_symlink():
                print(f"Reviewed session: {selected.resolve()}")
            return 0
    gpu = runner.check_cuda(args.device) if any(m != "sift" for m in counts) else None
    stamp = datetime.now().strftime("%Y-%m-%d-%H%M%S-%f")
    out = new_directory(base / ".versions" / (stamp + "-run"))
    manifest = out / (stamp[:10] + "-manifest.json")
    write_json(manifest, data)
    if weights[1].parent == tmp:
        target = out / weights[1].name
        write_json(target, read_json(weights[1]))
        weights = (weights[0], target, weights[2])
    config = dict(manifest_sha256=sha256(manifest), device=args.device, split="all", limit=0,
                  methods=METHODS, quality=runner.QUALITY_PROTOCOL, suggestions=review.SUGGESTION_PROTOCOL,
                  prepared_split_sha256=prep["split_sha256"], prepared_manifest_sha256=prep["catalog_sha256"],
                  review_sources=sessions, reuse_sources=sources, model_signatures=signatures,
                  scheduled=dict(counts), setup_matchers=args.setup_matchers, geoscd_python=str(args.geoscd_python))
    record = run_record("alignment_comparison", config)
    record["gpu"] = gpu
    write_json(out / "run.json", record)
    print(f"Run: {out}", flush=True)
    try:
        index = {}
        complete = {pid for pid, methods in missing.items() if not methods and
                    len({(cache[pid, m][0], cache[pid, m][1]["pair_id"]) for m in METHODS}) == 1}
        rows = _reuse_rows(cache, out, index, complete)
        rows.extend(_compute(args, manifest, out, pairs, missing, weights, index))
        require_digest(manifest, config["manifest_sha256"], "Alignment manifest")
        require_digest(Path(prep["split_file"]), prep["split_sha256"], "Prepared split")
        require_digest(Path(prep["manifest"]), prep["catalog_sha256"], "Prepared manifest")
        payload = None
        if decisions:
            catalog = review.candidates(pairs, rows, index, config["manifest_sha256"])
            for pid in wanted.values():
                decisions.setdefault(pid, dict(selected=None, excluded=False, usable=[], rejected=[], note=""))
            payload = dict(schema=catalog["schema"], key=catalog["key"], decisions=decisions)
            review_path = out / (stamp[:10] + "-carried-review.json")
            write_json(review_path, payload)
            record["review_sha256"] = sha256(review_path)
        rc = runner.publish(out, out, record, pairs, data["images"], rows, index, initial_review=payload)
        for name, digest in index.items():
            if record["artifact_sha256"].get(name) != digest:
                raise ValueError(f"Changed alignment artifact during publication: {name}")
        _point(current, out)
        if selected.is_symlink():
            selected.unlink()  # The old immutable selection remains available by its original path.
        return rc
    except (Exception, KeyboardInterrupt) as exc:
        finish_record(out, record, "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", str(exc))
        raise


def align_prepared(args):
    data, pairs = _manifest(args)
    base = (args.out or Path(data["preparation"]["manifest"]).parent.parent / "alignment").resolve()
    with tempfile.TemporaryDirectory() as tmp:
        with nullcontext() if args.plan_only else _lock(base):
            return _execute(args, base, data, pairs, Path(tmp))
