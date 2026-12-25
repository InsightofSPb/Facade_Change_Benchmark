"""GEO-007. Offline, private S1 frame and GEO-004 / CD-009 round trip."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from scripts.real_eval.robustness_common import atomic_npz
from .agentic.runner import complete_run
from .history_features import Fingerprints, digest
from .io import load_rgb, write_json

review = importlib.import_module(".2026-12-21_geo_review", __package__)
cd = importlib.import_module(".2026-12-21_registration", __package__)
s1 = importlib.import_module("scripts.real_eval.2026-12-16_s1_check")
read, require = review._read, review._require
KIND = "geo_native_exchange"
STATES = ("approved", "denied", "unknown")


def _authorized(args, registry, inputs):
    """Intersect the frozen manifest with the last known decision before opening media."""
    doc = read(args.media_manifest)
    ledger = read(args.permissions)
    review.geo._fields(ledger, {"schema", "media_sha256", "decisions"}, "permissions")
    require(ledger["schema"] == "geo-007-permissions-v1"
            and ledger["media_sha256"] == inputs["media_manifest"]
            and isinstance(ledger["decisions"], list), "Permission manifest mismatch")
    history = {row["image_id"]: {} for row in doc["observations"]}
    limit = review.instant(args.as_of)
    for entry in ledger["decisions"]:
        review.geo._fields(entry, {"image_id", "analysis", "display", "decided_at",
                                   "reviewer", "evidence"}, "decision")
        require(entry["image_id"] in history and entry["analysis"] in STATES
                and entry["display"] in STATES and review.geo._text(entry["reviewer"])
                and review.geo._text(entry["evidence"]), "Invalid decision")
        stamp = review.instant(review.utc(entry["decided_at"]))
        dates = history[entry["image_id"]]
        require(stamp not in dates, "Conflicting decisions at the same instant")
        dates[stamp] = entry

    selected, rights, seen = [], {}, {}
    for row in doc["observations"]:
        image = row["image_id"]
        dates = history[image]
        current = max((t for t in dates if t <= limit), default=None)
        entry = dates.get(current, {})
        key = row["registry_id"]
        require(key in registry and row["rights"] in STATES
                and seen.setdefault(image, row) == row, "Invalid or conflicting media identity")
        reason = None
        if registry[key]["split"] == "test":
            reason = "test_withheld"
        elif row["rights"] != "approved":
            reason = "media_not_approved"
        elif not entry:
            reason = "permission_after_cutoff" if dates else "missing_permission"
        elif entry["analysis"] != "approved":
            reason = "analysis_" + entry["analysis"]
        else:
            selected.append(row)
        rights[image] = dict(registry_id=key, analysis=entry.get("analysis", "unknown"),
                             display=entry.get("display", "unknown"), reason=reason,
                             decided_at=entry.get("decided_at"), evidence_sha256=digest(entry))
    empty_export = not rights and args.mapillary_run and args.image_id.startswith("mapillary:")
    require(args.image_id in rights or empty_export, "Unknown requested image")
    return dict(doc, observations=selected), rights


def _mapillary_receipts(args, manifest, rights, inputs, fp, scratch):
    """Verify only analysis-authorized rows, before GEO-004 opens the media root."""
    expected = {r["image_id"]: r for r in manifest["observations"]
                if r["image_id"].startswith("mapillary:")}
    if not expected:
        return {}
    receipts = {}
    for i, (directory, decision) in enumerate(args.mapillary_receipt):
        root, path = Path(directory), Path(decision)
        image = read(path)["image_id"]
        require(image in rights and image.startswith("mapillary:") and image not in receipts,
                "Unknown or conflicting Mapillary receipt")
        if image not in expected:
            continue
        # An individual export has an unambiguous producer even when two media.json
        # files have identical bytes. A combined manifest carries each original row.
        if len(rights) == 1:
            require(args.media_manifest == root / "media.json"
                    and args.media_root == root / "media", "Mapillary producer mismatch")
        row = expected[image]
        export = dict(manifest, observations=[row])
        require(digest(read(root / "media.json")) == digest(export),
                "Mapillary media binding mismatch")
        run_hash = fp.add(root / "run.json")
        inputs[image + "/run"] = run_hash
        inputs[image + "/review"] = fp.add(path)

        # GEO-006 checks the original decision, source, ledger, indexed bytes and
        # file_verified event, then reproduces the approved artifacts offline.
        media = importlib.import_module(".2026-12-23_geo_mapillary_media", __package__)
        replay = scratch / f"{scratch.name}-receipt-{i}"
        media.run(argparse.Namespace(
            registry_run=args.registry_run, mapillary_run=args.mapillary_run, as_of=args.as_of,
            media_review=path, media_replay=root, media_file=None, out=replay))
        require(read(replay / "run.json")["replay_run_sha256"] == run_hash
                and digest(read(replay / "media.json")) == digest(export),
                "Mapillary replay mismatch")
        proof = read(replay / "provenance.json")
        receipt = proof["receipt"]
        require(review.instant(receipt["received_at"]) <= review.instant(args.as_of),
                "Mapillary file after cutoff")
        receipts[image] = dict(
            image_id=image, source_ref=proof["source_ref"], representation=proof["representation"],
            captured_at=proof["captured_at"], metadata_available_at=proof["metadata_available_at"],
            file_received_at=receipt["received_at"], file_sha256=receipt["sha256"],
            receipt_sha256=digest(receipt), media_run_sha256=run_hash, as_of=args.as_of,
            replayed_at=read(root / "run.json").get("replayed_at"))

    for image in expected.keys() - receipts.keys():
        rights[image]["reason"] = "missing_mapillary_receipt"
    manifest["observations"] = [r for r in manifest["observations"]
                                if not rights[r["image_id"]]["reason"]]
    return receipts


class _UnassignedFrame:
    """S1's load_image interface for an observation outside all dataset partitions."""

    def __init__(self, path, image_id, categories):
        self.path, self.image_id, self.categories = path, image_id, categories

    def load_image(self, image_id):
        require(image_id == self.image_id, "S1 image mismatch")
        rgb, opaque = load_rgb(self.path)
        return rgb, np.zeros(opaque.shape, dtype=np.uint16), opaque


def _native(args, path, identity, categories):
    split = identity["split"]
    if split is None:
        # PreparedData only admits assigned TRAIN/VAL. Preserve the registry's null.
        data = _UnassignedFrame(path, args.image_id, categories)
        return s1._frame_arrays(data, args.image_id, None, {})

    from .dataset_setup import _crop_index

    require(split in ("train", "val") and identity["building_id"], "Invalid S1 split")
    folder = args.out / "dataset"
    folder.mkdir()
    with Image.open(path) as image:
        width, height = image.size
    row = dict(identity, width=width, height=height, image_path=str(path), file_name=path.name,
               metadata_status=identity["link_status"], training_role="diagnostic")
    write_json(folder / "manifest.json", {"images": [row], "categories": categories})
    write_json(folder / "coco.json", {
        "categories": categories, "annotations": [],
        "images": [{"id": args.image_id, "width": width, "height": height}]})
    _crop_index(folder, [row], 512, 448)
    write_json(folder / "dataset.json", dict(
        kind="semantic_crop_index", evaluation_scope="diagnostic", crop_size=512,
        source_coco="coco.json", manifest="manifest.json", crops="semantic_crops.jsonl",
        split=str(args.registry_run / "inputs/split.json")))
    selection = dict(dataset=folder, image_id=args.image_id, split=split, valid_mask=None)
    state = {}
    frame = s1._selected_frame(selection, s1.Cache(args.out / "cache"), state)
    require(state["categories"] == categories, "Prepared S1 channel order mismatch")
    return frame


def _frame(args, registry, observations, rights, ontology, fp):
    matches = [(o, f) for o in observations for f in o["frames"]
               if f["image_id"] == args.image_id and f.get("rights") == "approved"
               and f["eligible_by_time"] and not o["reasons"]
               and set(f["reasons"]) <= {"one_year_only", "same_pass", "same_year_alternative"}]
    if not matches:
        return None, None
    require(len(matches) == 1, "Ambiguous S1 observation")
    obs, frame = matches[0]
    key, = obs["registry_ids"]
    owner = registry[key]
    identity = {k: frame[k] for k in (*review.FRAME, "source_ref", "wall_candidate_id")}
    identity.update(registry_id=key, building_id=owner["building_id"], split=owner["split"],
                    link_status=owner["link_status"],
                    side=obs["side"], segment=obs["segment"], group_id=obs["group_id"],
                    provenance=obs["provenance"], permission=rights[args.image_id],
                    registry_sha256=fp.add(args.registry_run / "registry.json"), as_of=args.as_of)
    path = review._file(args.media_root, frame["path"])
    fp.add(path, frame["sha256"])
    mapping = ontology["category_to_channel"]
    categories = s1.report._ontology(ontology["categories"], mapping)
    require(all(type(c["id"]) is int and c["id"] >= 0 for c in categories)
            and all(type(m["category_id"]) is int for m in mapping), "Invalid S1 category IDs")
    native = _native(args, path, identity, categories)
    require(not native["valid"].any() and not native["packed"].any(), "Unexpected labels")
    binding = dict(identity, shape=list(native["rgb"].shape), known_pixels=0,
                   rgb_sha256=s1.hash_array(native["rgb"]), categories=categories,
                   category_to_channel=mapping, ontology_sha256=s1.digest([categories, mapping]))
    return binding, native


def _prediction(root, frame, expected, config, fp):
    """Validate a saved NPZ against the current frame, independently of array dimensions."""
    path = root / "prediction.npz"
    fp.add(path, expected)
    with np.load(path, allow_pickle=False) as archive:
        require(sorted(archive.files) == ["binding", "covered", "predictions", "scores"],
                "Unexpected prediction arrays")
        require(np.array_equal(archive["binding"], _binding(frame)), "Wrong prediction binding")
        shape = tuple(frame["shape"][:2])
        names = [c["name"] for c in frame["categories"]]
        require([(c["category_id"], c["name"], c["channel"]) for c in config["head"]]
                == [(c["id"], c["name"], i) for i, c in enumerate(frame["categories"])],
                "Wrong prediction channels")
        native = s1.worker.validate_prediction(dict(
            scores=archive["scores"], class_names=names, score_kind=config["score_kind"]), shape)
        _, mask, _ = s1.semantic_prediction(native, [], "fixed", config["confidence"])
        covered, predicted = archive["covered"], archive["predictions"]
        require(covered.dtype == bool and covered.shape == shape and covered.all()
                and predicted.dtype == bool and np.array_equal(mask, predicted),
                "Wrong native prediction grid or mask")


def _binding(frame):
    # The array travels with the scores even if two regions have identical pixels.
    return np.frombuffer(bytes.fromhex(digest(frame)), dtype=np.uint8)


def _check_cd(args, selected, inputs, fp):
    """Check CD-009's selected roles and native child evidence, beyond the two file pins."""
    from .batch import _bind_child

    root = args.cd_manifest.parent
    batch = read(args.cd_manifest)
    config, index = batch["config"], batch["artifact_sha256"]
    require(len(selected) == 1 and config["pairs"] == selected
            and all(config[k] == value for k, value in inputs.items())
            and config["methods"] == ["sift"] and config["alignment"]["device"] == "cpu"
            and batch["config_sha256"] == digest(config), "CD selection or direction mismatch")
    pair, = selected
    results = review._file(root, "results.json")
    fp.add(results, index["results.json"])
    row, = read(results)
    require(row["path"] == "sift/pair-000001", "Unexpected CD child")
    prefix = row["path"] + "/"
    child = {k[len(prefix):]: v for k, v in index.items() if k.startswith(prefix)}
    for path, checksum in child.items():
        fp.add(review._file(root, prefix + path), checksum)
    _bind_child(root, row, child, pair, inputs, None)
    projected = cd.registration([row], config, selected, ["sift"])
    require(projected == read(args.cd_results), "CD projection mismatch")


def _audit(registry, observations, report, summary, rights):
    """Count buildings once. Independent dates use GEO-004 pass representatives per view."""
    views = defaultdict(lambda: defaultdict(set))
    discovered = {entry["registry_id"] for entry in rights.values()}
    for source in summary["comparison"].values():
        if source:
            discovered.update(source["raw_ids"])
    for obs in observations:
        discovered.update(obs["registry_ids"])
        for f in obs["frames"]:
            if "pass_context_sha256" in f:
                key, = obs["registry_ids"]
                view = (f["wall_candidate_id"], obs["side"], tuple(obs["segment"]))
                views[key][view].add(review._bounds(f["captured_at"])[0].year)
    rows, inspect, another = [], [], []
    by_building = defaultdict(list)
    for pair in report["pairs"]:
        by_building[pair["registry_id"]].append(pair)
    eligible = set(summary["stages"]["approved_media"]["ids"])
    for building in report["buildings"]:
        key = building["registry_id"]
        pairs = by_building[key]
        years = max(map(len, views[key].values()), default=0)
        if any(p["potential_overlap"] and p["decision"] == "pending" for p in pairs):
            inspect.append(key)
        if years == 1 and not pairs:
            another.append(key)
        rows.append(dict(building, building_id=registry[key]["building_id"],
                         split=registry[key]["split"], discovered=key in discovered,
                         eligible_media=key in eligible,
                         independent_years=years, pair_ids=[p["pair_id"] for p in pairs],
                         review=[p["decision"] for p in pairs],
                         assessments=[m["status"] for p in pairs for m in p["methods"]]))
    counts = dict(discovered=len(discovered), eligible_media=len(eligible),
                  independent_dates=sum(r["independent_years"] >= 2 for r in rows),
                  paired=summary["stages"]["paired"]["count"],
                  assessed=summary["stages"]["registered"]["count"])
    for decision in ("pending", "confirmed", "rejected"):
        counts[decision] = sum(decision in r["review"] for r in rows)
    summary.update(discovered=counts["discovered"], independent_dates=counts["independent_dates"],
                   inspect=inspect, needs_another_image=another)
    return {"counts": counts, "buildings": rows, "permissions": rights,
            "counts_are_lower_bounds": summary["counts_are_lower_bounds"]}


def _process(args, journal, folder):
    fp = Fingerprints()
    parent, rows = review._registry(args.registry_run, fp)
    registry = {row["registry_id"]: row for row in rows}
    inputs = {k: fp.add(getattr(args, k)) for k in ("media_manifest", "permissions")}
    journal.record.update(parent=parent, input_sha256=inputs)
    manifest, rights = _authorized(args, registry, inputs)
    receipts = _mapillary_receipts(args, manifest, rights, inputs, fp, folder.parent)
    gated = args.out / "authorized.json"
    review.mp._save(journal, fp, gated.name, manifest)
    if args.cd_manifest:
        inputs["cd_manifest"] = fp.add(args.cd_manifest, args.cd_sha256[0])
        inputs["cd_results"] = fp.add(args.cd_results, args.cd_sha256[1])

    # The unmodified GEO-004 reader owns source checks, pass grouping, reviews and CD import.
    options = {k: getattr(args, k) for k in (
        "registry_run", "media_root", "as_of", "archive_summary", "commons_run",
        "mapillary_run", "cd_manifest", "cd_results", "reviews")}
    review.run(argparse.Namespace(**options, media_manifest=gated, method=["sift"], out=folder))
    record, contract = review.commons._checked_run(
        folder, review.KIND, ("observations.json", "review.json", "pairs.json", "summary.json"), fp)
    summary = dict(record["summary"])
    observed, report = read(folder / "observations.json"), read(folder / "review.json")
    if not rights:
        # A late GEO-006 import can legitimately export an empty manifest.
        require(any(f["image_id"] == args.image_id for o in observed for f in o["frames"]),
                "Unknown requested image")
        summary["reason"] = "no_approved_media"
    elif rights[args.image_id]["reason"]:
        summary["reason"] = rights[args.image_id]["reason"]
    inputs["geo_run"] = fp.add(folder / "run.json")
    audit = _audit(registry, observed, report, summary, rights)
    sources = (__file__, review.__file__, s1.__file__, cd.__file__)
    code = {p.name: fp.add(p) for p in map(Path, sources)}
    binding = dict(parent=parent, as_of=args.as_of, source_sha256=code,
                   pairs_sha256=contract["pairs_sha256"],
                   regions=[p["review_context_sha256"] for p in report["pairs"]])
    config = s1.synthetic_config()
    ontology = config
    if args.ontology:
        inputs["ontology"] = fp.add(args.ontology)
        ontology = read(args.ontology)
    frame, native = _frame(args, registry, observed, rights, ontology, fp)
    if receipts:
        audit["mapillary_receipts"] = receipts
        # Bind the selected S1 image and both CD roles, including a non-S1 thumbnail.
        used = {f["image_id"] for o in observed for f in o["frames"] if f.get("pair_ids")}
        used.add(args.image_id)
        active = {image: receipts[image] for image in receipts if image in used}
        if active:
            binding["mapillary_receipts"] = active
        if frame and active:
            frame["mapillary_receipts"] = active
            if args.image_id in receipts:
                evidence = receipts[args.image_id]
                frame["metadata_available_at"] = evidence["metadata_available_at"]
                frame["file_received_at"] = evidence["file_received_at"]
    prediction = None
    original = folder / "pairs.json"
    if args.prepared:
        require(frame is not None, "No authorized frame for readback")
        previous, frozen = review.commons._checked_run(
            args.prepared, KIND, ("summary.json", "frame.json", "audit.json"), fp)
        require(frozen == binding and previous["config"]["prepared"] is None
                and digest(read(args.prepared / "frame.json")) == digest(frame),
                "Changed frame or region")
        original = args.prepared / "geo/pairs.json"
        require(original.read_bytes() == (folder / "pairs.json").read_bytes(),
                "Changed GEO exchange")
        fp.add(original, binding["pairs_sha256"])
        inputs["prepared"] = fp.add(args.prepared / "run.json")
        prediction = previous["summary"]["prediction_sha256"]
        require(previous["config"]["procedural"] == bool(prediction)
                and previous["artifact_sha256"].get("prediction.npz") == prediction,
                "Missing or inconsistent prediction digest")
        if prediction:
            _prediction(args.prepared, frame, prediction, config, fp)

    cd_ready = False
    if frame and summary["pairs"] == 1:
        selected, cd_inputs = cd.read_candidates(original, args.media_root)
        pair, = selected
        region, = report["pairs"]
        exported = review._export_frame(frame)
        same_frame = any(review._export_frame(pair[role]) == exported
                         for role in ("reference", "source"))
        cd_ready = same_frame and all(region[k] == frame[k] for k in (
            "registry_id", "wall_candidate_id", "side", "segment"))
        if args.cd_results and cd_ready:
            _check_cd(args, selected, cd_inputs, fp)
    require(not args.cd_results or cd_ready, "Expected one pair in the selected frame region")

    journal.contract(binding)
    if frame:
        if args.procedural:
            arrays, metadata = s1.state(native["rgb"], {"mode": "fixed"}, s1.direct,
                                        config, frame["rgb_sha256"])
            arrays["binding"] = _binding(frame)
            prediction = atomic_npz(args.out / "prediction.npz", arrays)
            _prediction(args.out, frame, prediction, config, fp)
            journal.event("artifact_saved", path="prediction.npz", sha256=prediction,
                          synthetic=True, head=metadata["head"])
        if not args.prepared and frame["split"] is None:
            # No partition to offer to PreparedData. Preserve the actual S1 frame instead.
            checksum = atomic_npz(args.out / "frame.npz", native)
            fp.add(args.out / "frame.npz", checksum)
            journal.event("artifact_saved", path="frame.npz", sha256=checksum)
    summary.update(image_id=args.image_id, s1_frame=frame is not None, cd_ready=cd_ready,
                   prediction_sha256=prediction, procedural=prediction is not None,
                   pairs_sha256=binding["pairs_sha256"])
    for name, value in (("frame", frame), ("audit", audit), ("summary", summary)):
        review.mp._save(journal, fp, name + ".json", value)
    fp.verify()
    folder.rename(args.out / "geo")
    return summary


def run(args):
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "out"}
    mask = os.umask(0o077)
    try:
        journal = review.geo.RunStore(args.out, config)
    finally:
        os.umask(mask)
    journal.record.update(kind=KIND, actual_http_requests=0, seed=0)
    try:
        # A stale region or native artifact must not publish a successful GEO-004 return.
        with TemporaryDirectory(dir=args.out) as scratch:
            summary = _process(args, journal, Path(scratch) / "geo")
        complete_run(journal, "completed", summary=summary)
        return summary
    except BaseException as exc:
        complete_run(journal, "failed", error=str(exc))
        raise
    finally:
        journal.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("registry-run", "media-root", "media-manifest", "permissions", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("archive-summary", "commons-run", "mapillary-run", "reviews",
                 "cd-manifest", "cd-results", "prepared", "ontology"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--mapillary-receipt", nargs=2, action="append", default=[],
                        metavar=("GEO006_RUN", "MEDIA_REVIEW"),
                        help="Checked GEO-006 export and original review, once per image")
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--procedural", action="store_true", help="Run the synthetic S1 control")
    parser.add_argument("--cd-sha256", nargs=2, metavar=("RUN", "REGISTRATION"))
    args = parser.parse_args(argv)
    if args.mapillary_receipt and not args.mapillary_run:
        parser.error("--mapillary-receipt requires --mapillary-run")
    if not (args.ontology or args.procedural or args.prepared):
        parser.error("Supply --ontology for preflight, --procedural or --prepared")
    if args.procedural and (args.prepared or args.ontology):
        parser.error("Use --procedural only for a new S1 control")
    if any((args.cd_manifest, args.cd_results, args.cd_sha256)) and not all(
            (args.cd_manifest, args.cd_results, args.cd_sha256, args.prepared)):
        parser.error("CD readback requires --prepared, --cd-manifest, --cd-results and --cd-sha256")
    try:
        args.as_of = review.utc(args.as_of)
        for k, value in vars(args).items():
            if isinstance(value, Path):
                setattr(args, k, value.expanduser().resolve())
        args.mapillary_receipt = [[str(Path(p).expanduser().resolve()) for p in pair]
                                  for pair in args.mapillary_receipt]
        roots = [args.registry_run, args.media_root, args.prepared, args.commons_run,
                 args.mapillary_run, args.cd_manifest and args.cd_manifest.parent]
        roots.extend(Path(root) for root, _ in args.mapillary_receipt)
        if args.out.exists() or any(p and args.out.is_relative_to(p) for p in roots):
            parser.error("Choose a fresh output directory outside inputs")
        with redirect_stdout(sys.stderr):
            summary = run(args)
    except (ValueError, KeyError, TypeError, IndexError, OSError, RuntimeError,
            AttributeError, OverflowError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"GEO-007: {exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
