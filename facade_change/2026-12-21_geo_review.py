"""GEO-004. Prepare possible common views and review frozen CD diagnostics offline."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .agentic.runner import complete_run
from .data import normalized_name
from .geometry import expanded_canvas
from .history_features import Fingerprints, _inside, digest
from .io import sha256, write_json

mp = importlib.import_module(".2026-12-21_geo_mapillary", __package__)
commons, geo = mp.commons, mp.geo
utc, instant = mp.utc, mp.instant
KIND = "geo_wall_review"
FRAME = ("image_id", "captured_at", "available_at", "path", "sha256")
MEASURES = ("source_to_reference", "quality_passed", "overlap_pixels", "reference_pixels",
            "source_inlier_hull_fraction", "reference_inlier_hull_fraction")
AXES = ("building", "wall", "common_region")


def _read(path):
    return mp.decode(path.read_bytes())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _registry(root, fp):
    parent, rows = commons._registry(root, fp)
    inputs = root / "inputs"
    split = inputs / "split.json"
    owners = geo._assignments(_read(split)) if "split_sha256" in parent["snapshot"] else {}
    actual = geo.inventory(_read(inputs / "buildings.geojson"), _read(inputs / "area.geojson"),
                           owners, kgiop=_read(root / "request.json")["kgiop"])
    expected = rows, _read(root / "accounting.json"), _read(root / "summary.json")
    _require(digest(actual) == digest(expected), "Conflicting registry identities or geometry")
    return parent, rows


def _sources(args, parent, rows, fp):
    # The only Mapillary transport constructed here is the frozen Replay reader.
    settings = argparse.Namespace(registry_run=args.registry_run, as_of=args.as_of,
                                  archive_summary=args.archive_summary,
                                  commons_run=args.commons_run, replay=args.mapillary_run,
                                  capture=False, example=False, **dict.fromkeys(mp.LIMITS))
    contract, replay, original = mp._inputs(settings, parent, rows, fp)
    keys = {row["registry_id"] for row in rows}
    sources = dict(contract["baselines"])
    hashes = mp._digests(parent, contract["snapshot_sha256"], sources)
    for name, source in sources.items():
        _require(name in ("commons", "archive"), "Unknown discovery source")
        for field in ("raw_ids", "eligible_ids", "incomplete_ids"):
            ids = source[field]
            _require(ids == sorted(set(ids) & keys), "Invalid typed ID in discovery baseline")
        _require(set(source["eligible_ids"]) <= set(source["raw_ids"]), "Invalid eligible set")
    statuses = {key: {"commons": None, "mapillary": None, "archive": None} for key in keys}
    observed = []
    if "archive" in sources:
        archive = sources["archive"]
        for key in keys:
            statuses[key]["archive"] = (
                "partial" if key in archive["incomplete_ids"] else
                "reach_only" if key in archive["raw_ids"] else "searched_no_matches")
    if args.commons_run:
        root = args.commons_run
        for b in _read(root / "buildings.json"):
            state = b["commons_status"]
            if b["incomplete"] and b["links"]:
                state = "partial"
            statuses[b["registry_id"]]["commons"] = state
        # A plan has no candidate links. Metadata-only reports retain full discovery.
        client = None
        if args.media_manifest and sources["commons"]["raw_ids"]:
            candidates, client, _ = commons._frozen_metadata(
                root, parent, rows, args.as_of, fp, mp._check_files)
            # File availability and a timely building link must meet on the same page.
            # Keep Mapillary's original baselines intact for the summary check below.
            eligible = set()
            for candidate in candidates:
                if candidate["availability"]["eligible_by_cutoff"]:
                    owners, _ = client.at_cutoff(candidate)
                    eligible.update(owners)
            sources["commons"] = {**sources["commons"], "eligible_ids": sorted(eligible)}
        else:
            candidates = _read(root / "candidates.json")
        observed.extend(_commons_observations(candidates, hashes["commons"], client))
    else:
        # A saved comparison is not a substitute for a supplied Commons run.
        sources.pop("commons", None)
    if replay:
        queries, manifest, hits, groups, buildings, summary = [
            _read(replay.root / name) for name in mp.OUTPUTS]
        _require(all(set(q["registry_ids"]) <= keys for q in queries), "Unknown query owner")
        rebuilt = mp._account(rows, queries, hits, contract["settings"])
        _require(digest(rebuilt) == digest((buildings, groups)), "Mapillary group mismatch")
        check = mp._summary(queries, manifest, hits, groups, buildings, original)
        _require(digest(check) == digest(summary), "Mapillary summary mismatch")
        hashes["mapillary"] = fp.add(replay.root / "run.json")
        sources["mapillary"] = {k: check["comparison"]["mapillary"][k]
                                for k in ("raw_ids", "eligible_ids", "incomplete_ids")}
        for b in buildings:
            statuses[b["registry_id"]]["mapillary"] = b["mapillary_status"]
        observed.extend(_mapillary_observations(hits, groups, buildings, hashes["mapillary"]))
    comparison = mp._comparison(keys, sources)
    return statuses, observed, comparison, hashes


def _observation(provider, group, owners, frames, provenance, side="unknown", segment=None):
    return {"provider": provider, "group_id": group, "registry_ids": sorted(owners),
            "side": side, "segment": segment, "ring": segment[1] if segment else None,
            "frames": frames, "provenance": provenance, "confidence": None,
            "confidence_basis": None, "reasons": []}


def _date(value):
    if value["precision"] == "timestamp":
        return value["start"]
    if value["start"]:
        return {"start": value["start"] + "T00:00:00Z", "end": value["end"] + "T23:59:59.999999Z"}
    return None


def _commons_observations(candidates, source, client=None):
    seen = set()
    for c in candidates:
        image = "commons:" + c["candidate_id"]
        _require(image not in seen and c["reasons"], "Duplicate or unlinked Commons revision")
        seen.add(image)
        frame = {"image_id": image, "captured_at": _date(c["capture_date"]),
                 "capture_precision": c["capture_date"]["precision"],
                 "published_at": _date(c["publication_date"]),
                 "publication_precision": c["publication_date"]["precision"],
                 "available_at": c["availability"]["first_known_available_at"],
                 "camera": c["coordinates"], "reported_sha1": c["reported_sha1"],
                 "warnings": c["warnings"], "availability": c["availability"]}
        proof = {"run_sha256": source, "requests": c["metadata_requests"],
                 "queries": c["reasons"], "version_timestamp": c["version_timestamp"]}
        # Keep all queries and warnings above for audit. Only timely evidence can
        # identify a provider frame, assign a side or veto a pair in a media run.
        if client is None:
            owners, conflict = c["reasons"], "conflicting_metadata" in c["warnings"]
        else:
            owners, conflict = client.at_cutoff(c)
        obs = _observation("commons", image, owners, [frame], proof)
        if conflict:
            obs["reasons"].append("conflicting_metadata")
        if c["publication_date"]["raw"] is not None and not frame["published_at"]:
            obs["reasons"].append("uncertain_publication")
        if not c["metadata_known_by_cutoff"]:
            obs["reasons"].append("metadata_after_cutoff")
        yield obs


def _mapillary_observations(hits, groups, buildings, source):
    by_id = {h["image_id"]: h for h in hits}
    _require(len(by_id) == len(hits), "Duplicate Mapillary image identity")
    links = {(b["registry_id"], link["image_id"]): link
             for b in buildings for link in b["links"]}

    def frame(key, number):
        hit = by_id[number]
        fields = ("captured_at", "capture_precision", "published_at", "availability_basis",
                  "reason", "links")
        return {**{k: hit[k] for k in fields}, "image_id": "mapillary:" + number,
                "available_at": hit["first_known_available_at"], "hint": links.pop((key, number)),
                "camera": {k: hit[k] for k in ("camera_position", "heading", "camera_type")}}

    for g in groups:
        key = g["registry_id"]
        frames = [frame(key, number) for number in g["image_ids"]]
        # The raw pass spans all pages. Resolve its side from the checked GEO-003 links
        # before attaching media, so eligible frames without pixels still count.
        sides = {f["hint"]["side"] for f in frames if f["hint"]["eligible_by_cutoff"]}
        side = sides.pop() if len(sides) == 1 else "unknown"
        yield _observation("mapillary", "mapillary:" + digest(g), [key], frames,
                           {"run_sha256": source, "original_group": g}, side, g["segment"])
    # Keep unresolved hypotheses, including frames with no usable heading.
    for key, number in sorted(links):
        link = links[key, number]
        if link["reason"] != "outside_buffer":
            obs = _observation("mapillary", "unresolved:" + digest([key, number]), [key],
                               [frame(key, number)], {"run_sha256": source})
            obs["reasons"].append(link["reason"])
            yield obs


def _bounds(value):
    if value is None:
        return None
    if isinstance(value, str):
        start = end = instant(utc(value))
    else:
        geo._fields(value, {"start", "end"}, "inclusive interval")
        start, end = (instant(utc(value[k])) for k in ("start", "end"))
    _require(start <= end, "Reversed time interval")
    return start, end


def _export_frame(frame):
    exported = {key: frame[key] for key in FRAME}
    for key in ("captured_at", "available_at"):
        value = frame[key]
        if isinstance(value, dict):
            exported[key] = {bound: utc(value[bound]) for bound in ("start", "end")}
        else:
            exported[key] = utc(value)
    return exported


def _time_reasons(frame, cutoff):
    capture, publication, available = (
        _bounds(frame.get(k)) for k in ("captured_at", "published_at", "available_at"))
    reasons = []
    if not capture:
        reasons.append("unknown_capture")
    elif capture[0].year != capture[1].year:
        reasons.append("uncertain_year")
    if not available:
        reasons.append("unknown_availability")
    for name, bounds in (("capture", capture), ("publication", publication),
                         ("availability", available)):
        if bounds and bounds[1] > cutoff:
            reasons.append(name + "_after_cutoff")
        if bounds and name != "capture" and capture and capture[1] > bounds[0]:
            reasons.append("capture_not_established_before_" + name)
    return reasons


def _file(root, relative):
    path = _inside(root, relative)
    _require("\\" not in relative and path.relative_to(root).as_posix() == relative
             and path.is_file(), "Expected a regular file directly under the local root")
    return path


def _segment(row, segment, side):
    _require(side in ("unknown", "courtyard", "street"), "Unknown side")
    if segment is None:
        return
    _require(isinstance(segment, list) and len(segment) == 3
             and all(type(i) is int and i >= 0 for i in segment), "Invalid segment")
    part, ring, edge = segment
    parts = mp._parts(row)
    _require(part < len(parts) and ring < len(parts[part])
             and edge < len(parts[part][ring]) - 1
             and not (ring and side == "street"), "Segment does not fit target geometry")


def _local_frame(row, local, manifest_hash):
    image, key = row["image_id"], row["registry_id"]
    _require(geo._text(image[6:]) and geo._text(row.get("group_id")),
             "Expected a local image and original pass ID")
    group = "local:" + row["group_id"]
    if group not in local:
        local[group] = _observation("local", group, [key], [], {"manifest_sha256": manifest_hash})
    obs = local[group]
    _require(obs["registry_ids"] == [key], "Conflicting building for local pass")
    frame = {k: row.get(k) for k in ("image_id", "camera", "captured_at", "published_at",
                                      "available_at", "side", "segment")}
    value = frame["captured_at"]
    frame["capture_precision"] = ("interval" if isinstance(value, dict) else
                                  "timestamp" if value else "unknown")
    obs["frames"].append(frame)
    return frame


def _provider_frame(row, index):
    matches = [(o, f) for o, f in index[row["image_id"]]
               if row["registry_id"] in o["registry_ids"]]
    _require(len(matches) == 1, "Unknown or conflicting provider image and building")
    obs, frame = matches[0]
    _require(row["source_ref"] == obs["provenance"]["run_sha256"]
             and row.get("group_id", obs["group_id"]) == obs["group_id"]
             and "camera" not in row, "Provider provenance mismatch")
    for name in ("captured_at", "published_at", "available_at"):
        if name in row:
            _require(_bounds(row[name]) == _bounds(frame[name]), "Provider date mismatch")
    side, segment = row["side"], row["segment"]
    if obs["provider"] == "mapillary":
        _require((obs["side"], obs["segment"]) == (side, segment),
                 "Mapillary segment or side substitution")
    else:
        obs.update(side=side, segment=segment, ring=segment[1] if segment else None)
    return frame


def _attach_media(args, registry, observations, hashes, fp):
    if not args.media_manifest:
        return
    hashes["media_manifest"] = fp.add(args.media_manifest)
    doc = _read(args.media_manifest)
    geo._fields(doc, {"schema", "approved", "registry_sha256", "snapshot_sha256",
                      "as_of", "observations"}, "media manifest")
    _require(doc["schema"] == "geo-004-media-v1" and doc["approved"] is True
             and doc["registry_sha256"] == hashes["registry"]
             and doc["snapshot_sha256"] == hashes["snapshot"]
             and utc(doc["as_of"]) == args.as_of and isinstance(doc["observations"], list),
             "Unapproved media or mismatched registry, snapshot or cutoff")
    index = defaultdict(list)
    for obs in observations:
        for frame in obs["frames"]:
            index[frame["image_id"]].append((obs, frame))
    local, seen, identities = {}, {}, {}
    for row in sorted(doc["observations"], key=digest):
        geo._fields(row, {"image_id", "registry_id", "side", "segment", "wall_candidate_id",
                          "source_ref", "rights", "path", "sha256"}, "media observation",
                    {"group_id", "captured_at", "published_at", "available_at", "camera"})
        image, key = row["image_id"], row["registry_id"]
        side, segment = row["side"], row["segment"]
        _require(key in registry and geo._text(image) and geo._text(row["source_ref"])
                 and row["rights"] in ("approved", "unknown", "denied")
                 and (row["wall_candidate_id"] is None or geo._text(row["wall_candidate_id"])),
                 "Invalid media identity, rights or registry ID")
        _segment(registry[key], segment, side)
        if image in seen:
            previous, frame = seen[image]
            _require(digest(previous) == digest(row), "Conflicting image ID")
            frame["repeat_count"] = frame.get("repeat_count", 1) + 1
            continue
        if image.startswith("local:"):
            identity = (key, row["sha256"])
            _require(identities.setdefault(row["source_ref"], identity) == identity,
                     "Conflicting local source identity")
            frame = _local_frame(row, local, hashes["media_manifest"])
        else:
            frame = _provider_frame(row, index)
        if row["rights"] == "approved":
            path = _file(args.media_root, row["path"])
            _require(geo._text(row["sha256"]) and re.fullmatch("[0-9a-f]{64}", row["sha256"]),
                     "Missing media SHA-256")
            fp.add(path, row["sha256"])
            if frame.get("reported_sha1"):
                with path.open("rb") as stream:
                    sha1 = hashlib.sha1()
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        sha1.update(block)
                _require(sha1.hexdigest() == frame["reported_sha1"].lower(),
                         "Commons revision bytes mismatch")
        frame.update({k: row[k] for k in ("path", "sha256", "rights", "source_ref",
                                         "wall_candidate_id")})
        seen[image] = row, frame
    observations.extend(local.values())


def _order(frame):
    return normalized_name(Path(frame["path"]).name), frame["sha256"], frame["image_id"]


def _at_cutoff(obs, limit):
    """Keep the full audit, but infer the view only from dated evidence at the cutoff."""
    current = []
    for frame in obs["frames"]:
        frame["reasons"] = _time_reasons(frame, limit)
        frame["eligible_by_time"] = not frame["reasons"]
        if frame["eligible_by_time"]:
            current.append(frame)
    if obs["provider"] == "local":
        # A wholly withheld pass can still report its original view for the audit.
        frames = current or obs["frames"]
        views = {(f["side"], tuple(f["segment"] or ())) for f in frames}
        if len(views) == 1:
            segment = frames[0]["segment"]
            obs.update(side=frames[0]["side"], segment=segment,
                       ring=segment[1] if segment else None)
        elif current:
            obs["reasons"].append("ambiguous_view")
    walls = {f.get("wall_candidate_id") for f in current} - {None}
    if len(walls) > 1:
        obs["reasons"].append("ambiguous_wall")
    return current


def _candidates(observations, limit):
    owners, copies = defaultdict(set), defaultdict(list)
    for obs in observations:
        for f in _at_cutoff(obs, limit):
            owners[f["image_id"]].update(obs["registry_ids"])
        for f in obs["frames"]:
            if f.get("rights") == "approved":
                copies[f["sha256"]].append((obs, f))
    for items in copies.values():
        if len(items) == 1:
            continue
        # A typed identity conflict is an integrity error even on a withheld file.
        _require(len({k for o, _ in items for k in o["registry_ids"]}) == 1,
                 "Conflicting registry IDs for identical media")
        current = [(o, f) for o, f in items if f["eligible_by_time"]]
        views = {(o["side"], tuple(o["segment"] or ()), f["wall_candidate_id"],
                  _bounds(f["captured_at"])) for o, f in current}
        if len(views) > 1:
            for _, f in current:
                f["copy_conflict"] = True
                f["reasons"].append("conflicting_copy_metadata")
    for obs in observations:
        if any(len(owners[f["image_id"]]) > 1 for f in obs["frames"] if f["eligible_by_time"]):
            obs["reasons"].append("ambiguous_building")
        if obs["side"] == "unknown" or obs["segment"] is None:
            obs["reasons"].append("unknown_side_or_segment")
        obs["reasons"] = sorted(set(obs["reasons"]))
        for f in obs["frames"]:
            if "rights" not in f:
                f["reasons"].append("metadata_only")
            elif f["rights"] != "approved":
                f["reasons"].append("rights_not_approved")
            if not f.get("wall_candidate_id"):
                f["reasons"].append("no_wall_hypothesis")
            if not f["reasons"] and not obs["reasons"]:
                yield obs, f


def _passes(candidates):
    """A shared frame links entire passes, including through a chain of copies."""
    members, groups = defaultdict(list), defaultdict(set)
    for obs, frame in candidates:
        members[obs["group_id"]].append((obs, frame))
        groups[frame["sha256"]].add(obs["group_id"])
    while members:
        _, pending = members.popitem()
        connected = []
        while pending:
            obs, frame = pending.pop()
            connected.append((obs, frame))
            for group in groups.pop(frame["sha256"], ()):
                pending.extend(members.pop(group, ()))
        connected.sort(key=lambda item: _order(item[1]))
        original = {}
        for index, (_, frame) in enumerate(connected):
            first = original.setdefault(frame["sha256"], frame["image_id"])
            if first != frame["image_id"]:
                frame["duplicate_of"] = first
                frame["reasons"].append("duplicate_bytes")
            elif index:
                frame["reasons"].append("same_pass")
        yield connected


def _exchange(observations, registry_hash, cutoff):
    views = defaultdict(list)
    for members in _passes(_candidates(observations, instant(cutoff))):
        obs, frame = members[0]
        frame["pass_context_sha256"] = digest([
            {"group_id": o["group_id"], "source_ref": f["source_ref"],
             "image_id": f["image_id"], "sha256": f["sha256"], "camera": f["camera"],
             "side": o["side"], "segment": o["segment"],
             "courtyard": f.get("hint", {}).get("courtyard")} for o, f in members])
        key = (obs["registry_ids"][0], frame["wall_candidate_id"], obs["side"],
               tuple(obs["segment"]))
        views[key].append(frame)

    pairs = []
    for (key, wall, _, _), frames in sorted(views.items()):
        # Same first-anchor protocol as preparation.prepare_dataset.
        by_year = defaultdict(list)
        for frame in sorted(frames, key=_order):
            by_year[_bounds(frame["captured_at"])[0].year].append(frame)
        years = sorted(by_year)
        # Frames of a pass and equal-year alternatives were ordered by name and SHA.
        anchor, *alternatives = by_year[years[0]]
        for other in alternatives:
            other["reasons"].append("same_year_alternative")
        if len(years) == 1:
            anchor["reasons"].append("one_year_only")
        for year in years[1:]:
            for later in by_year[year]:
                _require(_bounds(anchor["captured_at"])[1] < _bounds(later["captured_at"])[0],
                         "Unordered capture intervals")
                pair_id = f"p{len(pairs) + 1}"
                pair = {"pair_id": pair_id, "registry_id": key, "wall_candidate_id": wall}
                for role, image in (("reference", anchor), ("source", later)):
                    pair[role] = _export_frame(image)
                    image.setdefault("pair_ids", []).append(pair_id)
                pairs.append(pair)
    return {"schema": "geo-cd-pairs-v1", "registry_sha256": registry_hash, "as_of": cutoff,
            "pairs": sorted(pairs, key=lambda row: row["pair_id"])}


def _validate_result(row):
    geo._fields(row, {"pair_id", "method", "status", "reason", *MEASURES}, "CD method")
    status, passed = row["status"], row["quality_passed"]
    _require(status in ("completed", "unavailable", "failed") and geo._text(row["method"]),
             "Invalid CD method or status")
    if status != "completed":
        _require(geo._text(row["reason"]) and all(row[k] is None for k in MEASURES),
                 "A failed or unavailable method needs a reason and null measurements")
        return

    # A measured rejection is still a completed method, with a reason and its native fit.
    _require(type(passed) is bool, "Invalid method quality")
    _require(geo._text(row["reason"]) or (passed and row["reason"] is None),
             "Invalid method reason")
    pixels, overlap = row["reference_pixels"], row["overlap_pixels"]
    _require(type(pixels) is int and pixels > 0, "Invalid reference pixels")
    _require(type(overlap) is int and 0 < overlap <= pixels, "Invalid overlap pixels")
    for name in ("source_inlier_hull_fraction", "reference_inlier_hull_fraction"):
        _require(mp._number(row[name], 0, 1), "Invalid inlier hull fraction")
    matrix = row["source_to_reference"]
    _require(isinstance(matrix, list) and len(matrix) == 3 and all(
        isinstance(r, list) and len(r) == 3 and all(type(x) in (int, float) for x in r)
        for r in matrix), "Expected a 3x3 native source_to_reference matrix")
    values = np.asarray(matrix, dtype=float)
    _require(np.isfinite(values).all() and np.linalg.matrix_rank(values) == 3,
             "Invalid or singular native matrix")


def _check_native(row, pair, root):
    """Read only the approved native headers. No EXIF rotation, warp or scoring."""
    def shape(role):
        with Image.open(_file(root, pair[role]["path"])) as image:
            return image.height, image.width

    if row["reference_pixels"] is not None:
        height, width = shape("reference")
        _require(row["reference_pixels"] <= height * width, "Exceeds native reference area")
        if row["quality_passed"]:
            expanded_canvas((height, width), shape("source"), row["source_to_reference"])


def _read_registration(args, checksum, hashes, fp):
    """Bind the diagnostic batch to this exchange before reading its method outcomes."""
    manifest = args.cd_manifest
    hashes["cd_manifest"] = fp.add(manifest)
    run = _read(manifest)
    _require(isinstance(run, dict) and run.get("kind") == "diagnostic_registration_batch",
             "Invalid CD batch kind")
    terminal = ("diagnostic_completed_needs_review", "diagnostic_completed_with_issues")
    _require(run.get("status") in terminal, "Invalid CD batch status")
    config = run.get("config")
    _require(isinstance(config, dict) and config.get("pairs_sha256") == checksum,
             "CD pair digest mismatch in config.pairs_sha256")
    # The pair digest already binds the registry and cutoff. Check any explicit copies too.
    if "registry_sha256" in config:
        _require(config["registry_sha256"] == hashes["registry"], "CD registry mismatch")
    if "as_of" in config:
        _require(config["as_of"] == args.as_of, "CD cutoff mismatch")

    name = args.cd_results.relative_to(manifest.parent).as_posix()
    path = _file(manifest.parent, name)
    index = run.get("artifact_sha256")
    _require(isinstance(index, dict) and geo._text(index.get(name)), "Missing CD artifact digest")
    hashes["cd_results"] = fp.add(path, index[name])
    _require(hashes["cd_results"] == run.get("registration_sha256"),
             "CD registration_sha256 mismatch")
    doc = _read(path)
    geo._fields(doc, {"schema", "pairs_sha256", "results"}, "CD registration")
    _require(doc["schema"] == "geo-cd-registration-v1" and doc["pairs_sha256"] == checksum
             and isinstance(doc["results"], list), "CD pair digest or schema mismatch")
    selected = None
    if "methods" in config:
        names = config["methods"]
        _require(isinstance(names, list) and all(map(geo._text, names))
                 and len(set(names)) == len(names), "Invalid CD method list")
        selected = set(names)
    return doc["results"], selected


def _diagnostics(args, by_id, checksum, hashes, fp):
    results, methods = defaultdict(dict), set(args.method)
    _require(all(map(geo._text, methods)), "Empty method ID")
    if args.cd_results:
        rows, selected = _read_registration(args, checksum, hashes, fp)
        if selected is not None:
            methods.update(selected)
        for row in rows:
            _validate_result(row)
            key, method = row["pair_id"], row["method"]
            _require(selected is None or method in selected, "Undeclared CD method")
            _require(key in by_id and method not in results[key], "Unknown or duplicate CD row")
            _check_native(row, by_id[key], args.media_root)
            results[key][method] = row
            methods.add(method)
    for key in by_id:
        for method in methods - results[key].keys():
            results[key][method] = {"pair_id": key, "method": method, "status": "pending",
                                    "reason": "missing_result", **dict.fromkeys(MEASURES)}
    return {key: [rows[m] for m in sorted(rows)] for key, rows in results.items()}


def _reviews(args, pairs, observed, checksum, hashes, fp):
    by_id = {p["pair_id"]: p for p in pairs}
    methods = _diagnostics(args, by_id, checksum, hashes, fp)
    evidence = {}
    if args.reviews:
        hashes["reviews"] = fp.add(args.reviews)
        doc = _read(args.reviews)
        geo._fields(doc, {"schema", "pairs_sha256", "reviews"}, "independent reviews")
        _require(doc["schema"] == "geo-004-reviews-v1" and doc["pairs_sha256"] == checksum
                 and isinstance(doc["reviews"], list), "Review pair digest or schema mismatch")
        for item in doc["reviews"]:
            geo._fields(item, {"pair_id", "reference_sha256", "source_sha256", *AXES},
                        "pair review", {"review_context_sha256", "reviewer", "independent",
                                        "basis", "region", "risks"})
            key = item["pair_id"]
            _require(key in by_id and key not in evidence, "Unknown or duplicate review")
            for role in ("reference", "source"):
                _require(item[role + "_sha256"] == by_id[key][role]["sha256"],
                         "Review media substitution")
            _require(all(item[k] in ("confirmed", "rejected", "pending") for k in AXES)
                     and isinstance(item.get("risks", []), list)
                     and all(map(geo._text, item.get("risks", []))), "Invalid review decision")
            if "review_context_sha256" in item:
                binding = item["review_context_sha256"]
                _require(geo._text(binding) and re.fullmatch("[0-9a-f]{64}", binding),
                         "Invalid review_context_sha256")
            evidence[key] = item

    views = {f["image_id"]: (o, f) for o in observed for f in o["frames"] if f.get("pair_ids")}
    reviews = []
    for key, pair in by_id.items():
        frames = {role: views[pair[role]["image_id"]] for role in ("reference", "source")}
        view = frames["reference"][0]
        groups = {role: obs["group_id"] for role, (obs, _) in frames.items()}
        # CD can reuse the same pixel geometry even if the reviewed GEO hypothesis changed.
        context = digest({"pair": pair, "as_of": args.as_of, "registry": hashes["registry"],
                          "snapshot": hashes["snapshot"], "area": hashes["area"],
                          "passes": {role: f["pass_context_sha256"]
                                     for role, (_, f) in frames.items()}})
        item = evidence.get(key, {})
        invalid = None
        if item and item.get("review_context_sha256") != context:
            invalid = ("review_context_mismatch" if "review_context_sha256" in item
                       else "missing_review_context")
            item = {}
        independent = (item.get("independent") is True and geo._text(item.get("reviewer"))
                       and geo._text(item.get("basis")))
        decisions = {k: item[k] if independent else "pending" for k in AXES}
        if decisions["common_region"] == "confirmed" and not geo._text(item.get("region")):
            decisions["common_region"] = "pending"
        if "rejected" in decisions.values():
            decision, reason = "rejected", "independent_rejection"
        elif item.get("risks"):
            decision, reason = "pending", "unresolved_risks"
        elif all(v == "confirmed" for v in decisions.values()):
            decision, reason = "confirmed", "independent_review"
        else:
            decision, reason = "pending", invalid or "missing_independent_evidence"
        # A geometrically successful method cannot decide any of the three axes.
        potential = any(r.get("quality_passed") is True for r in methods[key])
        reviews.append({"pair_id": key, "registry_id": pair["registry_id"],
                        "review_context_sha256": context,
                        "side": view["side"], "segment": view["segment"], "groups": groups,
                        "wall_candidate_id": pair["wall_candidate_id"], "methods": methods[key],
                        "potential_overlap": potential, "evidence": item or None, **decisions,
                        "decision": decision, "reason": reason})
    return reviews


def _report(registry, statuses, observed, comparison, reviews):
    stages = defaultdict(lambda: defaultdict(set))
    reasons = defaultdict(set)
    for obs in observed:
        for key in obs["registry_ids"]:
            stages["observed"][key].add(obs["side"])
            reasons[key].update(obs["reasons"])
            for f in obs["frames"]:
                reasons[key].update(f["reasons"])
                if f["eligible_by_time"]:
                    stages["dated"][key].add(obs["side"])
                if f.get("rights") == "approved" and f["eligible_by_time"]:
                    stages["approved_media"][key].add(obs["side"])
                if f.get("pair_ids"):
                    stages["paired"][key].add(obs["side"])
    for row in reviews:
        key, side = row["registry_id"], row["side"]
        if any(method["status"] == "completed" for method in row["methods"]):
            stages["registered"][key].add(side)
        if row["potential_overlap"]:
            stages["potential_overlap"][key].add(side)
        if row["decision"] == "confirmed":
            stages["confirmed"][key].add(side)
        else:
            reasons[key].add(row["reason"])

    buildings = []
    for key, row in registry.items():
        if key not in stages["observed"]:
            reasons[key].add("no_observations")
        if statuses[key]["archive"] == "reach_only":
            reasons[key].add("archive_summary_only")
        buildings.append({"registry_id": key, "addressless": not row["addresses"],
                          "sources": statuses[key], "reasons": sorted(reasons[key]),
                          "paired": key in stages["paired"]})
    counts = {}
    for name in ("observed", "dated", "approved_media", "paired", "registered",
                 "potential_overlap", "confirmed"):
        seen = stages[name]
        streets = {k for k, sides in seen.items() if "street" in sides}
        courts = {k for k, sides in seen.items() if "courtyard" in sides}
        counts[name] = {"count": len(seen), "ids": sorted(seen), "street": sorted(streets),
                        "courtyard": sorted(courts), "both": sorted(streets & courts),
                        "unknown_only": sorted(seen.keys() - streets - courts),
                        "excluded": sorted(registry.keys() - seen.keys())}
    incomplete = any(not s or s["incomplete_count"] for s in comparison.values())
    summary = {"buildings": len(registry), "observations": len(observed), "pairs": len(reviews),
               "decisions": dict(Counter(r["decision"] for r in reviews)),
               "counts_are_lower_bounds": incomplete, "comparison": comparison, "stages": counts,
               "verified_photo_coverage": None, "verified_wall_coverage": None,
               "actual_http_requests": 0}
    return {"buildings": buildings, "pairs": reviews}, summary


def run(args):
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "out"}
    journal = geo.RunStore(args.out, config)
    journal.record.update(kind=KIND, actual_http_requests=0)
    try:
        fp = Fingerprints()
        parent, rows = _registry(args.registry_run, fp)
        registry = {row["registry_id"]: row for row in rows}
        statuses, observed, comparison, hashes = _sources(args, parent, rows, fp)
        _attach_media(args, registry, observed, hashes, fp)
        observed.sort(key=lambda o: o["group_id"])
        exchange = _exchange(observed, hashes["registry"], args.as_of)
        # Use the project's exact serializer without publishing an unchecked exchange.
        with TemporaryDirectory(dir=journal.out) as folder:
            path = Path(folder) / "pairs.json"
            write_json(path, exchange)
            checksum = sha256(path)
        reviews = _reviews(args, exchange["pairs"], observed, checksum, hashes, fp)
        report, summary = _report(registry, statuses, observed, comparison, reviews)
        report["pairs_sha256"] = checksum
        journal.record.update(parent=parent, input_sha256=hashes)
        journal.contract({"parent": parent, "as_of": args.as_of, "input_sha256": hashes,
                          "source_sha256": fp.add(Path(__file__)), "pairs_sha256": checksum,
                          "pair_policy": "first-anchor", "method_aggregation": None})
        fp.verify()
        for name, value in (("observations", observed), ("pairs", exchange),
                            ("review", report), ("summary", summary)):
            mp._save(journal, fp, name + ".json", value)
        fp.verify()
        complete_run(journal, "completed", summary=summary)
        return summary
    except BaseException as exc:
        complete_run(journal, "failed", error=str(exc))
        raise
    finally:
        journal.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--method", action="append", default=[], help="Expected CD method ID")
    for flag in ("registry-run", "commons-run", "mapillary-run", "archive-summary",
                 "media-manifest", "media-root", "cd-results", "cd-manifest", "reviews", "out"):
        parser.add_argument("--" + flag, type=Path, required=flag in ("registry-run", "out"))
    args = parser.parse_args(argv)
    if bool(args.media_root) != bool(args.media_manifest):
        parser.error("Supply both --media-root and --media-manifest")
    if bool(args.cd_results) != bool(args.cd_manifest):
        parser.error("Supply both --cd-results and --cd-manifest")
    try:
        args.as_of = utc(args.as_of, "--as-of")
        for key, value in vars(args).items():
            if isinstance(value, Path):
                setattr(args, key, value.expanduser().resolve())
        roots = [args.registry_run, args.commons_run, args.mapillary_run, args.media_root]
        if args.cd_manifest:
            roots.append(args.cd_manifest.parent)
        if args.out.exists() or any(args.out.is_relative_to(root) for root in roots if root):
            parser.error("Choose a fresh --out outside all input directories")
        with redirect_stdout(sys.stderr):
            summary = run(args)
    except (ValueError, OSError, KeyError, TypeError, IndexError, AttributeError,
            OverflowError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"GEO-004: {exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
