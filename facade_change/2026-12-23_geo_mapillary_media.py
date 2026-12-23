"""GEO-006. Check one reviewed Mapillary thumbnail for the GEO-004 reader."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import importlib
import json
import os
import re
import sys
from contextlib import closing, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlencode, urlsplit

from PIL import Image

from .agentic.runner import complete_run
from .history_features import Fingerprints, digest
from .io import load_rgb, sha256, write_json

review = importlib.import_module(".2026-12-21_geo_review", __package__)
mp, commons, geo = review.mp, review.commons, review.geo
utc, instant = mp.utc, mp.instant
KIND = "mapillary_media"
FIELD = "thumb_1024_url"
FORMATS = {"JPEG": ("image/jpeg", "jpg"), "PNG": ("image/png", "png")}
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 12_000_000
OUTPUTS = ("media.json", "provenance.json", "rights.json", "summary.json")


class Invalid(ValueError):
    """Only fixed, non-sensitive reasons may reach the CLI or ledger."""


class Unavailable(Exception):
    """No verified file was obtainable from the provider."""


def _check(condition, reason):
    if not condition:
        raise Invalid(reason)


def _note(value):
    return (geo._text(value) and len(value) <= 1000 and value.isprintable()
            and not re.search(r"://|access_token|oauth\s|[?&]\w+=", value, re.I))


def _sources(args, fp, scratch):
    parent, rows = review._registry(args.registry_run, fp)
    common = dict(registry_run=args.registry_run, as_of=args.as_of,
                  archive_summary=None, commons_run=None)
    settings = argparse.Namespace(**common, mapillary_run=args.mapillary_run)
    try:
        _, observed, comparison, hashes = review._sources(settings, parent, rows, fp)
    except ValueError:
        raise Invalid("mapillary_source_or_cutoff_mismatch") from None
    # GEO-004 validates the groups and comparison. Also make GEO-003 reproduce the
    # candidates from its sanitized pages, without ever substituting the replay's ID.
    mp.run(argparse.Namespace(**common, replay=args.mapillary_run, out=scratch / "check",
                              capture=False, example=False, **dict.fromkeys(mp.LIMITS)))
    return parent, {r["registry_id"]: r for r in rows}, observed, comparison["mapillary"], hashes


def _selection(args, registry, observed, hashes):
    item = review._read(args.media_review)
    geo._fields(item, {"schema", "source_ref", "candidate_sha256", "image_id", "as_of",
                       "representation", "registry_id", "side", "segment", "wall_candidate_id",
                       "reviewer", "evidence", "analysis", "display"}, "media review",
                {"author", "attribution", "receipt", "fetch"})
    _check(item["schema"] == "geo-006-review-v1" and item["representation"] == FIELD,
           "invalid_review_or_representation")
    _check(item["source_ref"] == hashes["mapillary"] and utc(item["as_of"]) == args.as_of,
           "source_or_cutoff_mismatch")
    for k in ("reviewer", "evidence"):
        _check(_note(item[k]), "invalid_review_evidence")
    for k in ("author", "attribution", "wall_candidate_id"):
        _check(item.get(k) is None or _note(item[k]), "invalid_review_attribution")
    for permission in ("analysis", "display"):
        _check(item[permission] in ("approved", "unknown", "denied"), "invalid_permission")
    image, key = item["image_id"], item["registry_id"]
    _check(re.fullmatch(r"mapillary:[1-9][0-9]{0,24}", image), "invalid_image_id")
    hits = review._read(args.mapillary_run / "candidates.json")
    selected = [c for c in hits if c["image_id"] == image.split(":")[1]]
    _check(len(selected) == 1 and digest(selected[0]) == item["candidate_sha256"],
           "candidate_mismatch")
    candidate = selected[0]
    matches = [(o, f) for o in observed for f in o["frames"] if f["image_id"] == image]
    chosen = [(o, f) for o, f in matches if key in o["registry_ids"]]
    _check(len(chosen) == 1 and key in registry, "building_mismatch")
    obs, frame = chosen[0]
    _check((obs["side"], obs["segment"]) == (item["side"], item["segment"]),
           "side_or_segment_mismatch")
    review._segment(registry[key], item["segment"], item["side"])
    reasons = []
    if item["analysis"] != "approved":
        reasons.append("analysis_" + item["analysis"])
    if len(matches) != 1:
        reasons.append("ambiguous_building")
    if not candidate["eligible_by_cutoff"]:
        reasons.append(candidate["reason"])
    if obs["side"] == "unknown" or not frame["hint"]["eligible_by_cutoff"]:
        reasons.append("unresolved_view")
    return item, candidate, obs, reasons, len(hits)


def _receipt(item, evidence):
    geo._fields(evidence, {"image_id", "representation", "sha256", "received_at", "evidence"},
                "file receipt")
    _check(evidence["image_id"] == item["image_id"] and evidence["representation"] == FIELD
           and _note(evidence["evidence"]) and re.fullmatch("[0-9a-f]{64}", evidence["sha256"]),
           "invalid_file_receipt")
    return {**evidence, "received_at": utc(evidence["received_at"])}


def _get(journal, host, target, headers, limit):
    # http.client performs neither redirects nor retries. Never persist the target.
    try:
        with closing(http.client.HTTPSConnection(host, timeout=12)) as conn:
            journal.record["actual_http_requests"] += 1
            conn.request("GET", target, headers=headers)
            response = conn.getresponse()
            if response.status in (401, 403):
                raise Unavailable("provider_denied")
            if response.status in (204, 404):
                raise Unavailable("empty_result")
            _check(not 300 <= response.status < 400, "redirect_blocked")
            if response.status != 200:
                raise Unavailable("provider_error")
            length = response.getheader("Content-Length")
            if length is not None:
                _check(length.isdecimal() and int(length) <= limit, "invalid_content_length")
            data = response.read(limit + 1)
            _check(len(data) <= limit and (length is None or len(data) == int(length)),
                   "excessive_or_incomplete_response")
            if not data:
                raise Unavailable("empty_result")
            mime = (response.getheader("Content-Type") or "").split(";")[0].strip().lower()
            return data, mime
    except (OSError, http.client.HTTPException):
        raise Unavailable("transport_unavailable") from None


def _fetch_evidence(value):
    return (_note(value) and any(c.isalnum() for c in value)
            and not re.search(r"[<>]|\b(?:todo|tbd|placeholder)\b", value, re.I)
            and value.strip().casefold() not in {"n/a", "none", "unknown", "denied", "approved"})


def _fetch(journal, item, candidate):
    permission = item.get("fetch")
    if permission is not None:
        geo._fields(permission, set(), "fetch permission",
                    {"access", "storage", "access_evidence", "storage_evidence"})
    if not permission or not all(
            permission.get(key) == "approved" and _fetch_evidence(permission.get(key + "_evidence"))
            for key in ("access", "storage")):
        raise Unavailable("access_or_storage_unverified")
    token = os.environ.get("MAPILLARY_ACCESS_TOKEN")
    if not token or not re.fullmatch(r"[!-~]{1,4096}", token):
        raise Unavailable("access_unavailable")
    _check(token not in json.dumps(item, ensure_ascii=False), "credential_in_review")
    query = urlencode({"fields": ",".join([*mp.FIELDS, FIELD])})
    target = "/" + candidate["image_id"] + "?" + query
    raw, mime = _get(journal, mp.HOST, target, {"Authorization": "OAuth " + token,
                                              "Accept": "application/json"}, 64 * 1024)
    _check(mime == "application/json", "invalid_metadata_type")
    row = mp.decode(raw)
    if not row or row == {"data": []}:
        raise Unavailable("empty_result")
    if isinstance(row, dict) and "error" in row:
        raise Unavailable("provider_error")
    _check(mp._fields(row, token) in candidate["source_fields"], "provider_metadata_mismatch")
    url = row.get(FIELD)
    if not url:
        raise Unavailable("representation_unavailable")
    _check(isinstance(url, str) and re.fullmatch(r"[!-~]{1,8192}", url)
           and "\\" not in url and token not in url and token not in unquote(url)
           and "access_token" not in unquote(url).lower(), "unsafe_media_url")
    location = urlsplit(url)
    _check(location.scheme == "https" and not location.fragment
           and re.fullmatch(r"scontent(?:-[a-z0-9-]+)?\.xx\.fbcdn\.net", location.netloc)
           and location.path.startswith("/m1/v/"), "unsafe_media_url")
    target = location.path + ("?" + location.query if location.query else "")
    data, mime = _get(journal, location.hostname, target, {"Accept": "image/jpeg,image/png"},
                      MAX_BYTES)
    _check(mime in ("image/jpeg", "image/png") and token.encode() not in data
           and url.encode() not in data, "invalid_media_response")
    receipt = {"image_id": item["image_id"], "representation": FIELD,
               "received_at": commons._now(), "sha256": hashlib.sha256(data).hexdigest(),
               "evidence": "Mapillary Graph image ID and direct thumbnail response"}
    return data, _receipt(item, receipt), mime


def _read_bytes(path, fp):
    _check(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= MAX_BYTES,
           "invalid_local_file")
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    _check(0 < len(data) <= MAX_BYTES, "invalid_local_size")
    fp.add(path, hashlib.sha256(data).hexdigest())
    return data


def _stage(folder, data, receipt, mime):
    checksum = hashlib.sha256(data).hexdigest()
    _check(receipt["sha256"] == checksum, "file_sha256_mismatch")
    path = folder / "thumbnail"
    path.write_bytes(data)
    try:
        with Image.open(path, formats=tuple(FORMATS)) as image:
            width, height = image.size
            actual, suffix = FORMATS[image.format]
            _check(width <= 1024 and width * height <= MAX_PIXELS
                   and not getattr(image, "is_animated", False)
                   and image.mode == "RGB" and mime in (None, actual), "invalid_image")
            image.verify()
        load_rgb(path)  # Native uint8 grid. Do not transpose, resize or re-encode.
    except (OSError, SyntaxError, Image.DecompressionBombError, ValueError):
        raise Invalid("invalid_image") from None
    number = receipt["image_id"].split(":")[1]
    return {"path": f"mapillary-{number}-{checksum}.{suffix}", "sha256": checksum,
            "mime": actual, "width": width, "height": height, "bytes": len(data)}


def _check_replay_provenance(mode, record, verified):
    # A replay links to its immediate input. The ancestor need not be available.
    if mode != "replay":
        fields = {"replay_run_sha256", "replayed_at"}
        _check(fields.isdisjoint(record) and fields.isdisjoint(verified),
               "unexpected_replay_metadata")
        return
    parent = record.get("replay_run_sha256")
    stamp = record.get("replayed_at")
    _check(isinstance(parent, str) and re.fullmatch("[0-9a-f]{64}", parent)
           and parent == verified.get("replay_run_sha256"), "invalid_replay_parent")
    _check(isinstance(stamp, str) and stamp.endswith(("Z", "+00:00"))
           and stamp == verified.get("replayed_at"), "invalid_replay_time")
    utc(stamp)


def _replay(root, item, contract, journal, fp):
    record, old = commons._checked_run(root, KIND, OUTPUTS, fp)
    _check(old == contract and record["input_sha256"] == contract["input_sha256"]
           and record["parent"] == contract["parent"] and record["run_id"] != journal.out.name,
           "replay_contract_mismatch")
    previous = record["config"]
    mode = previous["mode"]
    acquisition = "file" if item.get("receipt") is not None else "fetch"
    expected = {"mode": mode, "as_of": contract["as_of"], "representation": FIELD}
    _check(mode in (acquisition, "replay") and previous == expected
           and record["actual_http_requests"] == (2 if mode == "fetch" else 0)
           and record["summary"]["decision"] == "approved"
           and record["summary"]["actual_http_requests"] == record["actual_http_requests"],
           "invalid_replay_record")
    proof = review._read(root / "provenance.json")
    receipt = _receipt(item, proof["receipt"])
    if item.get("receipt") is not None:
        _check(receipt == _receipt(item, item["receipt"]), "replay_receipt_mismatch")
    _check(record["receipt_sha256"] == digest(receipt)
           and record["file_sha256"] == receipt["sha256"], "replay_file_mismatch")
    events = [mp.decode(line) for line in (root / "events.jsonl").read_bytes().splitlines()]
    _check([e["event_type"] for e in events] == [
        "started", "preflight_verified", "review_checked", "file_verified",
        *(["artifact_saved"] * (len(OUTPUTS) + 1)), "completed"], "invalid_replay_events")
    _check_replay_provenance(mode, record, events[3])
    _check(events[2]["image_id"] == events[3]["image_id"] == item["image_id"]
           and events[2]["reasons"] == [] and events[3]["received_at"] == receipt["received_at"]
           and events[3]["file_sha256"] == receipt["sha256"]
           and events[3]["receipt_sha256"] == digest(receipt), "invalid_replay_receipt_event")
    number = item["image_id"].split(":")[1]
    name = proof["file"]["path"]
    _check(name in (f"mapillary-{number}-{receipt['sha256']}.jpg",
                    f"mapillary-{number}-{receipt['sha256']}.png"), "invalid_replay_path")
    extra = {"request.json", ".run.lock", "experiment_contract.json", "events.jsonl"}
    mp._check_files(root, record, {*OUTPUTS, *extra, "media/" + name})
    _check(record["artifact_sha256"]["media/" + name] == receipt["sha256"]
           and any(e["path"] == "media/" + name and e["sha256"] == receipt["sha256"]
                   for e in events[4:-1]), "replay_digest_mismatch")
    data = _read_bytes(review._file(root / "media", name), fp)
    return data, receipt, proof["file"]["mime"], record


def _acquire(args, item, candidate, contract, journal, fp):
    if args.media_replay:
        return _replay(args.media_replay, item, contract, journal, fp)
    if args.media_file:
        _check(item.get("receipt") is not None and not item.get("fetch"), "file_receipt_required")
        receipt = _receipt(item, item["receipt"])
        return _read_bytes(args.media_file, fp), receipt, None, None
    _check(item.get("receipt") is None, "fetch_cannot_use_local_receipt")
    return (*_fetch(journal, item, candidate), None)


def _process(args, journal, folder):
    fp = Fingerprints()
    parent, registry, observed, reach, inputs = _sources(args, fp, folder)
    inputs["review"] = fp.add(args.media_review)
    journal.record.update(parent=parent, input_sha256=inputs)
    item, candidate, obs, reasons, total = _selection(args, registry, observed, inputs)
    key, image = item["registry_id"], item["image_id"]
    contract = {"parent": parent, "input_sha256": inputs, "as_of": args.as_of, "seed": None,
                "image_id": image, "candidate_sha256": digest(candidate), "representation": FIELD,
                "source_sha256": fp.add(Path(__file__)),
                "reader_sha256": fp.add(Path(review.__file__)),
                "max_bytes": MAX_BYTES, "max_pixels": MAX_PIXELS}
    journal.contract(contract)
    journal.event("review_checked", image_id=image, reasons=reasons)
    fp.verify()
    manifest = {"schema": "geo-004-media-v1", "approved": True, "as_of": args.as_of,
                "registry_sha256": inputs["registry"], "snapshot_sha256": inputs["snapshot"],
                "observations": []}
    stage = folder / "output"
    media = stage / "media"
    media.mkdir(parents=True)
    receipt = file = previous = None
    if reasons:
        _check(not args.media_replay, "replay_requires_approval")
        decision = "excluded" if item["analysis"] == "denied" else "pending"
    else:
        try:
            data, receipt, mime, previous = _acquire(args, item, candidate, contract, journal, fp)
        except Unavailable as exc:
            reasons.append(str(exc))
            decision = "unavailable"
        else:
            received = instant(receipt["received_at"])
            _check(received >= instant(candidate["captured_at"]), "file_predates_capture")
            file = _stage(folder, data, receipt, mime)
            verified = {"receipt_sha256": digest(receipt), "file_sha256": file["sha256"]}
            if previous is not None:
                verified.update(replay_run_sha256=fp.add(args.media_replay / "run.json"),
                                replayed_at=commons._now())
            journal.record.update(verified)
            journal.event("file_verified", image_id=image, received_at=receipt["received_at"],
                          **verified)
            if received > instant(args.as_of):
                decision = "pending"
                reasons.append("file_after_cutoff")
                file["path"] = None
            else:
                decision = "approved"
                (folder / "thumbnail").rename(media / file["path"])
                manifest["observations"].append({
                    "image_id": image, "source_ref": inputs["mapillary"], "registry_id": key,
                    "side": obs["side"], "segment": obs["segment"], "group_id": obs["group_id"],
                    "wall_candidate_id": item["wall_candidate_id"], "rights": "approved",
                    "path": file["path"], "sha256": file["sha256"]})

    approved = decision == "approved"
    scope = "retrospective_only" if any(r.endswith("_after_cutoff") for r in reasons) else "causal"
    rights = {k: item.get(k) for k in ("reviewer", "evidence", "author", "attribution",
                                       "analysis", "display")}
    rights.update(decision=decision, reasons=reasons,
                  public_display=approved and item["display"] == "approved")
    proof = {k: contract[k] for k in ("image_id", "candidate_sha256", "representation", "as_of")}
    proof.update(source_ref=inputs["mapillary"], registry_id=key, split=registry[key]["split"],
                 group_id=obs["group_id"], side=obs["side"], segment=obs["segment"],
                 wall_candidate_id=item["wall_candidate_id"], captured_at=candidate["captured_at"],
                 metadata_available_at=candidate["first_known_available_at"],
                 temporal_scope=scope, receipt=receipt, file=file)
    if receipt and not item.get("receipt"):
        proof["fetch"] = item["fetch"]
    write_json(stage / "media.json", manifest)
    settings = argparse.Namespace(media_manifest=stage / "media.json", media_root=media,
                                  as_of=args.as_of)
    review._attach_media(settings, registry, observed, dict(inputs), fp)
    pairs = review._exchange(observed, inputs["registry"], args.as_of)["pairs"]
    frame, = [f for f in obs["frames"] if f["image_id"] == image]
    count = int(approved)
    summary = {"decision": decision, "reasons": reasons, "temporal_scope": scope,
               "candidate_ids": total, "selected_ids": 1, "approved_files": count,
               "unique_files": count, "passes": count, "distinct_dates": count,
               "buildings": count, "pairs": len(pairs), "confirmed": 0,
               "public_display_approvals": int(rights["public_display"]),
               "pair_reasons": sorted(set(obs["reasons"] + frame["reasons"])),
               "mapillary_candidates": reach,
               "counts_are_lower_bounds": bool(reach["incomplete_ids"]),
               "actual_http_requests": journal.record["actual_http_requests"],
               "verified_photo_coverage": None, "verified_wall_coverage": None}
    write_json(stage / "rights.json", rights)
    write_json(stage / "provenance.json", proof)
    write_json(stage / "summary.json", summary)
    if previous:
        _check({**previous["summary"], "actual_http_requests": 0} == summary,
               "replay_summary_mismatch")
        for name in ("rights.json", "provenance.json", "media.json"):
            _check(sha256(stage / name) == previous["artifact_sha256"][name],
                   "replay_artifact_mismatch")
    fp.verify()
    publish = ["rights.json", "provenance.json", "summary.json"]
    if decision != "unavailable":
        publish.extend(["media", "media.json"])
    for name in publish:
        path = stage / name
        for artifact in (path.iterdir() if path.is_dir() else [path]):
            journal.event("artifact_saved", path=artifact.relative_to(stage).as_posix(),
                          sha256=sha256(artifact))
        path.rename(journal.out / name)
    return summary


def run(args):
    mode = "replay" if args.media_replay else "file" if args.media_file else "fetch"
    config = {"mode": mode, "as_of": args.as_of, "representation": FIELD}
    mask = os.umask(0o077)
    try:
        journal = geo.RunStore(args.out, config)
    finally:
        os.umask(mask)
    try:
        journal.record.update(kind=KIND, actual_http_requests=0, seed=None)
        write_json(args.out / "run.json", journal.record)
        with TemporaryDirectory(dir=args.out) as scratch:
            summary = _process(args, journal, Path(scratch))
        status = "unavailable" if summary["decision"] == "unavailable" else "completed"
        complete_run(journal, status, summary=summary)
        return summary
    except BaseException as exc:
        reason = str(exc) if isinstance(exc, Invalid) else "invalid_input_or_frozen_evidence"
        complete_run(journal, "failed", error=reason)
        if not isinstance(exc, Exception):
            raise
        raise Invalid(reason) from None
    finally:
        journal.close()


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes unknown flags and their (possibly secret) values.
        self.exit(2, "GEO-006: invalid arguments, use --help and a fresh output directory\n")


def main(argv=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    for flag in ("registry-run", "mapillary-run", "media-review", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--as-of", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--media-file", type=Path, help="Local thumbnail with a reviewed receipt")
    mode.add_argument("--media-replay", type=Path, help="Offline replay of one approved file")
    mode.add_argument("--fetch-media", action="store_true", help="Authorized single-ID GETs")
    argv = list(sys.argv[1:] if argv is None else argv)
    flags = [s.split("=")[0] for s in argv if s.startswith("--")]
    if len(flags) != len(set(flags)):
        parser.error("Repeated flag")
    args = parser.parse_args(argv)
    try:
        args.as_of = utc(args.as_of)
        for name, value in vars(args).items():
            if isinstance(value, Path):
                path = value.expanduser()
                if path.is_symlink():
                    parser.error("Symbolic link")
                setattr(args, name, path.resolve())
        sources = (args.registry_run, args.mapillary_run, args.media_review,
                   args.media_replay, args.media_file)
        if args.out.exists() or any(p and args.out.is_relative_to(p) for p in sources):
            parser.error("Output overlaps an input")
        with redirect_stdout(sys.stderr):
            summary = run(args)
    except Invalid as exc:
        parser.exit(1, f"GEO-006: {exc}\n")
    except (OSError, RuntimeError, ValueError):
        parser.exit(1, "GEO-006: invalid path or cutoff\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["decision"] == "unavailable":
        parser.exit(3, "GEO-006: unavailable\n")


if __name__ == "__main__":
    main()
