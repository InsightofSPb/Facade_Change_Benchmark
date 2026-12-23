"""Frozen public archive interchange, using the existing Jina worker and cache."""
from __future__ import annotations

import copy
from datetime import datetime
import calendar
import hashlib
import importlib
from pathlib import Path
import shutil
import time
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from ..history_features import Fingerprints, _inside, digest
from ..io import read_json, sha256, write_json
from .model_worker import _image
from .models import DEFAULTS, JINA_REVISION, ModelPool, _resources_valid
from .retrieval import _space, _vector
from .runner import complete_run, new_run
from .store import _id, reject_forbidden, temporal_value

identity = importlib.import_module(".2026-11-16_www_identity", __package__)


PACKAGE_KEYS = {"schema_version", "kind", "corpus_id", "created_at", "task_mode", "knowledge_cutoff", "records"}
RECORD_KEYS = {"evidence_id", "record_type", "building_id", "view_id", "identity_status", "source_page_url",
    "media_url", "title", "publisher", "creator", "source_text", "observation_date", "publication_date",
    "first_known_available_at", "collected_at", "available_at", "availability_basis", "date_source", "assets",
    "rights", "access_status", "source_warnings", "parent_evidence_id"}
ASSET_KEYS = {"path", "sha256", "media_type", "width", "height", "page_index"}


def _date(value, name, optional=False):
    if optional and value is None:
        return None
    if isinstance(value, str) and len(value) == 7:
        try:
            year, month = map(int, value.split("-"))
            return temporal_value(f"{year:04d}-{month:02d}-{calendar.monthrange(year, month)[1]:02d}")
        except (ValueError, TypeError):
            raise ValueError(f"{name} needs an explicit valid calendar month") from None
    if not isinstance(value, str) or temporal_value(value) is None:
        raise ValueError(f"{name} needs an explicit valid date")
    return temporal_value(value)


def _timestamp(value, name):
    _date(value, name)
    if "T" not in value or datetime.fromisoformat(value.replace("Z", "+00:00")).tzinfo is None:
        raise ValueError(f"{name} needs an actual ISO timestamp with timezone")


def _url(value, name, optional=False):
    if value is None and optional:
        return
    if not isinstance(value, str) or urlparse(value).scheme not in {"http", "https"} or not urlparse(value).netloc:
        raise ValueError(f"{name} must be an attributable HTTP(S) source URL")


def validate_package(document, root, fingerprints):
    reject_forbidden(document)
    if (not isinstance(document, dict) or set(document) != PACKAGE_KEYS or document["schema_version"] != 1
            or document["kind"] != "www_archival_evidence_package" or document["task_mode"] != "retrospective"):
        raise ValueError("Expected the shared www_archival_evidence_package v1 contract")
    _id(document["corpus_id"], "corpus_id")
    _timestamp(document["created_at"], "created_at")
    cutoff = _date(document["knowledge_cutoff"], "knowledge_cutoff")
    if not isinstance(document["records"], list):
        raise ValueError("Archive records must be a list")
    ids = set()
    for record in document["records"]:
        if not isinstance(record, dict) or set(record) != RECORD_KEYS:
            raise ValueError("Archive record fields must match the public shared contract exactly")
        identifier = _id(record["evidence_id"], "evidence_id")
        if identifier in ids:
            raise ValueError("Duplicate archival evidence ID")
        ids.add(identifier)
        for key in ("building_id", "view_id", "parent_evidence_id"):
            if record[key] is not None:
                _id(record[key], key)
        if record["record_type"] not in {"image", "document", "image_in_document"}:
            raise ValueError("Unknown archive record type")
        if record["identity_status"] not in {"verified", "probable", "unresolved", "distractor"}:
            raise ValueError("Explicit identity_status is required")
        if record["identity_status"] == "verified" and not record["building_id"]:
            raise ValueError("Verified identity requires an actual dataset building_id")
        for key in ("source_page_url", "media_url"):
            _url(record[key], key, optional=key == "media_url")
        for key in ("title", "publisher", "creator", "source_text", "date_source"):
            if record[key] is not None and (not isinstance(record[key], str) or len(record[key]) > 100_000):
                raise ValueError(f"{key} must be bounded source text or null")
        date = record["observation_date"]
        if not isinstance(date, dict) or set(date) != {"start", "end", "precision", "basis"}:
            raise ValueError("Observation date needs start/end/precision/basis, with explicit nulls for unknown")
        start, end = (_date(date[key], "observation_date." + key, optional=True) for key in ("start", "end"))
        mixed_document = date["precision"] == "mixed_document"
        if mixed_document and (record["record_type"] != "document" or record["parent_evidence_id"] is not None
                               or start is not None or end is not None):
            raise ValueError("mixed_document is only an undated parent document, never a dated photograph")
        if date["precision"] not in {"day", "month", "year", "interval", "unknown", "mixed_document"}:
            raise ValueError("Unknown observation date precision")
        if ((start is None) != (end is None) or (start is not None and start > end)
                or (date["precision"] in {"unknown", "mixed_document"}) != (start is None)):
            raise ValueError("Inconsistent capture-date interval; unknown must remain unknown")
        if start is not None and (not date["basis"] or not record["date_source"]):
            raise ValueError("Capture dates require their source basis and locator")
        publication = _date(record["publication_date"], "publication_date", optional=True)
        known = _date(record["first_known_available_at"], "first_known_available_at", optional=True)
        _timestamp(record["collected_at"], "collected_at")
        if temporal_value(record["collected_at"]) > cutoff:
            raise ValueError("Evidence collected after the freeze needs a new consistent question/corpus cutoff")
        available = _date(record["available_at"], "available_at")
        basis = record["availability_basis"]
        anchor = {"documented_publication": publication, "documented_archive_snapshot": known,
                  "collection_time": temporal_value(record["collected_at"])}.get(basis)
        if anchor is None or available < anchor or available > cutoff:
            raise ValueError("Availability must be conservative, sourced and within the frozen corpus cutoff; never backdate")
        if start is not None and end > available:
            raise ValueError("A captured image cannot be available before its asserted observation interval")
        if not isinstance(record["rights"], dict) or set(record["rights"]) != {"statement", "url"}:
            raise ValueError("Record rights statement/URL explicitly, including nulls")
        _url(record["rights"]["url"], "rights.url", optional=True)
        if record["access_status"] not in {"downloaded", "metadata_only", "blocked"} or not isinstance(record["assets"], list):
            raise ValueError("Explicit access status and assets are required")
        if (record["access_status"] == "downloaded") != bool(record["assets"]):
            raise ValueError("Downloaded status must describe actual supplied assets")
        if not isinstance(record["source_warnings"], list) or any(not isinstance(x, str) for x in record["source_warnings"]):
            raise ValueError("source_warnings must contain source-intrinsic text, not relevance labels")
        for asset in record["assets"]:
            if not isinstance(asset, dict) or set(asset) != ASSET_KEYS:
                raise ValueError("Archive asset fields do not match the shared contract")
            path = _inside(root, asset["path"])
            if not isinstance(asset["sha256"], str) or len(asset["sha256"]) != 64:
                raise ValueError("Every asset needs an actual SHA-256")
            fingerprints.add(path, asset["sha256"])
            if not isinstance(asset["media_type"], str):
                raise ValueError("Asset media_type is required")
            if asset["media_type"].startswith("image/"):
                with Image.open(path) as image:
                    if image.size != (asset["width"], asset["height"]):
                        raise ValueError("Archive image dimensions disagree with actual bytes")
            elif asset["width"] is not None or asset["height"] is not None:
                raise ValueError("Non-image asset dimensions must be null")
            if asset["page_index"] is not None and (type(asset["page_index"]) is not int or asset["page_index"] < 1):
                raise ValueError("Document page indices are one-based positive integers")
        if record["record_type"] == "image_in_document" and (not record["parent_evidence_id"] or
                not any(a["page_index"] is not None for a in record["assets"])):
            raise ValueError("Extracted document images need the parent record and original page")
    for record in document["records"]:
        if record["parent_evidence_id"] is not None and record["parent_evidence_id"] not in ids - {record["evidence_id"]}:
            raise ValueError("Archive parent ID must name another included source record")
    return document


def import_archive(package_path, out):
    path = Path(package_path).expanduser().resolve()
    fingerprints = Fingerprints()
    fingerprints.add(path)
    package = validate_package(read_json(path), path.parent, fingerprints)
    journal = new_run(out, {"package_sha256": sha256(path)}, "www_archive_import")
    try:
        (journal.out / "assets").mkdir()
        # Retain exact source bytes (including legacy precision) as well as its recorded hash.
        shutil.copyfile(path, journal.out / "source_package.json")
        if sha256(journal.out / "source_package.json") != fingerprints.files[str(path)]:
            raise ValueError("Original archive package changed during import")
        public = copy.deepcopy(package)
        for record in public["records"]:
            for asset in record["assets"]:
                source = _inside(path.parent, asset["path"])
                relative = "assets/" + asset["sha256"] + source.suffix.lower()
                destination = journal.out / relative
                if not destination.exists():
                    shutil.copyfile(source, destination)
                if sha256(destination) != asset["sha256"]:
                    raise ValueError("Copied archive bytes changed")
                asset["path"] = relative
        write_json(journal.out / "corpus.json", public)
        write_json(journal.out / "record_hashes.json", {r["evidence_id"]: digest(r) for r in public["records"]})
        fingerprints.verify()
        summary = {"status": "completed", "records": len(public["records"]), "corpus": str(journal.out / "corpus.json"),
                   "corpus_sha256": sha256(journal.out / "corpus.json"), "empty_corpus": not public["records"]}
        write_json(journal.out / "summary.json", summary)
        complete_run(journal, "completed", summary=summary)
        return summary
    except BaseException as exc:
        complete_run(journal, "failed", error=str(exc))
        raise
    finally:
        journal.close()


def image_assets(record):
    """The existing deterministic display order; one evidence ID exposes its first image."""
    return sorted((a for a in record["assets"] if a["media_type"].startswith("image/")),
                  key=lambda a: (a["page_index"] or 0, a["path"]))


def reviewed_earliest(case, label, fingerprints):
    """Validate a PRIVATE human match to a dated image in the frozen PUBLIC corpus.

    No retrieval, inference, automatic support approval or coordinate registration.
    The corpus hash also binds source/date basis, PDF lineage and all asset bytes.
    """
    binding = label["earliest_archive"]
    keys = {"corpus_path", "corpus_sha256", "record_sha256", "asset_sha256",
            "building_id", "view_id", "region_id", "match_basis"}
    if not isinstance(binding, dict) or not keys <= set(binding) or set(binding) - keys - {"identity_source"}:
        raise ValueError("earliest_archive needs the exact private corpus/record/asset and reviewed identity binding")
    for key in ("corpus_sha256", "record_sha256", "asset_sha256"):
        value = binding[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("earliest_archive requires actual SHA-256 values: " + key)
    if not isinstance(binding["corpus_path"], str) or not Path(binding["corpus_path"]).is_absolute():
        raise ValueError("earliest_archive.corpus_path must be the explicit absolute frozen corpus path")
    path = Path(binding["corpus_path"])
    fingerprints.add(path, binding["corpus_sha256"])
    corpus = validate_package(read_json(path), path.parent, fingerprints)
    if case["task_mode"] != "retrospective" or case["knowledge_cutoff"] != corpus["knowledge_cutoff"]:
        raise ValueError("Reviewed archive earliest requires the same retrospective question/corpus freeze")
    record = next((r for r in corpus["records"] if r["evidence_id"] == label.get("earliest_observation_id")), None)
    if record is None:
        raise ValueError("Reviewed earliest observation ID does not exist in the frozen archive")
    if digest(record) != binding["record_sha256"]:
        raise ValueError("Reviewed earliest archive record hash mismatch")
    source = binding.get("identity_source")
    if source is not None and (not isinstance(source, dict) or set(source) != {"path", "sha256"}):
        raise ValueError("Archive identity binding requires its frozen path and SHA-256")
    identities = identity.Identities(source["path"], fingerprints, source["sha256"]) if source else identity.Identities()
    if (record["identity_status"] != "verified" or not identities.compatible(record, case)
            or any(binding[k] != case[k] for k in ("building_id", "view_id", "region_id"))):
        raise ValueError("Reviewed archive image has incompatible or unverified building/view/region identity")
    if not isinstance(binding["match_basis"], str) or not binding["match_basis"].strip():
        raise ValueError("Record the human-reviewed visual match to this target region; identity is not automatic support")
    date = record["observation_date"]
    if record["record_type"] not in {"image", "image_in_document"} or date["precision"] not in {"year", "month", "day", "interval"} or date["start"] is None or date["end"] is None:
        raise ValueError("A dated earliest target must be a photograph with a documented capture interval; publication is not capture")
    assets = image_assets(record)
    if not assets or assets[0]["sha256"] != binding["asset_sha256"]:
        raise ValueError("Reviewed earliest asset must be the actual image exposed for this evidence ID")
    support = label.get("supporting_evidence_ids")
    if label.get("archival_status") != "verified_useful" or not isinstance(support, list) or record["evidence_id"] not in support:
        raise ValueError("Archive earliest needs explicit human-reviewed supporting_evidence_ids and archival_status=verified_useful")
    interval = {k: date[k] for k in ("start", "end", "precision")}
    if label.get("present_by_interval") != interval or label.get("present_by") is not None:
        raise ValueError("Archive present_by_interval must preserve the exact capture interval/precision; do not substitute a scalar present_by")
    return interval


def source_excerpt(record, maximum):
    text = "\n".join(record[key] for key in ("title", "publisher", "source_text") if record[key])
    return text[:maximum], {"policy": "natural record prefix; no chunking", "original_characters": len(text),
                           "used_characters": min(len(text), maximum), "truncated": len(text) > maximum}


def checked_embedding(response, synthetic=False):
    if response.get("status") != "ok" or len(response.get("vectors", [])) != 1:
        raise ValueError("Jina embedding failed; no lexical/fake fallback: " + str(response.get("error")))
    space = _space(response["space"])
    if not synthetic and (space["model"] != "jinaai/jina-clip-v2" or space["revision"] != JINA_REVISION
                          or space["representation"] != "joint_image_text"):
        raise ValueError("Expected the pinned real Jina-CLIP-v2 joint space")
    return _vector(response["vectors"][0]), space


GRID_VERSION = "native-rgb-uint8-floor-v1"
GRID_RUN = "www_archive_grid_index"


def _rgb_hash(rgb):
    # A flat byte string alone cannot distinguish two differently shaped photos.
    value = hashlib.sha256(f"{rgb.dtype}:{rgb.shape}:".encode("ascii"))
    value.update(rgb.tobytes(order="C"))
    return value.hexdigest()


def _cells(rgb, photo, grid, root, fingerprints, *, create):
    height, width = rgb.shape[:2]
    rows, columns = grid
    for row in range(rows):
        top, bottom = row * height // rows, (row + 1) * height // rows
        for column in range(columns):
            left, right = column * width // columns, (column + 1) * width // columns
            crop = rgb[top:bottom, left:right]
            content = _rgb_hash(crop)
            path = root / (content + ".png")
            if create and not path.exists():
                root.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    Image.fromarray(crop).save(stream, format="PNG")
            stored, info = _image(path, crop.shape[0] * crop.shape[1])
            if not np.array_equal(np.asarray(stored), crop):
                raise ValueError(f"Grid crop differs from native RGB slice: {path}")
            fingerprints.add(path, info["sha256"])
            geometry = {"version": GRID_VERSION, "rgb_sha256": photo, "shape_hw": [height, width],
                        "grid": grid, "cell": [row, column], "bbox_xyxy": [left, top, right, bottom],
                        "crop_rgb_sha256": content, "crop_sha256": info["sha256"]}
            yield geometry, {"op": "embed", "image_paths": [str(path)], "geometry": geometry}


def _resource_ids(contract):
    return {(str(Path(item["path"]).resolve()), item["sha256"]) for item in contract}


def _check_grid_embedding(vector, space, response, options, synthetic):
    declared = space.get("dimensions", len(vector))
    if (space["representation"] != "joint_image_text"
            or type(declared) is not int or declared != len(vector)
            or not np.isclose(np.linalg.norm(vector), 1.0)):
        raise ValueError("Invalid joint Jina vector or declared dimensions")
    if not synthetic:
        provenance = response["provenance"]
        if (provenance["options"] != options or not provenance["resources"]
                or len(vector) != options["truncate_dim"]
                or any(space[key] != options[key] for key in (
                    "revision", "code_revision", "text_config_revision", "text_code_revision"))):
            raise ValueError("Grid embedding differs from resolved Jina options or resources")


def _compose_index(package, spec, fetch, fingerprints, *, create):
    """Build the same ordered bindings from live calls or an immutable call log."""
    grid = spec.get("image_grid")
    root = Path(spec["corpus_path"]).parent
    if grid is not None:
        if (not isinstance(grid, (list, tuple)) or len(grid) != 2
                or any(type(n) is not int or n <= 0 for n in grid)):
            raise ValueError("Image grid requires positive integer rows and columns")
        for record in package["records"]:
            for asset in image_assets(record):
                if grid[0] > asset["height"] or grid[1] > asset["width"]:
                    raise ValueError(f"Image grid produces an empty cell for {record['evidence_id']}")
    entries, regions, contracts = [], [], []
    decoded, photos = {}, {}
    space = dimensions = None

    def embed(key, request):
        nonlocal space, dimensions
        position = len(contracts)
        response = fetch(position, key, request)
        vector, current = checked_embedding(response, spec["synthetic_fixture"])
        if space is not None and space != current:
            raise ValueError("Jina space changed within a frozen archive")
        contract = response.get("provenance", {}).get("resources", [])
        if grid is not None:
            _check_grid_embedding(vector, current, response, spec["resolved_jina"], spec["synthetic_fixture"])
            if dimensions is not None and len(vector) != dimensions:
                raise ValueError("Embedding dimensions differ inside Jina space")
            if (contracts and contract != contracts[0]
                    and _resource_ids(contract) != _resource_ids(contracts[0])):
                raise ValueError("Jina resources changed within a frozen archive")
            if "image_paths" in request and ("image_inputs" in response or not spec["synthetic_fixture"]):
                path = request["image_paths"][0]
                inputs = response["image_inputs"]
                if (len(inputs) != 1 or inputs[0]["path"] != path
                        or inputs[0]["sha256"] != fingerprints.files[path]):
                    raise ValueError("Jina image input differs from frozen bytes")
        space, dimensions = current, len(vector)
        contracts.append(contract)
        if grid is None:
            return {"vector": vector}
        return {"vector": vector, "call_index": position}

    for record in sorted(package["records"], key=lambda r: r["evidence_id"]):
        key = record["evidence_id"]
        text, selection = source_excerpt(record, spec["text_chars"])
        link = {"record_sha256": digest(record), "text_selection": selection}
        if text:
            embedding = embed(key, {"op": "embed", "texts": [text]})
            entries.append({"evidence_id": key, "modality": "text", **embedding, **link})
        # Use corpus order, including repeated references. Display order is a different contract.
        for number, asset in enumerate(record["assets"]):
            if not asset["media_type"].startswith("image/"):
                continue
            path = _inside(root, asset["path"])
            request = {"op": "embed", "image_paths": [str(path)]}
            if grid is None:
                entries.append({"evidence_id": key, "modality": "image", **embed(key, request), **link})
                continue
            # The package validator has verified every locator, including byte-identical copies.
            if asset["sha256"] not in decoded:
                image, info = _image(path, spec["resolved_jina"]["max_image_pixels"], allow_grayscale=True)
                if info["sha256"] != asset["sha256"]:
                    raise ValueError(f"Image changed during native decoding: {path}")
                rgb = np.asarray(image)
                photo = _rgb_hash(rgb)
                decoded[asset["sha256"]] = photo
                if photo not in photos:
                    photos[photo] = embed(key, request)
                    cells = _cells(rgb, photo, grid, Path(spec["crop_root"]), fingerprints, create=create)
                    regions.extend({**geometry, **embed(key, local)} for geometry, local in cells)
            photo = decoded[asset["sha256"]]
            entries.append({"evidence_id": key, "modality": "image", **photos[photo], **link,
                            "asset_index": number, "rgb_sha256": photo})

    index = {"schema_version": 1, "kind": "www_archive_jina_index", "corpus_path": spec["corpus_path"],
             "corpus_sha256": spec["corpus_sha256"], "space": space, "entries": entries,
             "text_chars": spec["text_chars"], "jina_options": spec["jina"],
             "synthetic_fixture": spec["synthetic_fixture"], "resource_contracts": contracts}
    if grid is not None:
        index.update(schema_version=2, image_grid=grid, grid_version=GRID_VERSION,
                     dimensions=dimensions, regions=regions)
    return index


def _grid_counts(index, calls):
    links = [entry for entry in index["entries"] if entry["modality"] == "image"]
    photos = len({entry["rgb_sha256"] for entry in links})
    regions = len(index["regions"])
    hits = sum(bool(call["response"].get("cache_hit")) for call in calls)
    return {"image_links": len(links), "unique_photos": photos, "duplicate_links": len(links) - photos,
            "regions": regions, "text_vectors": len(index["entries"]) - len(links),
            "whole_vectors": photos, "visual_vectors": photos + regions, "vectors": len(calls),
            "pool_requests": len(calls), "cache_hits": hits,
            "worker_requests": sum(1 + call["response"].get("usage", {}).get("retries", 0)
                                   for call in calls if not call["response"].get("cache_hit"))}


def index_archive(corpus_path, config, out, *, text_chars=600, pool_factory=None, synthetic=False,
                  progress=None, image_grid=None):
    started = time.monotonic()
    path = Path(corpus_path).expanduser().resolve()
    fingerprints = Fingerprints()

    def validate_inputs():
        if type(text_chars) is not int or not 1 <= text_chars <= 8192:
            raise ValueError("Record prefix must be 1..8192 characters, recorded before retrieval")
        fingerprints.add(path)
        data = validate_package(read_json(path), path.parent, fingerprints)
        if "jina" not in config["models"]:
            raise ValueError("Jina adapter must be configured; no lexical fallback")
        return data

    if image_grid is None:
        package = validate_inputs()
    spec = {"corpus_sha256": sha256(path) if path.is_file() else None, "jina": config["models"].get("jina"),
            "text_chars": text_chars, "synthetic_fixture": synthetic}
    if image_grid is not None:
        cache = Path(config["cache_root"] or out).expanduser().resolve()
        spec.update(corpus_path=str(path), image_grid=image_grid, grid_version=GRID_VERSION,
                    crop_root=str(cache / GRID_VERSION),
                    resolved_jina={**DEFAULTS["jina"], **(spec["jina"] or {})},
                    gpu_mode=config["gpu_mode"], worker_timeout=config["worker_timeout"], seed=None,
                    cache_root=str(cache) if config["cache_root"] else None)
    journal = new_run(out, spec, GRID_RUN if image_grid is not None else "www_archive_index", progress)
    factory = pool_factory or ModelPool
    calls = []
    try:
        if image_grid is not None:
            package = validate_inputs()
            if fingerprints.files[str(path)] != spec["corpus_sha256"]:
                raise ValueError("Archive corpus changed during grid preparation")
        with factory({"jina": spec["jina"]}, journal.out / "workers", gpu_mode=config["gpu_mode"],
                     timeout=config["worker_timeout"], cache_dir=config["cache_root"]) as pool:
            pool.progress = progress

            def fetch(position, key, request):
                response = pool.call("jina", request)
                calls.append({"evidence_id": key, "request": request, "response": response})
                if image_grid is None:
                    write_json(journal.out / "calls.json", calls)
                return response

            index = _compose_index(package, {**spec, "corpus_path": str(path)}, fetch,
                                   fingerprints, create=True)
        write_json(journal.out / "index.json", index)
        write_json(journal.out / "calls.json", calls)
        fingerprints.verify()
        summary = {"status": "completed", "records": len(package["records"]), "vectors": len(index["entries"]),
                   "index": str(journal.out / "index.json"), "empty_corpus": not package["records"]}
        if image_grid is not None:
            summary.update(_grid_counts(index, calls), elapsed_seconds=time.monotonic() - started,
                           index_bytes=(journal.out / "index.json").stat().st_size)
        write_json(journal.out / "summary.json", summary)
        complete_run(journal, "completed", summary=summary)
        return summary
    except BaseException as exc:
        if image_grid is not None and not (journal.out / "calls.json").exists():
            # Preserve returned calls where possible, including a rejected worker response.
            try:
                write_json(journal.out / "calls.json", calls)
            except (TypeError, ValueError, OSError):
                pass  # Non-JSON worker output must not hide the original failure.
        complete_run(journal, "failed", error=str(exc))
        raise
    finally:
        journal.close()


def _verify_grid(path, index, package, fingerprints):
    """Re-derive assets, cells and vectors without a worker, cache lookup or writes."""
    run_path = path.with_name("run.json")
    fingerprints.add(run_path)
    run = read_json(run_path)
    spec = run["config"]
    if (run["status"] != "completed" or run["kind"] != GRID_RUN
            or run["config_sha256"] != digest(spec) or spec.get("grid_version") != GRID_VERSION
            or spec.get("image_grid") is None or spec["resolved_jina"] != {**DEFAULTS["jina"], **spec["jina"]}):
        raise ValueError("Missing or inconsistent completed grid index journal")
    hashes = run["artifact_sha256"]
    if not all(hashes.get(name) for name in ("index.json", "calls.json", "config.json")):
        raise ValueError("Grid journal lacks required artifact hashes")
    calls_path = path.with_name("calls.json")
    fingerprints.add(calls_path, hashes["calls.json"])
    fingerprints.add(path.with_name("config.json"), hashes["config.json"])
    if read_json(path.with_name("config.json")) != spec:
        raise ValueError("Grid configuration differs from journal")
    calls = read_json(calls_path)

    def replay(position, key, request):
        if position >= len(calls):
            raise ValueError("Missing grid embedding call")
        call = calls[position]
        if call["evidence_id"] != key or digest(call["request"]) != digest(request):
            raise ValueError(f"Grid input or geometry mismatch at call {position}")
        return call["response"]

    expected = _compose_index(package, spec, replay, fingerprints, create=False)
    if len(calls) != len(expected["resource_contracts"]):
        raise ValueError("Unexpected extra grid embedding calls")
    for key in ("entries", "regions"):
        if len(index[key]) != len(expected[key]):
            raise ValueError(f"Incorrect number of grid {key}")
        for position, (saved, original) in enumerate(zip(index[key], expected[key])):
            if saved["vector"] != original["vector"]:
                raise ValueError(f"Grid {key}[{position}] vector differs from saved Jina response")
            if saved != original:
                raise ValueError(f"Grid {key}[{position}] geometry or source binding mismatch")
    if digest(index) != digest(expected) or sha256(path) != hashes["index.json"]:
        raise ValueError("Grid index differs from frozen calls or journal")


class ArchiveSearch:
    """An adapter over saved Jina vectors; archive images keep their own frames."""
    def __init__(self, index_path, config, fingerprints, *, synthetic=False, identities=None):
        self.identities = identities or identity.Identities()
        path = Path(index_path).expanduser().resolve()
        fingerprints.add(path)
        self.index = read_json(path)
        reject_forbidden(self.index)
        if self.index.get("kind") != "www_archive_jina_index" or self.index.get("synthetic_fixture") != synthetic:
            raise ValueError("Incompatible or synthetic archive index")
        version = self.index.get("schema_version")
        if type(version) is not int or version not in (1, 2):
            raise ValueError("Unsupported archive index version")
        self._grid_inputs = None
        if version == 1:
            if ({"regions", "image_grid", "grid_version", "dimensions"} & self.index.keys()
                    or any("call_index" in entry for entry in self.index["entries"])):
                raise ValueError("Grid extensions cannot be read as a v1 archive")
        else:
            self._grid_inputs = Fingerprints()
            self._grid_inputs.add(path, fingerprints.files[str(path)])
        if self.index["jina_options"] != config["models"].get("jina"):
            raise ValueError("Archive/query Jina configuration differs; rebuild the index")
        # Deduplicate only this load; keep the saved per-embedding contracts intact.
        resources = {}
        for contract in self.index["resource_contracts"]:
            for row in contract:
                resolved = str(Path(row["path"]).resolve())
                if resolved in resources and resources[resolved]["sha256"] != row["sha256"]:
                    raise ValueError(f"Conflicting Jina resource hashes for resolved file: {resolved}")
                resources[resolved] = {**row, "path": resolved}
        if not _resources_valid(resources.values()):
            raise ValueError("Jina cached resources are missing or changed")
        if self.index["entries"] and not synthetic:
            if not self.index["resource_contracts"] or not all(self.index["resource_contracts"]):
                raise ValueError("A real Jina index requires recorded model resources")
            checked_embedding({"status": "ok", "vectors": [self.index["entries"][0]["vector"]],
                               "space": self.index["space"]})
        self.root = Path(self.index["corpus_path"]).parent
        inputs = self._grid_inputs or fingerprints
        inputs.add(self.index["corpus_path"], self.index["corpus_sha256"])
        self.corpus = validate_package(read_json(self.index["corpus_path"]), self.root, inputs)
        if self._grid_inputs:
            _verify_grid(path, self.index, self.corpus, inputs)
            for source, expected in inputs.files.items():
                fingerprints.add(source, expected)
            self._resources = _resource_ids(resources.values())
        self.records = {r["evidence_id"]: r for r in self.corpus["records"]}
        for entry in self.index["entries"]:
            if entry["record_sha256"] != digest(self.records[entry["evidence_id"]]):
                raise ValueError("Indexed record hash changed")
            entry["vector"] = _vector(entry["vector"])
        self.synthetic = synthetic
        self.sha256 = sha256(path)
        if self._grid_inputs:
            self._binding = digest([self.index, self.corpus, self.records])

    def _verify_inputs(self):
        if self._grid_inputs:
            self._grid_inputs.verify()
            if self._binding != digest([self.index, self.corpus, self.records]):
                raise ValueError("Grid index or source changed after verification")

    def eligible(self, question):
        if question["task_mode"] != "retrospective" or question["knowledge_cutoff"] != self.corpus["knowledge_cutoff"]:
            raise ValueError("Use a consistently frozen retrospective question/corpus version; no silent backdating")
        allowed, excluded = [], []
        indexed = {entry["evidence_id"] for entry in self.index["entries"]}
        for row in sorted(self.records.values(), key=lambda r: r["evidence_id"]):
            reason = None
            if row["identity_status"] != "verified":
                reason = "identity_not_verified; not corroboration"
            elif not self.identities.compatible(row, question):
                reason = "different_building_or_view"
            elif _date(row["available_at"], "available_at") > _date(question["knowledge_cutoff"], "knowledge_cutoff"):
                reason = "after_knowledge_cutoff"
            elif row["evidence_id"] not in indexed:
                reason = "no_indexable_source_content"
            if reason:
                excluded.append({"evidence_id": row["evidence_id"], "reason": reason})
            else:
                allowed.append(row["evidence_id"])
        return allowed, excluded

    def _query(self, query, image_path, pool, on_call=None, deadline=None):
        requests = [{"op": "embed", "texts": [query], "task": "retrieval.query"}]
        if image_path:
            requests.append({"op": "embed", "image_paths": [str(image_path)]})
        vectors, calls = [], []
        for request in requests:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("QA time budget exhausted before Jina request")
                request["timeout_seconds"] = remaining
            response = pool.call("jina", request)
            if on_call:
                on_call("jina", request, response)
            vector, space = checked_embedding(response, self.synthetic)
            if space != self.index["space"]:
                raise ValueError("Query and archive embeddings do not share the same verified Jina space")
            if self._grid_inputs:
                options = {**DEFAULTS["jina"], **self.index["jina_options"]}
                _check_grid_embedding(vector, space, response, options, self.synthetic)
                if len(vector) != self.index["dimensions"]:
                    raise ValueError("Query and archive embedding dimensions differ")
                resources = response.get("provenance", {}).get("resources", [])
                if _resource_ids(resources) != self._resources:
                    raise ValueError("Query and archive Jina resources differ")
            vectors.append(vector)
            calls.append({"request": request, "response": response})
        return vectors, calls

    def search(self, question, query, image_path, pool, limit, exposed=(), on_call=None, deadline=None):
        self._verify_inputs()
        allowed, excluded = self.eligible(question)
        if not allowed:
            return {"status": "no_matches", "matches": [], "calls": [], "excluded": excluded}
        vectors, calls = self._query(query, image_path, pool, on_call, deadline)
        scores = {}
        for entry in self.index["entries"]:
            name = entry["evidence_id"]
            if name in allowed and name not in exposed:
                if any(len(q) != len(entry["vector"]) for q in vectors):
                    raise ValueError("Embedding dimensions differ inside Jina space")
                score = max(float(np.dot(q, entry["vector"])) for q in vectors)
                scores[name] = max(score, scores.get(name, -2.))
        ranked = sorted(scores, key=lambda key: (-scores[key], key))
        return {"status": "ok" if ranked else "no_matches", "matches": [
            {"evidence_id": name, "score": scores[name]} for name in ranked[:limit]], "calls": calls,
            "ranking": [{"evidence_id": name, "score": scores[name]} for name in ranked], "excluded": excluded,
            "ranking_policy": "max cosine across text/image query and record modalities; evidence_id tie-break"}

    def _local_links(self, question, exposed):
        """Admit sources before considering any shared photo, score or rank."""
        tools = importlib.import_module(".2026-12-21_www_tools", __package__)
        allowed, excluded = self.eligible(question)
        access = tools.policy.permission(question)
        passage_only = (question["task"] == "archival_qa"
                        and tools.template.requirement(question, {}) == "document_passage")
        permitted = set()
        for key in allowed:
            row = self.records[key]
            if key in exposed:
                reason = "explicit_exclusion"
            elif not access["archive"] or question.get("question_scope") == "supplied_observations":
                reason = "archive_prohibited"
            elif not access["photos"]:
                reason = "photos_prohibited"
            elif passage_only:
                reason = "document_passage_required"
            elif row["access_status"] != "downloaded":
                reason = "access_" + row["access_status"]
            elif not image_assets(row):
                reason = "no_image_asset"
            elif not row["view_id"]:
                reason = "missing_view"
            elif self.identities.pending(row["building_id"]):
                reason = "pending_identity"
            else:
                reason = tools.source_type(question, row)
                if not reason:
                    try:
                        tools.openable(self, question, key, {key: (question["question_id"], digest(row))})
                    except ValueError as exc:
                        reason = str(exc)
            if reason:
                excluded.append({"evidence_id": key, "reason": reason})
            else:
                permitted.add(key)

        # All aliases have exactly the same cells and scores. Resolve their ties first.
        parents = {}
        for entry in self.index["entries"]:
            if entry["modality"] == "image" and entry["evidence_id"] in permitted:
                photo = entry["rgb_sha256"]
                link = (entry["evidence_id"], entry["asset_index"])
                parents[photo] = min(link, parents.get(photo, link))
        return parents, excluded

    def search_local(self, question, query, image_path, pool, limit, exposed=()):
        """Diagnostic retrieval only. Never open a source or expose pixels to an agent."""
        if not self._grid_inputs:
            raise ValueError("Local diagnostics require an archive built with --image-grid")
        if type(limit) is not int or limit < 1:
            raise ValueError("Local diagnostic limit must be a positive integer")
        self._verify_inputs()
        parents, excluded = self._local_links(question, exposed)
        if not parents:
            return {"status": "no_matches", "matches": [], "calls": [], "excluded": excluded}
        vectors, calls = self._query(query, image_path, pool)
        best = {}
        for region in self.index["regions"]:
            photo = region["rgb_sha256"]
            if photo not in parents:
                continue
            score = max(float(np.dot(q, region["vector"])) for q in vectors)
            order = (-score, *parents[photo], *region["cell"])
            if photo not in best or order < best[photo][0]:
                best[photo] = order, region

        matches = []
        for order, region in sorted(best.values(), key=lambda item: item[0])[:limit]:
            negative, key, number, _, _ = order
            row = self.records[key]
            fields = ("evidence_id", "record_type", "parent_evidence_id", "source_page_url", "media_url",
                      "title", "building_id", "view_id", "observation_date", "available_at",
                      "availability_basis", "rights", "access_status")
            matches.append({**{k: row[k] for k in fields}, "record_sha256": digest(row),
                            "asset_index": number, "asset": row["assets"][number],
                            "rgb_sha256": region["rgb_sha256"], "cell": region["cell"],
                            "bbox_xyxy": region["bbox_xyxy"], "rank": len(matches) + 1,
                            "score": -negative})
        return {"status": "ok", "matches": copy.deepcopy(matches), "excluded": excluded, "calls": calls}
