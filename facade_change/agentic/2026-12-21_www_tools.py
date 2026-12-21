"""Bounded observations on the supplied WWW grid and the frozen public archive."""
from __future__ import annotations

from hashlib import sha256 as hash_bytes
import importlib
from io import BytesIO
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

from ..history_features import digest
from ..io import sha256
from .coordinates import REGION_CROP, coordinate_frame
from .evaluation import _binary
from .store import temporal_value

template = importlib.import_module(".2026-12-17_www_template", __package__)
policy = template.policy
controls = policy.controls
archive = controls.archive
VERSION = "2026-12-21-www-tools-v3"
REGION_ACTIONS = ("crop_image", "compare_regions", "check_visibility")


def get_timeline(question, prepared, protocol):
    """Automatic first observation. Selection designates blocks, not successful delivery."""
    selected = prepared["selected_observations"]
    rows = []
    for row in sorted(question["observations"], key=lambda r: temporal_value(r["date"])):
        date = row["date"]
        rows.append({"observation_id": row["observation_id"], "date": date,
                     "precision": {4: "year", 7: "month"}.get(len(date), "day"),
                     "date_status": row["date_status"], "available_at": row["available_at"],
                     "pixels_in_request": row["observation_id"] in selected})
    return {"tool": "get_timeline", "observations": rows, "limits": protocol,
            "required_dates": question["task_dates"], "region_id": question["region_id"],
            "compared": prepared["compared_observations"], "common": prepared["common_pixels"],
            "coordinate_system": REGION_CROP, "shape": question["frame"]["shape"],
            "occlusion": "unknown"}


def region_inputs(question, local, action):
    """Validate the public ids and half-open pixel rectangle before dispatch."""
    single = action["type"] == "crop_image"
    field = "observation_id" if single else "observation_ids"
    if (action["type"] not in REGION_ACTIONS
            or set(action) != {"type", field, "bbox_xyxy", "coordinate_system", "region_id"}
            or coordinate_frame(action) != (REGION_CROP, question["region_id"])):
        raise ValueError("Wrong region action or frame")
    ids = [action[field]] if single else action[field]
    if (not isinstance(ids, list) or len(ids) != (1 if single else 2)
            or not all(isinstance(k, str) and k in local for k in ids)):
        raise ValueError("Select shown local observations")
    if not single and local[ids[0]]["date"] == local[ids[1]]["date"]:
        raise ValueError("Comparison requires distinct dates")
    frame = question["frame"]
    for key in ids:
        row = local[key]
        if (row["origin"] != "local_photo" or row["observation_id"] != key
                or coordinate_frame(row) != (REGION_CROP, question["region_id"])
                or row["frame"] != frame or row["geometry"]["crop_shape"] != frame["shape"]
                or row["geometry"]["anchor_sha256"] != frame["anchor_sha256"]):
            raise ValueError("Incompatible registered observation")
    box = action["bbox_xyxy"]
    if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
        raise ValueError("Four integer pixel coordinates required")
    x, y, right, bottom = box
    height, width = frame["shape"]
    if not (0 <= x < right <= width and 0 <= y < bottom <= height):
        raise ValueError("Half-open rectangle is outside the region")
    return ids


def region_result(question, local, action, folder, *, replay=False):
    """Keep RGB unchanged. The last image is the separate geometric support mask."""
    ids = region_inputs(question, local, action)
    x, y, right, bottom = action["bbox_xyxy"]
    frame = question["frame"]
    crop_id = "crop-" + digest([question["question_id"], frame, action])[:24]
    images, files = [], []

    def attach(array, role, parent=None):
        path = folder / f"{crop_id}-{len(images)}.png"
        buffer = BytesIO()
        Image.fromarray(array).save(buffer, format="PNG")
        value = buffer.getvalue()
        expected = hash_bytes(value).hexdigest()
        if not replay and not path.exists():
            with path.open("xb") as stream:
                stream.write(value)
        if sha256(path) != expected:
            raise ValueError("Changed crop or support file")
        files.append({"role": role, "parent": parent, "sha256": expected})
        images.append({"type": "image", "path": str(path)})

    masks, parents = [], []
    for key in ids:
        row = local[key]
        if (sha256(row["image_path"]) != row["image_sha256"]
                or sha256(row["support_path"]) != row["support_sha256"]):
            raise ValueError("Local observation changed")
        support = _binary(Path("/"), row["support_path"])
        with Image.open(row["image_path"]) as image:
            if (image.mode != "RGB" or image.size != tuple(frame["shape"])[::-1]
                    or list(support.shape) != frame["shape"]):
                raise ValueError("Incompatible local pixel grid")
            attach(np.asarray(image.crop((x, y, right, bottom))), "rgb", key)
        mask = support[y:bottom, x:right]
        masks.append(mask)
        parents.append({"id": key, "date": row["date"], "supported": int(mask.sum()),
                        "image_sha256": row["image_sha256"],
                        "support_sha256": row["support_sha256"]})
    common = np.logical_and.reduce(masks)
    attach(common.astype(np.uint8) * 255, "common_support")
    return {"tool": action["type"], "crop_id": crop_id, "parents": parents, "files": files,
            "region_id": question["region_id"], "anchor_sha256": frame["anchor_sha256"],
            "bbox_xyxy": action["bbox_xyxy"], "coordinate_system": REGION_CROP,
            "shape": [bottom - y, right - x], "crop_to_region": [[1, 0, x], [0, 1, y], [0, 0, 1]],
            "common_pixels": int(common.sum()), "occlusion": "unknown",
            "limitation": "White = geometric support only. RGB black can be valid."}, images


def archive_allowed(question, *, legacy=False):
    if legacy:
        return not policy.local_scope(question["question"], policy.VERSION, task=question["task"])
    return policy.permission(question)["archive"]


def source_type(question, record, *, legacy=False):
    """Apply public scope before cutting the ranked list, and again before opening."""
    if not archive_allowed(question, legacy=legacy):
        return "archive_prohibited"
    # Only reuse the time and record-type filters. The model query has its own bound.
    access = None if legacy else policy.permission(question)
    rule = policy.archive_query(question, sys.maxsize, access)
    if ((legacy and policy.PHOTO_EXCLUSION.search(question["question"].casefold()))
            or (question["task"] == "archival_qa"
                and template.requirement(question, {}) == "document_passage")):
        rule["record_types"] = ["document"]
    return controls.policy_exclusion(record, rule)


def search_archive(search, question, result, limit, *, legacy=False):
    """Project the runner's frozen search into public metadata. No source body or pixels."""
    if not archive_allowed(question, legacy=legacy):
        raise ValueError("Archive prohibited for this question")
    ranking, excluded = [], []
    for hit in result.get("ranking", []):
        key = hit["evidence_id"]
        row = search.records[key]
        reason = source_type(question, row, legacy=legacy)
        if reason or row["access_status"] == "blocked":
            excluded.append({"evidence_id": key, "reason": reason or "access_blocked"})
        else:
            ranking.append(hit)
    matches = ranking[:limit]
    filtered = {**result, "base_ranking": result.get("ranking", []), "ranking": ranking,
                "policy_excluded": excluded, "matches": matches,
                "status": "ok" if matches else "no_matches"}
    candidates = []
    for number, hit in enumerate(matches, 1):
        row = search.records[hit["evidence_id"]]
        date = row["observation_date"]
        candidates.append({"evidence_id": row["evidence_id"], "rank": number,
                           "record_type": row["record_type"], "view_id": row["view_id"],
                           "capture": {k: date[k] for k in ("start", "end", "precision")},
                           "available_at": row["available_at"],
                           "title": (row["title"] or "")[:120]})
    return filtered, {"tool": "search_archive", "status": filtered["status"],
                      "candidates": candidates}


def openable(search, question, key, returned, *, legacy=False):
    """A capability belongs to this question and to the exact record returned to it."""
    if not isinstance(key, str) or key not in returned:
        raise ValueError("Choose a source returned for this question")
    row = search.records[key]
    if (returned[key] != (question["question_id"], digest(row))
            or key not in archive.ArchiveSearch.eligible(search, question)[0]
            or source_type(question, row, legacy=legacy)
            or search.identities.pending(row["building_id"])
            or not row["view_id"] or row["view_id"] != question["view_id"]
            or row["access_status"] == "blocked"):
        raise ValueError("Ineligible or changed source")
    rights = row["rights"]["statement"]
    if not isinstance(rights, str) or not rights.strip() or re.search(
            r"\b(blocked|denied|restricted|prohibited|unknown|all rights reserved|"
            r"not (?:allowed|permitted)|не разреш\w*|"
            r"no (?:use|display|access|redistribution)|do not (?:use|display)|"
            r"запрещ\w*|огранич\w*|неизвест\w*|все права защищены)\b", rights, re.I):
        raise ValueError("Missing or restricted source rights")
    if not re.search(
            r"\b(synthetic|public domain|cc0|cc[ -]by|creative commons|permitted|"
            r"allowed|разреш[её]н\w*|общественное достояние)\b", rights, re.I):
        raise ValueError("Missing or restricted source rights")
    if row["record_type"] in controls.PHOTOS:
        if row["access_status"] != "downloaded" or not controls.photo_hash(row):
            raise ValueError("No downloaded photograph")
    else:
        excerpt, _ = archive.source_excerpt(row, search.index["text_chars"])
        if not template.has_passage(row, excerpt):
            raise ValueError("No document passage in the permitted excerpt")
    return row


def open_source(search, question, key, returned, evidence, free_images, expose, *,
                legacy=False, photos_allowed=None):
    """Open exactly the requested ID. Never replace an omitted image with another source."""
    row = openable(search, question, key, returned, legacy=legacy)
    if key in evidence or sha256(search.index["corpus_path"]) != search.index["corpus_sha256"]:
        raise ValueError("Repeated source or changed corpus")
    for asset in row["assets"]:
        if sha256(archive._inside(search.root, asset["path"])) != asset["sha256"]:
            raise ValueError("Source asset changed")
    photo = controls.photo_hash(row)
    used = {r["image_sha256"]: k for k, r in evidence.items()
            if r["origin"] == "archive" and r.get("image_path")}
    result = {"tool": "open_source", "source_id": key, "record_sha256": digest(row)}
    if photo and (photo in used or not free_images):
        reason = "duplicate_display_file" if photo in used else "archive_image_limit"
        result.update(status="omitted", reason=reason, duplicate_of=used.get(photo))
        return result, []
    if photos_allowed is None:
        photos_allowed = legacy or policy.permission(question)["photos"]
    record, blocks = expose(search, {"evidence_id": key}, int(bool(photo)),
                            photos_allowed=photos_allowed)
    metadata = json.loads(blocks[0]["text"])
    for field in ("source_page_url", "media_url", "rights", "source_warnings"):
        metadata.pop(field)
    blocks[0]["text"] = json.dumps(metadata, ensure_ascii=False)
    evidence[key] = record
    return {**result, "status": "selected", "image_sha256": photo,
            "text_selection": record["text_selection"]}, blocks
