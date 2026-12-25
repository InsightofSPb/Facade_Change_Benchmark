"""Public, fixed evidence checks for the opt-in D/E comparison."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import re

from ..io import sha256

policy = importlib.import_module(".2026-12-17_www_policy", __package__)
E = "policy_e"
MODES = (policy.D, E)
VERSION = "2026-12-18-v4"
# The reviewed v2 and v3 pairs used the same version label for D and E.
_REPLAY_HASHES = {
    policy.V2: ("9fbb12a3cd12973248f5f53ca6f773a677790d3a000b5396dbd1b5e94da6104b", policy.V2_PAIRED_RUNNER_SHA256),
    policy.V3: ("4cb93d6340bedfb902cf183265e5f7bb2cfb72d38b8227f2f9b75487f9f54cae", policy.V3_RUNNER_SHA256),
}
NODES = {
    "route": "verified local preparation and D v4",
    "search": "search intent, one round if time and record budgets permit",
    "context": "local branch, record limit or completed search",
    "check": "E only, selected blocks meet the public task requirement",
    "generate": "answer budget remains, obey the final action constraint",
    "delivery": "saved request, worker status and verified evidence bytes",
    "validate": "successful reply, schema and admissible citations",
}
# Only saved D/E v2 requests used the direct exclusion without modifiers.
_V2_PHOTO_EXCLUSION = re.compile(
    r"\b(?:не\s+используй(?:те)?|без(?:\s+использования)?|"
    r"(?:(?:do\s+not|don['’]t)\s+use|without(?:\s+using)?)(?:\s+(?:the|any))?)\s+"
    + policy.PHOTO.pattern
)
DOCUMENT = re.compile(r"\b(?:документ\w*|текст\w*|отрыв\w*|documents?|text|passage)\b")
ARCHIVE = re.compile(r"\b(?:архив\w*|archiv\w*)\b")
ABSTAIN = ["insufficient_data", "incomparable"]
LIMITATIONS = {
    "temporal_pair": "Нет общей геометрической поддержки для сравнения требуемых дат.",
    "dated_photo": "Не показан снимок с подтверждённой датой съёмки.",
    "dated_archive_photo": "Не показан архивный снимок с подтверждённой датой съёмки.",
    "archive_photo": "Для ответа нужны пиксели архивного снимка.",
    "document_passage": "Для ответа нужен фрагмент текста документа.",
    "archive_content": "Не показаны пиксели архивного снимка или текст документа.",
}


def _version(route):
    return route if route in _REPLAY_HASHES else VERSION


def specification(*, route=None):
    route = route or policy.VERSION
    nodes = dict(NODES)
    if route == policy.V2:
        nodes["route"] = "verified local preparation and D v2"
    elif route == policy.V3:
        nodes["route"] = "verified local preparation and D v3"
    exclusion = _V2_PHOTO_EXCLUSION if route == policy.V2 else policy.PHOTO_EXCLUSION
    return {"version": _version(route), "route": route, "nodes": nodes,
            "public_terms": {"photo": policy.PHOTO.pattern, "photo_exclusion": exclusion.pattern,
                             "document": DOCUMENT.pattern, "archive": ARCHIVE.pattern},
            "requirements": list(LIMITATIONS), "abstention_decisions": list(ABSTAIN)}


def freeze(contract):
    contract[E] = specification()
    contract["implementation_sha256"][Path(__file__).name] = sha256(__file__)


def v4_hash(contract, replay):
    revision = policy.paired_revision(contract) if replay else None
    if revision == 5:
        return "eaa3d0e763518b349673f086cb800d4a279debf6ff15c9358b9f905675bff4da"
    if revision == 4:
        return "7442213a7e797d7784ac41d44406001526c4064f11678dc44b258541592e51f7"
    if revision == 3:
        return "ddee4a199ac2c3d5205794cfc8c6dbe58917549b943605a9cafb0b55b8d30a09"
    if replay and (policy.prior_v4(contract) or policy.reviewed_v4(contract)):
        return "552a67de9217093a5e743ccba635dfbf0b6b95f827e3b8ac0d076d7ee3f306e6"
    return sha256(__file__)


def matches(contract, implementation, *, replay=False):
    hashes = contract.get("implementation_sha256", {})
    rule = contract.get(policy.D)
    if not isinstance(rule, dict):
        return False
    route = rule.get("version")
    if route == policy.VERSION:
        template_hash = v4_hash(contract, replay)
    elif replay and isinstance(route, str) and route in _REPLAY_HASHES:
        template_hash, runner_hash = _REPLAY_HASHES[route]
        implementation = {**implementation, "2026-11-15_www_runner.py": runner_hash}
    else:
        return False
    return (tuple(contract["conditions"]) == MODES and contract[E] == specification(route=route)
            and hashes.get(Path(__file__).name) == template_hash
            and all(hashes.get(name) == value for name, value in implementation.items()))


def request_blocks(messages):
    metadata, images = {}, {}
    for message in messages:
        if message["role"] != "user":
            continue
        for block in message["content"]:
            if block["type"] == "image" and block.get("evidence_id"):
                images[block["evidence_id"]] = block["path"]
            elif block["type"] == "text":
                try:
                    value = json.loads(block["text"])
                except ValueError:
                    continue
                if isinstance(value, dict) and value.get("evidence_id"):
                    metadata[value["evidence_id"]] = value
    return metadata, images


def requirement(question, decision):
    text = question["question"].casefold()
    if question["task"] == "temporal_change":
        return "temporal_pair"
    if question["task"] == "earliest_evidence":
        if decision["inputs"].get("requirement_version") == policy.REQUIREMENT_VERSION:
            required = policy.requires_archive(text, ARCHIVE)
            return "dated_archive_photo" if required else "dated_photo"
        # Preserve the local-only shortcut for standalone D/E and old paired traces.
        if decision["inputs"].get("permission_version") == policy.PERMISSION_VERSION:
            text = policy.PHOTO_EXCLUSION.sub(" ", text)
        if not decision["inputs"]["local_only"] and ARCHIVE.search(text):
            return "dated_archive_photo"
        return "dated_photo"
    # Scope each exclusion to its own photo term. Other positive photo mentions still need pixels.
    exclusion = _V2_PHOTO_EXCLUSION if decision.get("version") == policy.V2 else policy.PHOTO_EXCLUSION
    remaining, excluded = exclusion.subn(" ", text)
    if policy.PHOTO.search(remaining):
        return "archive_photo"
    if excluded or DOCUMENT.search(remaining):
        return "document_passage"
    return "archive_content"


def has_passage(record, excerpt):
    """An archive prefix can end inside the title or publisher, before the first body byte."""
    header = "\n".join(record[k] for k in ("title", "publisher") if record.get(k))
    return bool(excerpt and excerpt.startswith(header) and excerpt[len(header):].strip())


def check(question, preparation, decision, evidence, messages):
    """Inspect the exact selected blocks. A selected block is not yet a delivery."""
    metadata, images = request_blocks(messages)
    need = requirement(question, decision)
    local, photos, dated, passages = [], [], [], []
    for name, block in metadata.items():
        record = evidence[name]
        pixels = name in images and images[name] == record.get("image_path")
        if record["origin"] == "local_photo":
            if pixels and block.get("date") and block["date"] == record["date"]:
                local.append(name)
        elif record["record_type"] in policy.controls.PHOTOS:
            if pixels and block.get("image_exposed"):
                photos.append(name)
                date = block["observation_date"]
                if (date == record["observation_date"] and date["start"] and date["end"]
                        and date["precision"] in ("year", "month", "day", "interval")):
                    dated.append(name)
        elif record["record_type"] == "document" and has_passage(record, block.get("source_excerpt")):
            passages.append(name)

    pair = preparation["compared_observations"]
    comparable = preparation["common_pixels"] and set(pair) <= set(local)
    usable = {
        "temporal_pair": pair if comparable else [],
        "dated_photo": local + dated,
        "dated_archive_photo": dated,
        "archive_photo": photos,
        "document_passage": passages,
        "archive_content": photos + passages,
    }[need]
    version = _version(decision.get("version"))
    return {"version": version, "requirement": need, "input_ids": list(metadata),
            "local_ids": local, "photo_ids": photos, "dated_photo_ids": dated,
            "passage_ids": passages, "usable_ids": usable,
            "action": "allow_answer" if usable else "abstain_only",
            "reason": "content_selected" if usable else "missing_" + need}


def limitation(check):
    return LIMITATIONS[check["requirement"]] if check["action"] == "abstain_only" else None


def verify_local_images(question, preparation, messages, *, region_actions=()):
    """Check every image block, including duplicate IDs which request_blocks coalesces."""
    local = {o["observation_id"]: o["rgb_path"] for o in question["observations"]}
    selected = preparation.get("selected_observations")
    for index, message in enumerate(messages):
        blocks = message["content"]
        images = [b for b in blocks if b["type"] == "image"]
        if index == 1:
            ids = [b.get("evidence_id") for b in images]
            if ((selected is not None and ids != selected)
                    or any(k not in local or b["path"] != local[k] for k, b in zip(ids, images))):
                raise ValueError("Different local image blocks")
        elif images:
            # Adaptive replay and diagnosis separately verify each derived file and mask.
            if (not region_actions or message["role"] != "user" or blocks[0]["type"] != "text"
                    or json.loads(blocks[0]["text"]).get("tool") not in region_actions
                    or any("evidence_id" in b for b in images)):
                raise ValueError("Unexpected archive image block")
        if message["role"] != "user":
            continue
        for block in blocks:
            if block["type"] == "text" and block["text"].lstrip().startswith("{"):
                meta = json.loads(block["text"])
                if meta.get("origin") == "archive" and (
                        meta.get("image_exposed") or meta.get("observation_id")):
                    raise ValueError("Unexpected archive image metadata")


def verify_request(question, preparation, exposure, messages):
    """Recompute the public branch from a saved generation request, including retries."""
    if not policy.photos_allowed(exposure["search_decision"]):
        verify_local_images(question, preparation, messages)
    expected = check(question, preparation, exposure["search_decision"], exposure["evidence"], messages)
    if expected != exposure.get("evidence_check"):
        raise ValueError("Saved E check differs from the request evidence")
    control = json.loads(messages[-1]["content"][0]["text"])
    reason = limitation(expected)
    if (control.get("required_decisions") != (ABSTAIN if reason else None)
            or control.get("selected_abstention_reason") != reason):
        raise ValueError("Saved E action differs from the public evidence check")
    return expected


def validate_abstention(answer, check):
    """Historical Adaptive checked the reason and date only, without a source check."""
    if not any(reason.strip() for reason in answer["limitations"]):
        raise ValueError("Abstention requires a nonblank limitation")
    if answer["date_interval"] is not None:
        raise ValueError("Abstention requires date_interval=null")
    if (check is not None and check["requirement"] == "dated_archive_photo"
            and not check["usable_ids"] and answer["observation_ids"]):
        raise ValueError("Cannot select an earliest observation without a usable archive photo")


def validate(answer, check, *, shared_abstention=False):
    if answer["status"] == "abstained":
        if shared_abstention:
            validate_abstention(answer, check)
        return
    if check["action"] == "abstain_only":
        raise ValueError("This evidence permits only a justified abstention")
    ids = answer["observation_ids"] if answer["decision"] == "earliest_presence" else answer["citations"]
    if not set(ids).intersection(check["usable_ids"]):
        raise ValueError("The cited evidence lacks the required content for the public task")
