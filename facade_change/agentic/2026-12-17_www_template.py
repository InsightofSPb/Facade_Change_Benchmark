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
VERSION = "2026-12-18-v3"
PREVIOUS_VERSION = "2026-12-17-v2"
_V2_SHA256 = "9fbb12a3cd12973248f5f53ca6f773a677790d3a000b5396dbd1b5e94da6104b"
NODES = {
    "route": "verified local preparation and D v3",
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


def specification(*, previous=False):
    nodes = dict(NODES)
    if previous:
        nodes["route"] = "verified local preparation and D v2"
    exclusion = _V2_PHOTO_EXCLUSION if previous else policy.PHOTO_EXCLUSION
    return {"version": PREVIOUS_VERSION if previous else VERSION,
            "route": policy.PREVIOUS_VERSION if previous else policy.VERSION, "nodes": nodes,
            "public_terms": {"photo": policy.PHOTO.pattern, "photo_exclusion": exclusion.pattern,
                             "document": DOCUMENT.pattern, "archive": ARCHIVE.pattern},
            "requirements": list(LIMITATIONS), "abstention_decisions": list(ABSTAIN)}


def freeze(contract):
    contract[E] = specification()
    contract["implementation_sha256"][Path(__file__).name] = sha256(__file__)


def matches(contract, implementation, *, replay=False):
    hashes = contract.get("implementation_sha256", {})
    route = contract.get(policy.D)
    if not isinstance(route, dict):
        return False
    previous = replay and route.get("version") == policy.PREVIOUS_VERSION
    expected = specification(previous=previous)
    if previous:
        implementation = {**implementation, "2026-11-15_www_runner.py": policy.V2_PAIRED_RUNNER_SHA256}
    return (tuple(contract["conditions"]) == MODES and contract[E] == expected
            and route.get("version") == expected["route"]
            and hashes.get(Path(__file__).name) == (_V2_SHA256 if previous else sha256(__file__))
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
        if not decision["inputs"]["local_only"] and ARCHIVE.search(text):
            return "dated_archive_photo"
        return "dated_photo"
    # Scope each exclusion to its own photo term. Other positive photo mentions still need pixels.
    previous = decision.get("version") == policy.PREVIOUS_VERSION
    exclusion = _V2_PHOTO_EXCLUSION if previous else policy.PHOTO_EXCLUSION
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
    version = PREVIOUS_VERSION if decision.get("version") == policy.PREVIOUS_VERSION else VERSION
    return {"version": version, "requirement": need, "input_ids": list(metadata),
            "local_ids": local, "photo_ids": photos, "dated_photo_ids": dated,
            "passage_ids": passages, "usable_ids": usable,
            "action": "allow_answer" if usable else "abstain_only",
            "reason": "content_selected" if usable else "missing_" + need}


def limitation(check):
    return LIMITATIONS[check["requirement"]] if check["action"] == "abstain_only" else None


def verify_request(question, preparation, exposure, messages):
    """Recompute the public branch from a saved generation request, including retries."""
    expected = check(question, preparation, exposure["search_decision"], exposure["evidence"], messages)
    if expected != exposure.get("evidence_check"):
        raise ValueError("Saved E check differs from the request evidence")
    control = json.loads(messages[-1]["content"][0]["text"])
    reason = limitation(expected)
    if (control.get("required_decisions") != (ABSTAIN if reason else None)
            or control.get("selected_abstention_reason") != reason):
        raise ValueError("Saved E action differs from the public evidence check")
    return expected


def validate(answer, check):
    if answer["status"] == "abstained":
        return
    if check["action"] == "abstain_only":
        raise ValueError("This evidence permits only a justified abstention")
    ids = answer["observation_ids"] if answer["decision"] == "earliest_presence" else answer["citations"]
    if not set(ids).intersection(check["usable_ids"]):
        raise ValueError("The cited evidence lacks the required content for the public task")
