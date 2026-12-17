"""Public fixed-search policy and the answer-free, plan-bound WWW control."""
from __future__ import annotations

from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import unicodedata

from ..history_features import digest
from ..io import read_json, sha256
from .store import _id

archive = importlib.import_module(".2026-11-15_www_archive", __package__)

PLUS = "fixed_retrieval_plus"
ORACLE = "oracle"
MODES = ("fixed_retrieval", PLUS, ORACLE)
BINDING = "2026-12-16-oracle.private.json"
PHOTOS = ("image", "image_in_document")


def query_policy(question, maximum):
    """Only temporal_change declares a comparison window in task_dates."""
    task = question["task"]
    dates = question["task_dates"]
    suffix = " | " + question["building_id"]
    original = question["question"] + suffix + " | " + ", ".join(dates)
    types = list(PHOTOS)
    if task == "archival_qa":
        types.append("document")
    rule = {"temporal_change": "capture_overlaps_comparison",
            "earliest_evidence": "open_earliest",
            "archival_qa": "open_archive"}[task]
    window = None
    if task == "temporal_change":
        window = [min(dates, key=_start), max(dates, key=lambda x: archive._date(x, "task_date"))]
        suffix += " | " + ", ".join(dates)
    # No stop words or extraction of dates from prose. In particular keep
    # negation, uncertainty and restrictions to the supplied observations.
    clean = " ".join(unicodedata.normalize("NFC", question["question"]).split())
    query = clean + suffix
    if not clean or len(query) > maximum:
        raise ValueError("B+ cannot preserve question scope within the fixed query cap")
    return {"original_query": original, "query": query, "record_types": types,
            "date_rule": rule, "observation_window": window,
            "knowledge_cutoff": question["knowledge_cutoff"]}


def _start(value):
    """Earliest possible instant, retaining the source precision in the log."""
    if len(value) in (4, 7, 10):
        day = value + {4: "-01-01", 7: "-01", 10: ""}[len(value)]
        return datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()
    return archive._date(value, "instant")


def policy_exclusion(record, policy):
    if record["record_type"] not in policy["record_types"]:
        return "source_type"
    window = policy["observation_window"]
    date = record["observation_date"]
    if window:
        if date["start"] is None:
            return "unknown_observation_date"
        if (archive._date(date["end"], "capture") < _start(window[0])
                or _start(date["start"]) > archive._date(window[1], "comparison")):
            return "outside_observation_window"
    return None


def select(result, records, policy, limit):
    """Filter the existing complete ranking before taking K. Never rescore."""
    ranked, excluded = [], []
    raw = result.get("ranking", [])
    for match in raw:
        name = match["evidence_id"]
        reason = policy_exclusion(records[name], policy)
        if reason:
            excluded.append({"evidence_id": name, "reason": reason})
        else:
            ranked.append(match)
    return {**result, "policy": policy, "base_ranking": raw,
            "policy_excluded": excluded, "ranking": ranked,
            "matches": ranked[:limit], "status": "ok" if ranked else "no_matches"}


def photo_hash(record):
    if record and record["record_type"] in PHOTOS:
        images = archive.image_assets(record)
        if images:
            return images[0]["sha256"]
    return None


def text_span(label, record):
    """Private reviewed offsets in source_text, defaulting to the whole body."""
    body = record["source_text"] or ""
    spans = label.get("supporting_text_spans", {})
    span = spans.get(record["evidence_id"], [0, len(body)])
    if not body.strip() and record["evidence_id"] not in spans:
        return None
    if (not isinstance(span, list) or len(span) != 2 or any(type(i) is not int for i in span)
            or not 0 <= span[0] < span[1] <= len(body) or not body[slice(*span)].strip()):
        raise ValueError("Expected reviewed nonempty [start, end) in source_text")
    return span


def contains_span(record, excerpt, span):
    # A title repeating the passage cannot substitute for the body.
    if not span or not excerpt:
        return False
    header = "\n".join(record[k] for k in ("title", "publisher") if record[k])
    offset = len(header) + bool(header)
    start, end = span
    return (len(excerpt) >= offset + end
            and excerpt[offset + start:offset + end] == record["source_text"][start:end])


def reviewed_corpus(label):
    """Use only the approved review revision, including the existing earliest binding."""
    return label.get("archive_corpus_sha256", (label.get("earliest_archive") or {}).get("corpus_sha256"))


def selection(questions, labels, search):
    """Called offline only. Project reviewed sources, never answers or search need."""
    selected = {}
    records = search.records
    for q in questions:
        qid = q["question_id"]
        label = labels[qid]
        local = {o["observation_id"] for o in q["observations"]}
        ids = [k for k in label.get("supporting_evidence_ids", []) if k not in local]
        if "search_needed" in label and type(label["search_needed"]) is not bool:
            raise ValueError("Only an independent boolean search_needed label is allowed")
        # The imported corpus binds every alternative, its source_text and the
        # hashes of its image assets. Never infer this digest from the active index.
        reviewed = reviewed_corpus(label)
        if reviewed is not None and reviewed != search.index["corpus_sha256"]:
            raise ValueError("Reviewed support and the frozen archive corpus hashes differ")
        name = label.get("oracle_evidence_id", ids[0] if len(ids) == 1 else None)
        if label.get("archival_status") != "verified_useful" or name not in ids:
            raise ValueError("Diagnostic requires a unique reviewed archive support "
                             "or explicit reviewed oracle_evidence_id among verified supports")
        if reviewed is None:
            selected[qid] = None
            continue
        spans = label.get("supporting_text_spans", {})
        if not isinstance(spans, dict) or set(spans) - set(ids):
            raise ValueError("Text offsets must name reviewed archive sources")
        for key in ids:
            if key in records and records[key]["record_type"] == "document":
                text_span(label, records[key])
            elif key in spans and key in records:
                raise ValueError("Text offsets belong to documents")
        record = records.get(name)
        selected[qid] = {
            "evidence_id": _id(name, "evidence_id"),
            "record_sha256": digest(record) if record else None,
            "asset_sha256": photo_hash(record),
            "text_span": (text_span(label, record)
                          if record and record["record_type"] == "document" else None),
        }
    return selected


def freeze(contract, questions, selected):
    if not contract["archive_index_sha256"] or set(selected) != {q["question_id"] for q in questions}:
        raise ValueError("Diagnostic requires a frozen archive and the same reviewed cohort")
    for row in selected.values():
        if row is not None and set(row) != {"evidence_id", "record_sha256", "asset_sha256", "text_span"}:
            raise ValueError("Expected only the reviewed source binding")
    limit = contract["protocol"]["max_query_chars"]
    policies = [query_policy(q, limit) for q in questions]
    contract["implementation_sha256"][Path(__file__).name] = sha256(__file__)
    contract["diagnostic"] = {"policy_sha256": digest(policies),
                              "selection_sha256": digest(selected)}


def plan_manifest(folder, fingerprints):
    """The completed manifest binds both the private cohort and the narrow projection."""
    manifest = folder / "run.json"
    manifest_sha = fingerprints.add(manifest)
    plan = read_json(manifest)
    artifacts = plan.get("artifact_sha256", {})
    if (plan.get("kind") != "www_cohort_freeze" or plan["status"] != "completed"
            or plan["config_sha256"] != digest(plan["config"])
            or not artifacts.get("plan.private.json") or not artifacts.get(BINDING)
            or not plan["config"].get("answers_sha256") or not plan["config"].get("inventory_sha256")):
        raise ValueError("Expected the diagnostic binding of a completed plan")
    return plan, manifest_sha


def read_binding(path, contract, questions, fingerprints):
    """Inference reads only the narrow projection and its terminal RunStore manifest."""
    path = Path(path).expanduser().resolve()
    if path.name != BINDING:
        raise ValueError("Expected the diagnostic binding of a completed plan")
    plan, _ = plan_manifest(path.parent, fingerprints)
    fingerprints.add(path, plan["artifact_sha256"][BINDING])
    selected = read_json(path)
    freeze(contract, questions, selected)
    if plan["config"]["execution_contract_sha256"] != digest(contract):
        raise ValueError("Diagnostic inputs or policy differ from the frozen plan")
    return selected


def plan_inputs(links):
    """Only the two plan inputs belong to offline quality, independent of call traces."""
    return {Path(name).parent for name in links if Path(name).name == BINDING}


def verify_plan_link(root, record, folder, fingerprints, *, private_plan=None):
    """Require the original, artifact-bound input snapshot even for partial runs."""
    expected = record.get("artifact_sha256", {}).get("input_hashes.json")
    if not expected:
        raise FileNotFoundError("Missing diagnostic plan link")
    fingerprints.add(root / "input_hashes.json", expected)
    links = read_json(root / "input_hashes.json")
    originals = plan_inputs(links)
    if not originals:
        raise FileNotFoundError("Missing diagnostic plan link")
    if len(originals) != 1:
        raise ValueError("Ambiguous diagnostic plan link")
    original, = originals
    if not links.get(str(original / "run.json")):
        raise FileNotFoundError("Missing diagnostic plan manifest link")
    plan, manifest_sha = plan_manifest(folder, fingerprints)
    if (links[str(original / "run.json")] != manifest_sha
            or links[str(original / BINDING)] != plan["artifact_sha256"][BINDING]):
        raise ValueError("Diagnostic execution used a different frozen plan")
    if (record.get("kind") != "www_task_qa" or record.get("config_sha256") != digest(record["config"])
            or record["config_sha256"] != plan["config"]["execution_contract_sha256"]):
        raise ValueError("Diagnostic execution contract differs from the frozen plan")
    if private_plan is not None:
        if private_plan != folder / "plan.private.json":
            raise ValueError("Expected the private artifact of the completed diagnostic plan")
        fingerprints.add(folder / BINDING, plan["artifact_sha256"][BINDING])
        fingerprints.add(private_plan, plan["artifact_sha256"]["plan.private.json"])


def unavailable(search, question, binding, protocol):
    if binding is None:
        return "missing_review_provenance"
    name = binding["evidence_id"]
    record = search.records.get(name)
    if record is None:
        return "missing_source"
    if digest(record) != binding["record_sha256"]:
        raise ValueError("Oracle source differs from the frozen record")
    allowed, excluded = search.eligible(question)
    if name not in allowed:
        return next(r["reason"] for r in excluded if r["evidence_id"] == name)
    if not protocol["max_archive_records"]:
        return "archive_record_limit"
    if record["record_type"] in PHOTOS and not protocol["max_archive_images"]:
        return "archive_image_limit"
    return None


def missing_content(record, blocks, binding):
    """Check the exact standard blocks, before asking for an answer."""
    if record["record_type"] in PHOTOS:
        images = [b for b in blocks if b["type"] == "image"]
        if (len(images) != 1 or images[0]["evidence_id"] != binding["evidence_id"]
                or sha256(images[0]["path"]) != binding["asset_sha256"]):
            return "required_image_unavailable"
    else:
        excerpt = json.loads(blocks[0]["text"])["source_excerpt"]
        if not contains_span(record, excerpt, binding["text_span"]):
            return "supporting_text_outside_excerpt"
    return None
