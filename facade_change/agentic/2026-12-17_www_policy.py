"""Versioned code decision for the paired WWW B+/D experiment."""
from __future__ import annotations

import importlib
from pathlib import Path
import re

from ..history_features import digest
from ..io import read_json, sha256

controls = importlib.import_module(".2026-12-16_www_controls", __package__)
VERSION = "2026-12-17-v2"
LEGACY_VERSION = "2026-12-17-v1"
# Read-only replay of the reviewed e96704b implementation. New plans always use VERSION.
_LEGACY_SHA256 = {
    "2026-12-17_www_policy.py": "48478d6c4e17dea62ac015b1e6984479d35611d893958a8af10986fe4aad7013",
    "2026-11-15_www_runner.py": "052b6967b33270c0a2dc47b9f371d957411a437f1aff0e3468e8e6f46caa80e9",
}
D = "policy_d"
MODES = (controls.PLUS, D)

# Public questions have no scope field. Recognize explicit restrictions in
# the wording, never the private question_scope or a date inferred from prose.
_LOCAL = re.compile(
    r"\b(?:среди|(?:только|исключительно)(?: по| на| из| в| среди)?) "
    r"(?:(?:показанн|предоставленн|представленн|приложенн|данн|эти|локальн)\w* ){1,3}"
    r"(?:(?:двух|двум|два) )?(?:наблюдени|снимк|фото|изображени|кадр|данн)\w*\b"
    r"|\b(?:без (?:обращения к |использования )?архив\w*|не используй(?:те)? архив\w*|"
    r"не обращай(?:ся|тесь) к архиву|без поиска в архиве)\b"
    r"|\b(?:local[- ]only|without (?:the )?archive|no archive search"
    r"|do not (?:search|use) (?:the )?archive)\b"
    r"|\b(?:among|only(?: among| from| using| use| in)?) (?:the )?(?:two )?"
    r"(?:supplied|shown|provided|local) (?:local )?(?:observations|photos|images)\b"
)
_PROHIBITION = re.compile(
    r"\b(?:не ищи(?:те)? (?:в |по )?архив\w*|не (?:проверяй(?:те)?|открывай(?:те)?) архив\w*"
    r"|do not search in (?:the )?archive|don['’]t search (?:in )?(?:the )?archive"
    r"|(?:только|исключительно) (?:по |на |из )?(?:двум|двух|два) "
    r"(?:предоставленн|показанн|приложенн)\w* (?:снимк|фото|наблюдени|изображени)\w*)\b"
)
_REQUEST = re.compile(
    r"\b(?:(?:проверь(?:те)?|ищи(?:те)?|поищи(?:те)?) (?:в )?архив\w*"
    r"|(?:check|search|consult) (?:in )?(?:the )?archive)\b"
)


def local_scope(text, version):
    """An explicit archive request can follow a description of the supplied photos."""
    text = " ".join(text.casefold().split())
    negations = ("не ", "not ", "не только ", "not only ")
    current = version == VERSION
    if current and any(not text[:m.start()].endswith(negations)
                       for m in _PROHIBITION.finditer(text)):
        return True
    requested = current and _REQUEST.search(text)
    for match in _LOCAL.finditer(text):
        if text[:match.start()].endswith(negations):
            continue
        if requested and match.group().startswith(("среди ", "among ")):
            continue
        return True
    return False


def decide(task, local_only, compared, common_pixels, record_limit):
    """One rule after verified local preparation. Geometry does not imply visibility."""
    if task == "temporal_change":
        if len(set(compared)) != 2:
            raise ValueError("Temporal QA needs two distinct dated observations")
        if not common_pixels:
            return "abstain", "no_common_support"
        return "local", "temporal_pair"
    if local_only:
        return "local", "explicit_local_only"
    if not record_limit:
        return "skip", "archive_record_limit"
    return "search", "open_archive_task"


def choice(mode, question, prepared, protocol, *, version=None):
    limit = protocol["max_archive_records"]
    if mode == controls.PLUS:
        return {"initiator": "code", "intent": "search", "action": "search",
                "reason": "fixed_plus", "budget_blocked": not limit}
    version = version or VERSION
    inputs = {"task": question["task"], "local_only": local_scope(question["question"], version),
              "compared": prepared["compared_observations"],
              "common_pixels": prepared["common_pixels"], "record_limit": limit}
    action, reason = decide(**inputs)
    return {"version": version, "initiator": "code", "inputs": inputs, "action": action,
            "intent": "search" if action == "skip" else action, "reason": reason,
            "budget_blocked": action == "skip"}


def freeze(contract, questions, preparations):
    protocol = contract["protocol"]
    for source in (__file__, controls.__file__):
        contract["implementation_sha256"][Path(source).name] = sha256(source)
    queries = [controls.query_policy(q, protocol["max_query_chars"]) for q in questions]
    decisions = {q["question_id"]: digest(choice(D, q, prep, protocol))
                 for q, prep in zip(questions, preparations)}
    contract[D] = {"version": VERSION, "policy_sha256": digest(queries), "decisions": decisions}


def verify_policy(contract, questions):
    policy = contract[D]
    expected = {Path(controls.__file__).name: sha256(controls.__file__)}
    if policy["version"] == LEGACY_VERSION:
        expected.update(_LEGACY_SHA256)
    else:
        expected[Path(__file__).name] = sha256(__file__)
    if any(contract["implementation_sha256"].get(k) != v for k, v in expected.items()):
        raise ValueError("Different B+/D implementation")
    queries = [controls.query_policy(q, contract["protocol"]["max_query_chars"]) for q in questions]
    if (policy["version"] not in (VERSION, LEGACY_VERSION)
            or digest(queries) != policy["policy_sha256"]
            or set(policy["decisions"]) != {q["question_id"] for q in questions}):
        raise ValueError("Different B+/D policy or cohort")


def checked_choice(contract, mode, question, prepared):
    decision = choice(mode, question, prepared, contract["protocol"],
                      version=contract[D]["version"])
    if mode == D and digest(decision) != contract[D]["decisions"][question["question_id"]]:
        raise ValueError("Decision differs from the frozen D policy")
    return decision


def legacy_timeout(version, tools):
    """Only v1 wrote this pre-dispatch time check as a failed archive call."""
    return (version == LEGACY_VERSION and len(tools) == 1
            and tools[0].get("error") == "QA time budget exhausted before retrieval")


def read_plan(path, contract, fingerprints):
    """Read only the completed RunStore manifest. No Oracle projection or private plan."""
    path = Path(path).expanduser().resolve()
    if path.name != "run.json":
        raise ValueError("Use --policy-d with the completed plan/run.json")
    link = {"path": str(path), "sha256": fingerprints.add(path)}
    plan = read_json(path)
    config = plan["config"]
    artifacts = plan.get("artifact_sha256", {})
    if (plan.get("kind") != "www_cohort_freeze" or plan["status"] != "completed"
            or plan["config_sha256"] != digest(config) or not artifacts.get("plan.private.json")
            or controls.BINDING in artifacts or not config.get("answers_sha256")
            or not config.get("inventory_sha256")
            or config["questions_sha256"] != contract["questions_sha256"]
            or config["execution_contract_sha256"] != digest(contract)):
        raise ValueError("B+/D requires the matching completed frozen plan")
    return link


def verify_link(root, record, contract, link, fingerprints):
    expected = record.get("artifact_sha256", {}).get("input_hashes.json")
    original = record.get("policy_plan")
    if not expected or not original:
        raise FileNotFoundError("Missing B+/D plan link")
    fingerprints.add(root / "input_hashes.json", expected)
    links = read_json(root / "input_hashes.json")
    if (record.get("kind") != "www_task_qa" or record.get("config") != contract
            or record["config_sha256"] != digest(contract)
            or original["sha256"] != link["sha256"]
            or links.get(original["path"]) != link["sha256"]):
        raise ValueError("B+/D execution used a different frozen plan")


def verify_private_plan(root, record, contract, plan_path, fingerprints):
    manifest = plan_path.parent / "run.json"
    link = read_plan(manifest, contract, fingerprints)
    verify_link(root, record, contract, link, fingerprints)
    if plan_path.name != "plan.private.json":
        raise ValueError("Expected the private artifact of the completed B+/D plan")
    fingerprints.add(plan_path, read_json(manifest)["artifact_sha256"]["plan.private.json"])


def check_review(labels, corpus_sha, records=None):
    """Optional offline judgments, independent of the public decision and cohort."""
    for label in labels.values():
        if "search_needed" in label and type(label["search_needed"]) is not bool:
            raise ValueError("Expected an independent boolean search_needed label")
        reviewed = controls.reviewed_corpus(label)
        if reviewed is not None and reviewed != corpus_sha:
            raise ValueError("Reviewed support and the frozen archive corpus hashes differ")
        if records is None or reviewed is None or label.get("archival_status") != "verified_useful":
            continue
        spans = label.get("supporting_text_spans", {})
        ids = label["supporting_evidence_ids"]
        if not isinstance(spans, dict) or set(spans) - set(ids):
            raise ValueError("Text offsets must name reviewed supports")
        for name in ids:
            if name in records and records[name]["record_type"] == "document":
                controls.text_span(label, records[name])
            elif name in records and name in spans:
                raise ValueError("Text offsets belong to documents")
