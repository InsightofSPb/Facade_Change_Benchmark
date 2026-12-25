"""Versioned code decision for the paired WWW B+/D experiment."""
from __future__ import annotations

import importlib
from pathlib import Path
import re

from ..history_features import digest
from ..io import read_json, sha256

controls = importlib.import_module(".2026-12-16_www_controls", __package__)
VERSION = "2026-12-18-v4"
PERMISSION_VERSION = "2026-12-21-www-archive-permission-v2"
FIRST_PERMISSION_VERSION = "2026-12-21-www-archive-permission-v1"
REQUIREMENT_VERSION = "2026-12-21-www-archive-requirement-v1"
V3 = "2026-12-18-v3"
V2 = "2026-12-17-v2"
LEGACY_VERSION = "2026-12-17-v1"
# Read-only replay of reviewed implementations. D v2 ran in both B+/D and D/E.
_LEGACY_SHA256 = {
    "2026-12-17_www_policy.py": "48478d6c4e17dea62ac015b1e6984479d35611d893958a8af10986fe4aad7013",
    "2026-11-15_www_runner.py": "052b6967b33270c0a2dc47b9f371d957411a437f1aff0e3468e8e6f46caa80e9",
}
_V2_POLICY_SHA256 = "3a20e5e89ad80ef517d65a41635a8c7c5a7e177825ac4d4da167cb7e4d1e5587"
_V2_RUNNER_SHA256 = "703801d9ca26df18e90b3a9113b694767adab53f06824c6e5067c15f97b81cca"
V2_PAIRED_RUNNER_SHA256 = "502cf614abe88ad129b3d6e59ebae812a310e523d4e36e3ac1a9ca55d7661e90"
_V3_POLICY_SHA256 = "c13a55f3fadd1e0688e99e8324d02f894ce1fdd6ede7f355ecf1c502eee2755d"
V3_RUNNER_SHA256 = "c8c157898a072f5fd055c9f149b43bd0deb5581a1e077d6fc156911a68de3711"
D = "policy_d"
MODES = (controls.PLUS, D)

# D and E ignore the same bounded mention in archival QA. Never skip intervening clauses.
PHOTO = re.compile(r"\b(?:фото\w*|снимок|снимк\w*|изображени\w*|кадр\w*|photos?|photographs?|images?|pictures?)\b")
PHOTO_EXCLUSION = re.compile(
    r"\b(?:(?:не\s+используй(?:те)?|без(?:\s+использования)?)"
    r"(?:\s+(?:архивн|стар)(?:ые|ых|ую|ое|ый|ой|ого))?|"
    r"(?:(?:do\s+not|don['’]t)\s+use|without(?:\s+using)?)(?:\s+(?:the|any))?"
    r"(?:\s+(?:archival|old))?)\s+" + PHOTO.pattern
)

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
# Only archival QA adds these forms. The object must be the whole word "archive".
_ARCHIVAL_QA_BAN = re.compile(r"\b(?:don['’]t use|without using) (?:the )?archive\b")
_REQUEST = re.compile(
    r"\b(?:(?:проверь(?:те)?|ищи(?:те)?|поищи(?:те)?) (?:в )?архив\w*"
    r"|(?:check|search|consult) (?:in )?(?:the )?archive)\b"
)


def _negated(match):
    prefixes = ("не ", "not ", "не только ", "not only ")
    return match.string.endswith(prefixes, 0, match.start())


def requires_archive(text, archive_term):
    """A prohibition masks its own archive mention, never a separate source request."""
    text = PHOTO_EXCLUSION.sub(" ", " ".join(text.casefold().split()))
    bans = [m.span() for pattern in (_ARCHIVAL_QA_BAN, _PROHIBITION, _LOCAL)
            for m in pattern.finditer(text) if not _negated(m)]
    return any(not any(start <= word.start() < end for start, end in bans)
               for word in archive_term.finditer(text))


def local_scope(text, version, *, task="archival_qa"):
    """Decide whether the public wording rules out searching the archive."""
    text = " ".join(text.casefold().split())
    if task == "archival_qa" and version in (V3, VERSION):
        text = PHOTO_EXCLUSION.sub(" ", text)

    def prohibited(pattern):
        return any(not _negated(m) for m in pattern.finditer(text))

    if task == "archival_qa" and version == VERSION and prohibited(_ARCHIVAL_QA_BAN):
        return True
    explicit_scope = version in (V2, V3, VERSION)
    if explicit_scope and prohibited(_PROHIBITION):
        return True
    requested = explicit_scope and _REQUEST.search(text)
    for match in _LOCAL.finditer(text):
        if _negated(match):
            continue
        if requested and match.group().startswith(("среди ", "among ")):
            continue
        return True
    return False


def permission(question):
    """The new E/adaptive pair applies the bounded archival QA bans to every task."""
    text = question["question"]
    archive = not local_scope(text, VERSION, task="archival_qa")
    return {"archive": archive, "photos": archive and not PHOTO_EXCLUSION.search(text.casefold())}


def checked_permission(contract, question):
    """Older contracts have only their original versioned D decision."""
    paired = contract.get("adaptive", {})
    if "permissions" not in paired:
        return None
    expected = permission(question)
    version = FIRST_PERMISSION_VERSION if paired_revision(contract) == 2 else PERMISSION_VERSION
    if (paired.get("permission_version") != version
            or paired["permissions"].get(question["question_id"]) != expected):
        raise ValueError("Archive permission differs from the frozen public question")
    return expected


def archive_query(question, maximum, access):
    rule = controls.query_policy(question, maximum)
    if access is not None and not access["photos"]:
        rule["record_types"] = ["document"] if access["archive"] else []
    return rule


def photos_allowed(decision):
    """Earlier contracts had no display restriction on document attachments."""
    inputs = (decision or {}).get("inputs", {})
    return (inputs.get("permission_version") != PERMISSION_VERSION
            or inputs["archive_permission"]["photos"])


def verify_access(contract, question, exposure, ledger):
    """Reject disallowed dispatch or selection even when the final has no citation."""
    access = checked_permission(contract, question)
    if access is None:
        return
    records = [r for r in exposure.get("evidence", {}).values() if r["origin"] == "archive"]
    if not access["archive"] and (
            records or exposure.get("tools") or ledger.get("retrieval_rounds")
            or any(c["role"] == "jina" for c in ledger.get("calls", []))):
        raise ValueError("Archive activity despite a public restriction")
    if not access["photos"] and any(r["record_type"] in controls.PHOTOS for r in records):
        raise ValueError("Archive photograph despite a public restriction")
    if access["photos"] or contract["adaptive"]["permission_version"] != PERMISSION_VERSION:
        return
    if "search_decision" in exposure and photos_allowed(exposure["search_decision"]):
        raise ValueError("Different archive image permission")
    local = {o["observation_id"]: o for o in question["observations"]}
    for key, row in exposure.get("evidence", {}).items():
        if key in local:
            if (row["origin"] != "local_photo" or row["image_path"] != local[key]["rgb_path"]
                    or row["image_sha256"] != local[key]["rgb_sha256"]):
                raise ValueError("Different local photograph")
            continue
        if (row["origin"] != "archive" or row["record_type"] != "document"
                or row.get("image_path") or row.get("image_sha256") or row.get("observation_id")
                or row.get("image_exposed")):
            raise ValueError("Archive image despite a public restriction")
        omitted = [a["sha256"] for a in controls.archive.image_assets(row)]
        reason = "archive_photos_excluded" if omitted else None
        if row.get("omitted_image_assets") != omitted or row.get("image_omission_reason") != reason:
            raise ValueError("Different archive image omissions")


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


def choice(mode, question, prepared, protocol, *, version=None, access=None,
           permission_version=None, requirement_version=REQUIREMENT_VERSION):
    limit = protocol["max_archive_records"]
    if mode == controls.PLUS:
        return {"initiator": "code", "intent": "search", "action": "search",
                "reason": "fixed_plus", "budget_blocked": not limit}
    version = version or VERSION
    local = (local_scope(question["question"], version, task=question["task"])
             if access is None else not access["archive"])
    inputs = {"task": question["task"], "local_only": local,
              "compared": prepared["compared_observations"],
              "common_pixels": prepared["common_pixels"], "record_limit": limit}
    action, reason = decide(**inputs)
    if access is not None:
        inputs["archive_permission"] = access
        if permission_version != FIRST_PERMISSION_VERSION:
            inputs["permission_version"] = permission_version or PERMISSION_VERSION
            if question["task"] == "earliest_evidence" and requirement_version is not None:
                inputs["requirement_version"] = requirement_version
    return {"version": version, "initiator": "code", "inputs": inputs, "action": action,
            "intent": "search" if action == "skip" else action, "reason": reason,
            "budget_blocked": action == "skip"}


def public_terms(*, version=None):
    terms = {"local": _LOCAL.pattern, "prohibition": _PROHIBITION.pattern,
             "request": _REQUEST.pattern, "photo_exclusion": PHOTO_EXCLUSION.pattern}
    if version is None or version == VERSION:
        terms["archival_qa_ban"] = _ARCHIVAL_QA_BAN.pattern
    return terms


def queries_for(contract, questions):
    maximum = contract["protocol"]["max_query_chars"]
    return [archive_query(q, maximum, checked_permission(contract, q)) for q in questions]


def freeze(contract, questions, preparations):
    protocol = contract["protocol"]
    for source in (__file__, controls.__file__):
        contract["implementation_sha256"][Path(source).name] = sha256(source)
    queries = queries_for(contract, questions)
    requirement_version = contract.get("adaptive", {}).get("requirement_version")
    decisions = {}
    for question, prepared in zip(questions, preparations):
        access = checked_permission(contract, question)
        decision = choice(D, question, prepared, protocol, access=access,
                          requirement_version=requirement_version)
        decisions[question["question_id"]] = digest(decision)
    contract[D] = {"version": VERSION, "public_terms": public_terms(),
                   "policy_sha256": digest(queries), "decisions": decisions}


def prior_v4(contract):
    """Only offline readers may accept the last fixed D/E sources from before R1.4."""
    hashes = contract.get("implementation_sha256", {})
    return (isinstance(contract.get(D), dict) and contract[D].get("version") == VERSION
            and "adaptive" not in contract
            and hashes.get(Path(__file__).name)
            == "ffbf7f472279da6c50bf33052988b67f530270acf14c0334cbcbd05b32d44c30"
            and hashes.get("2026-11-15_www_runner.py") in (
                V3_RUNNER_SHA256,
                "ddad4538604f574cc6ee3ed4d4350347851f75f82124580e33f3e6939b78fb98"))


_PAIRED_REVISIONS = {
    # Exact (router, runner) hashes for 7b33aca, 97295eb, 1841792, 22bcd32, 932f8a6.
    ("4980dcdbfa6eb29c1fea7acd8875ca67a38291bf6da690617abb0f841455b162",
     "9a439f8f5fc4c4bf7629c0b3ec986398665af456166175ea376a89021c049883"): 1,
    ("ea3f5313ec780979729e16f578ea368bcff990338abd057a47289ff17e883897",
     "8421376faa821840e974dd530fe8b184688577ad49d7ca94562fcd9f7356046c"): 2,
    ("307c11e10d950b0a48b10ec2d32d50590bef4e1e479b2353df68fd50431e03af",
     "42814ad049562d43ba3068f524ec5a65cf221fd55ec2bb93dd172e3b5090d512"): 3,
    ("eb6d6aeb3a33f646915ebe78771d7cc103fa19c8bc3dbcc8d78f0f1bfcb300b6",
     "42814ad049562d43ba3068f524ec5a65cf221fd55ec2bb93dd172e3b5090d512"): 4,
    ("c85f00c666e3c07ec40f1284d3006c23389ee524e395ec67a88098aa63c352fc",
     "c9789b8f7a6bce4baac75a9b615bb335c8d962dcd253ac9e8bce9efa56a34d91"): 5,
}


def paired_revision(contract):
    hashes = contract.get("implementation_sha256", {})
    pair = hashes.get(Path(__file__).name), hashes.get("2026-11-15_www_runner.py")
    if all(isinstance(value, str) for value in pair):
        return _PAIRED_REVISIONS.get(pair)
    return None


def reviewed_v4(contract):
    """Allow these D v4 implementations only for historical diagnosis."""
    return paired_revision(contract) is not None


def matches(contract, *, replay=False):
    """Allow pinned historical implementations only when reading saved results."""
    rule = contract[D]
    hashes = contract.get("implementation_sha256", {})
    keys = {"version", "policy_sha256", "decisions"}
    if hashes.get(Path(controls.__file__).name) != sha256(controls.__file__):
        return False
    runner = Path(__file__).with_name("2026-11-15_www_runner.py")
    version = rule.get("version")
    if replay and version == VERSION and (prior_v4(contract) or reviewed_v4(contract)):
        return set(rule) == keys | {"public_terms"} and rule["public_terms"] == public_terms()
    if version == VERSION or (replay and version == V3):
        return (set(rule) == keys | {"public_terms"} and rule["public_terms"] == public_terms(version=version)
                and hashes.get(Path(__file__).name) == (_V3_POLICY_SHA256 if version == V3 else sha256(__file__))
                and hashes.get(runner.name) == (V3_RUNNER_SHA256 if version == V3 else sha256(runner)))
    if not replay or set(rule) != keys:
        return False
    if version == LEGACY_VERSION:
        return all(hashes.get(k) == v for k, v in _LEGACY_SHA256.items())
    return (version == V2 and hashes.get(Path(__file__).name) == _V2_POLICY_SHA256
            and hashes.get(runner.name) in (_V2_RUNNER_SHA256, V2_PAIRED_RUNNER_SHA256))


def verify_policy(contract, questions, *, replay=False):
    policy = contract[D]
    if not matches(contract, replay=replay):
        raise ValueError("Different B+/D implementation")
    queries = queries_for(contract, questions)
    if (digest(queries) != policy["policy_sha256"]
            or set(policy["decisions"]) != {q["question_id"] for q in questions}):
        raise ValueError("Different B+/D policy or cohort")


def checked_choice(contract, mode, question, prepared):
    access = checked_permission(contract, question)
    paired = contract.get("adaptive", {})
    decision = choice(mode, question, prepared, contract["protocol"],
                      version=contract[D]["version"], access=access,
                      permission_version=paired.get("permission_version"),
                      requirement_version=paired.get("requirement_version"))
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
            or config.get("adaptive_f") != contract.get("adaptive_f")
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
