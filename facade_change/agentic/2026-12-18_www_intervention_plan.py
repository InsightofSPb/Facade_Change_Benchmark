"""Freeze reviewed photographic present-by interventions without starting workers."""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import shutil
import unicodedata
from urllib.parse import unquote

from PIL import Image

from ..history_features import Fingerprints, digest
from ..io import read_json, sha256, write_json
from .store import temporal_value

diag = importlib.import_module(".2026-12-16_www_diagnose", __package__)
runner, qa, controls = diag.runner, diag.qa, diag.controls
archive, policy = runner.archive, runner.policy
require = diag.require

VERSION = "2026-12-18-v1"
SCORING_REVISION = "2026-12-18-v2"
VARIANTS = ("Original", "Relocated", "Removed", "Distractor", "Restored", "Oracle")
PAIRS = [["Original", "Relocated"], ["Original", "Removed"], ["Removed", "Distractor"],
         ["Removed", "Restored"], ["Original", "Restored"], ["Relocated", "Oracle"]]


def reference(path):
    return {"path": str(Path(path).resolve()), "sha256": sha256(path)}


def bound(link, fp):
    require(set(link) == {"path", "sha256"} and Path(link["path"]).is_absolute()
            and link["sha256"], "expected_absolute_hash_bound_input")
    return qa.read_bound(link["path"], fp, link["sha256"])


def recorded(path, fp, kind):
    root = Path(path).parent
    run = qa.read_bound(root / "run.json", fp)
    require(run["kind"] == kind and run["status"] == "completed"
            and run["artifact_sha256"][Path(path).name] == fp.add(path),
            "unverified_" + kind)
    runner._verify_recorded_artifacts(root, fp.files)


def check_index(pool, raw, calls):
    """Bind every retained vector to an exact saved embedding input and response."""
    expected = []
    for key, record in sorted(pool.records.items()):
        text, selection = archive.source_excerpt(record, raw["text_chars"])
        if text:
            expected.append((key, selection, "text", {"op": "embed", "texts": [text]}))
        for asset in record["assets"]:
            if asset["media_type"].startswith("image/"):
                path = archive._inside(pool.root, asset["path"])
                expected.append((key, selection, "image", {"op": "embed", "image_paths": [str(path)]}))
    require(len(expected) == len(calls) == len(raw["entries"]) == len(raw["resource_contracts"]),
            "incomplete_embedding_history")
    for i, (key, selection, modality, request) in enumerate(expected):
        call = calls[i]
        require(call["evidence_id"] == key and call["request"] == request, "index_input_mismatch")
        vector, space = archive.checked_embedding(call["response"], pool.synthetic)
        require(raw["entries"][i] == {
            "evidence_id": key, "record_sha256": digest(pool.records[key]), "text_selection": selection,
            "modality": modality, "vector": vector,
        } and raw["space"] == space and raw["resource_contracts"][i]
                == call["response"].get("provenance", {}).get("resources", []), "index_embedding_mismatch")


def check_scope(question, label):
    wording = " ".join(question["question"].casefold().split())
    require(question["task"] == "earliest_evidence"
            and label.get("question_scope") != "supplied_observations"
            and not any(policy.local_scope(wording, policy.VERSION, task=task)
                        for task in ("earliest_evidence", "archival_qa"))
            and not policy.PHOTO_EXCLUSION.search(wording), "archive_prohibited_or_incompatible_task")


def sources(spec, fp):
    """One successful, diagnosed parent and its exact private export per plan."""
    parent = bound(spec["parent"], fp)
    path = Path(spec["parent"]["path"])
    require(path.name == "run.json" and parent["status"] == "completed", "incomplete_parent")
    run = diag.saved_inference(path.parent, fp, [])
    audit = bound(spec["diagnosis"], fp)
    recorded(spec["diagnosis"]["path"], fp, "www_offline_diagnosis")
    contract = run.contract
    synthetic = contract["synthetic_fixture"]
    require(not run.issues and audit["summary"]["trace_status"] == "available"
            and audit["input_sha256"][str(path)] == spec["parent"]["sha256"]
            and audit["source"]["execution_contract_sha256"] == digest(contract)
            and audit["summary"]["quality_status"] == "available",
            "incompatible_or_incomplete_parent_diagnosis")
    diag.check_links(audit["input_sha256"], fp, run.issues, "diagnosis")
    require(not run.issues, "missing_audited_input")
    config = {**contract["config"], "cache_root": None}
    protocol, budgets = runner.protocol_config(config, contract["protocol"])
    require(protocol == spec["protocol"] and budgets == spec["budgets"] == contract["budgets"]
            and {"jina", "qwen"} <= set(config["models"]), "unequal_protocol_or_budgets")
    source = contract.get("identity_source") or {}
    run.identities = archive.identity.Identities(source.get("path"), fp, source.get("sha256"),
                                                 pending_candidates=True)
    original = diag.frozen_archive(run, run.links)
    require(original is not None and original.index["corpus_sha256"]
            == audit["source"]["archive_corpus_sha256"], "different_parent_archive")
    answers = bound(spec["answers"], fp)
    require(answers["review_source"] == spec["review"]
            and audit["source"]["answers_sha256"] == spec["answers"]["sha256"],
            "different_approved_export")
    questions = diag.linked_path(run.links, contract["questions_sha256"], "questions")
    public, labels = diag.evaluation.evaluation.approved_cohort(questions, spec["answers"]["path"], fp)
    require(diag.by_question(public["questions"], "approved") == run.questions, "different_parent_questions")
    raw = bound(spec["pool"], fp)
    index = Path(spec["pool"]["path"])
    recorded(index, fp, "www_archive_index")
    pool = archive.ArchiveSearch(index, config, fp, synthetic=synthetic, identities=run.identities)
    recorded(raw["corpus_path"], fp, "www_archive_import")
    check_index(pool, raw, qa.read_bound(index.parent / "calls.json", fp))
    require(pool.corpus["knowledge_cutoff"] == spec["cutoff"], "different_cutoff")
    selected = {}
    groups = {row["group"]: row for row in audit["groups"]}
    run.members = {}
    run.reviewed_equivalents = {}
    group_ids = set()
    for case in spec["cases"]:
        qid = case["question_id"]
        question = run.questions[qid]
        label = labels[qid]
        check_scope(question, label)
        traces = [r for r in audit["cases"] if r["question_id"] == qid]
        require(len(traces) == len(contract["conditions"])
                and all(r["calls_complete"] and not r["technical_error"] and not r["identity_pending"]
                        and r["physical_building_id"] == case["physical_building_id"] for r in traces),
                "unverified_parent_group_or_trace")
        require(qid not in selected and label["assessment"] == "earliest_presence"
                and controls.reviewed_corpus(label) in (None, original.index["corpus_sha256"])
                and label["earliest_observation_id"] == case["local_target"]
                and question["knowledge_cutoff"] == spec["cutoff"], "ineligible_reviewed_source")
        group_ids.update(r["group"] for r in traces)
        require(len(group_ids) == 1, "different_diagnosed_cohorts")
        run.members[qid] = {"cohort": spec["cohort"], "archival_stratum": label["archival_stratum"]}
        run.reviewed_equivalents[qid] = label.get("equivalent_observation_ids", [])
        dates = case["task_dates"]
        require(dates and len(dates) == len(set(dates)) and set(dates) <= set(question["task_dates"]),
                "invalid_fixed_task_dates")
        selected[qid] = {**question, "task_dates": dates}
    run.source = {**audit["source"], "group": groups[next(iter(group_ids))]}
    return run, config, pool, raw, selected


def pixels(path, size=None):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if size:
            rgb = rgb.resize(size)
        return rgb.size, hashlib.sha256(rgb.tobytes()).hexdigest()


def normalized(value):
    value = unicodedata.normalize("NFKC", unquote(value)).casefold()
    return "".join(c for c in value if c.isalnum())


def target_clues(case, pool):
    target = case["local_target"]
    family = case["sources"][target]["family"]
    record = pool.records[case["archive_target"]]
    require(isinstance(case["aliases"], list) and case["aliases"]
            and all(normalized(a) for a in case["aliases"]), "missing_alias_review")
    forbidden = [*case["aliases"], case["sources"][target]["sha256"]]
    forbidden.extend(k for k, v in case["sources"].items() if v["family"] == family)
    forbidden.extend(record[k] for k in ("source_text", "media_url") if record[k])
    return sorted({normalized(a) for a in forbidden})


def contains_clue(payload, clues):
    text = normalized(json.dumps(payload, ensure_ascii=False))
    return any(clue in text for clue in clues)


def check_aliases(case, question, local, kept, pool):
    forbidden = target_clues(case, pool)
    # Inspect even the untruncated metadata, including URLs, warnings and captions.
    visible = [{k: v for k, v in question.items() if k != "observations"},
               *[{k: v for k, v in local[name].items() if not k.endswith("_path")} for name in kept],
               *(pool.records[k] for k in [*case["background"], case["distractor"]])]
    for item in visible:
        require(not contains_clue(item, forbidden), "target_alias_in_retained_input")
    require(local[case["local_target"]]["date"] not in question["question"], "displaced_date_in_question")


def check_family(case, question, pool, fp):
    """Total reviewed map, with independent ID, byte, decoded-pixel and alias checks."""
    group = case["physical_building_id"]
    identities = pool.identities
    building = question["building_id"]
    require(not identities.pending(building) and identities.physical(building) == group,
            "unverified_physical_group")
    local = {o["observation_id"]: o for o in question["observations"]}
    approved = case["sources"]
    require(set(local).isdisjoint(pool.records) and set(approved) == set(local) | set(pool.records),
            "ambiguous_or_unclassified_source")
    target, mirror = case["local_target"], case["archive_target"]
    family = approved[target]["family"]
    detail = case["detail"]
    require(family and detail and approved[target]["detail"] == approved[mirror]["detail"] == detail
            and family == approved[mirror]["family"] and mirror in pool.records
            and controls.photo_hash(pool.records[mirror]) == local[target]["rgb_sha256"],
            "different_target_source")
    background, other = case["background"], case["distractor"]
    require(len(set([*background, other, mirror])) == len(background) + 2
            and approved[other]["detail"] != detail
            and approved[other]["family"] not in {approved[k]["family"] for k in [*background, *local]},
            "distractor_must_add_one_different_detail")
    allowed, _ = pool.eligible(question)
    require({mirror, other, *background} <= set(allowed), "archive_not_eligible")
    owners, dates, byte_owners = {}, {}, {}
    original = local[target]["rgb_path"]
    original_size = pixels(original)[0]
    cutoff = temporal_value(question["knowledge_cutoff"])
    for key, entry in approved.items():
        require(set(entry) == {"sha256", "family", "detail"}
                and all(isinstance(entry[k], str) and entry[k].strip() for k in entry),
                "incomplete_family_review")
        owner = (entry["family"], entry["detail"])
        hashes = ([local[key]["rgb_sha256"]] if key in local else
                  [a["sha256"] for a in pool.records[key]["assets"]])
        require(all(byte_owners.setdefault(h, owner) == owner for h in hashes), "ambiguous_duplicate_bytes")
        if key in local:
            obs = local[key]
            require(obs["date_status"] == "confirmed"
                    and temporal_value(obs["date"]) <= temporal_value(obs["available_at"]) <= cutoff,
                    "unverified_local_date")
            dates[key] = obs["date"]
            path = obs["rgb_path"]
            identity = fp.add(path, obs["rgb_sha256"])
            fp.add(obs["support_path"], obs["support_sha256"])
        else:
            record = pool.records[key]
            identity = digest(record)
            require(entry["sha256"] == identity, "unreviewed_record")
            if key not in [mirror, other, *background]:
                continue  # All other pool records and their vectors are excluded.
            date = record["observation_date"]
            require(record["view_id"] == question["view_id"] and record["view_id"]
                    and not identities.pending(record["building_id"])
                    and record["record_type"] == "image" and len(record["assets"]) == 1
                    and controls.photo_hash(record) and not record["parent_evidence_id"]
                    and date["start"] and date["start"] == date["end"]
                    and date["precision"] == qa.earliest_interval({"present_by": date["start"]})["precision"],
                    "unverified_archive_photo_or_date")
            dates[key] = date["start"]
            path = archive._inside(pool.root, record["assets"][0]["path"])
            require(key == mirror or entry["family"] != family, "target_family_in_background")
        require(identity == entry["sha256"], "unreviewed_asset")
        value = pixels(path)
        require(owners.setdefault(value, owner) == owner, "ambiguous_duplicate_pixels")
        if entry["family"] != family and value[0] != original_size and all(
                a <= b for a, b in zip(value[0], original_size)):
            require(pixels(original, value[0]) != value, "unclassified_target_thumbnail")
    require(dates[target] == dates[mirror], "wrong_capture_date")
    require(all(approved[k]["detail"] == detail and dates[k] == dates[target]
                for k in local if approved[k]["family"] == family), "conflicting_copy_date_or_detail")
    kept = [k for k in local if approved[k]["family"] != family]
    require(kept and set(question["task_dates"]) <= {dates[k] for k in kept},
            "question_requires_displaced_date")
    check_aliases(case, question, local, kept, pool)
    alternatives = case["alternatives"]
    require(len(set(alternatives)) == len(alternatives)
            and set(alternatives) <= set(kept + background)
            and all(approved[k]["detail"] == detail and temporal_value(dates[k])
                    >= temporal_value(dates[target]) for k in alternatives), "unverified_alternative")
    return list(local), kept, dates


def score_label(case, name, candidates, dates, copies):
    """Freeze one reviewed interval for all earliest IDs before any responses."""
    first = min((temporal_value(dates[k]) for k in candidates), default=None)
    earliest = [k for k in candidates if temporal_value(dates[k]) == first]
    if earliest:
        # The target (or first declared independent support) represents a tie
        # only after checking the full capture interval, including precision.
        primary = earliest[0]
        interval = qa.earliest_interval({"present_by": dates[primary]})
        for key in earliest[1:] + copies:
            require(qa.earliest_interval({"present_by": dates[key]}) == interval,
                    f"incompatible_earliest_intervals {case['question_id']} {name}: "
                    f"{primary}={dates[primary]}, {key}={dates[key]} "
                    "require identical documented intervals and precision")
        label = {"assessment": "earliest_presence", "earliest_observation_id": primary,
                 "present_by": dates[primary], "equivalent_observation_ids": earliest[1:] + copies}
    else:
        label = {"assessment": "insufficient_evidence"}

    # The parent already authorizes these exact copies. Explicit entries
    # must agree with their own source dates. Keep the approved rubric intact.
    rubric = case["rubrics"][name]
    expected = {k: dates[k] for k in earliest}
    expected.update({k: dates[k] for k in copies if k in rubric["claims"]})
    require(rubric == {"claims": expected, "refusals": [] if earliest else ["insufficient_data"]},
            "unsupported_claim_date_or_refusal")
    return label


def membership(case, question, pool, fp, *, reviewed_equivalents=()):
    local, kept, dates = check_family(case, question, pool, fp)
    target, mirror = case["local_target"], case["archive_target"]
    # check_family has verified question ownership, family, detail, SHA and dates.
    # Independent same-date photos must be declared separately as alternatives.
    copies = [k for k in local if k != target and k in reviewed_equivalents and k not in kept]
    require(all(case["sources"][k] == case["sources"][target] for k in copies)
            and set(reviewed_equivalents) <= {target, *copies, *case["alternatives"]},
            "reviewed_equivalent_requires_exact_copy_or_independent_support")
    background = case["background"]
    require(set(case["rubrics"]) == set(VARIANTS), "missing_rubric")
    for name in VARIANTS:
        original = name in {"Original", "Restored"}
        relocated = name in {"Relocated", "Oracle"}
        photos = local if original else kept
        extra = [mirror] if relocated else [case["distractor"]] if name == "Distractor" else []
        records = sorted(background + extra)
        candidates = [target] if original else [mirror] if relocated else []
        candidates.extend(case["alternatives"])
        label = score_label(case, name, candidates, dates, copies if original else [])
        yield name, photos, records, label


def corpus_for(pool, records):
    return {**pool.corpus, "corpus_id": "i-" + digest([VERSION, records])[:24],
            "records": [pool.records[k] for k in records]}


def project(root, public, question, photos, records, pool, raw, fp, create):
    """Only the projected corpus, assets and corresponding vector rows are addressable."""
    expected = set()
    if create:
        (root / "assets").mkdir(parents=True)

    def document(name, data):
        path = root / name
        expected.add(path)
        if create:
            write_json(path, data)
        require(qa.read_bound(path, fp) == data, "derived_input_changed")
        return path

    def copy(source, checksum):
        suffix = Path(source).suffix.lower()
        require(suffix in {".png", ".jpg", ".jpeg", ".webp", ".npy", ".tif", ".tiff"},
                "unexpected_asset_extension")
        path = root / "assets" / (checksum + suffix)
        expected.add(path)
        if create and not path.exists():
            shutil.copyfile(source, path)
        fp.add(path, checksum)
        return str(path)

    observations = []
    for row in question["observations"]:
        if row["observation_id"] in photos:
            observations.append({**row, **{k + "_path": copy(row[k + "_path"], row[k + "_sha256"])
                                         for k in ("rgb", "support")}})
    path = document("questions.json", {**public, "questions": [{**question, "observations": observations}]})
    q, = runner.public_questions(path)["questions"]
    corpus = corpus_for(pool, records)
    for record in corpus["records"]:
        for asset in record["assets"]:
            copied = copy(archive._inside(pool.root, asset["path"]), asset["sha256"])
            require(Path(copied) == root / asset["path"], "noncanonical_imported_path")
    source = document("corpus.json", corpus)
    positions = [i for i, entry in enumerate(raw["entries"]) if entry["evidence_id"] in records]
    index = document("index.json", {
        **{k: raw[k] for k in ("schema_version", "kind", "space", "text_chars", "jina_options",
                              "synthetic_fixture")},
        "corpus_path": str(source), "corpus_sha256": sha256(source),
        **{k: [raw[k][i] for i in positions] for k in ("entries", "resource_contracts")},
    })
    require({p for p in root.rglob("*") if p.is_file()} == expected
            and not any(p.is_symlink() for p in root.rglob("*")), "unexpected_projection_content")
    return q, path, index


def freeze_cell(q, path, search, name, config, spec, target, label, fp):
    """A single D decision or a separately reviewed Oracle binding, never a combined mode."""
    qid = q["question_id"]
    mode = controls.ORACLE if name == "Oracle" else policy.D
    protocol = spec["protocol"]
    contract = runner.execution_contract(path, config, search.sha256, (mode,), protocol,
                                         spec["budgets"], search.synthetic, search.identities.source)
    prep, *_ = runner._prepare(q, None, fp, protocol)
    require(not prep["omitted_observations"], "insufficient_local_image_budget")
    binding = None
    if mode == controls.ORACLE:
        selected_source = controls.selection([q], {qid: label}, search)
        binding = selected_source[qid]
        require(binding and binding["evidence_id"] == target
                and label["supporting_evidence_ids"] == [target]
                and binding["record_sha256"] == label["record_sha256"]
                and binding["asset_sha256"] == label["asset_sha256"],
                "unverified_oracle_binding")
        reason = controls.unavailable(search, q, binding, protocol)
        require(not reason, f"oracle_unavailable {qid} {reason}")
        require(len(q["observations"]) + 1 <= spec["budgets"]["max_total_images"],
                f"oracle_unavailable {qid} total_image_limit")
        controls.freeze(contract, [q], selected_source)
    else:
        cap = min(len(search.records), protocol["max_archive_images"], protocol["max_archive_records"])
        require(len(q["observations"]) + cap <= spec["budgets"]["max_total_images"],
                "insufficient_total_image_budget")
        policy.freeze(contract, [q], [prep])
        policy.verify_policy(contract, [q])
        require(runner.search_choice(contract, mode, q, prep)["intent"] == "search",
                "archive_prohibited")
    return mode, contract, binding


def build(link, out, *, create):
    """Recompute the exact same manifest before execution and offline readback."""
    fp = Fingerprints()
    spec = bound(link, fp)
    require(set(spec) == {"version", "cohort", "cutoff", "parent", "diagnosis", "answers",
                          "review", "pool", "protocol", "budgets", "cases"}
            and spec["version"] == VERSION and isinstance(spec["cohort"], str)
            and spec["cohort"].strip() and isinstance(spec["cases"], list) and spec["cases"], "invalid_spec")
    approval = Path(link["path"]).with_suffix(".approval.json")
    review = qa.read_bound(approval, fp)
    require(review["spec_sha256"] == link["sha256"] and review["status"] == "approved"
            and isinstance(review["reviewer"], str) and review["reviewer"].strip(), "stale_or_missing_derivative_approval")
    run, config, pool, raw, selected = sources(spec, fp)
    require(set(selected) == set(review["bindings"]), "different_derivative_cohort")
    public = read_json(run.root / "questions.json")
    inputs = dict(fp.files)
    cells = []
    for case in spec["cases"]:
        require(set(case) == {"question_id", "physical_building_id", "detail", "sources", "local_target",
                              "archive_target", "alternatives", "background", "distractor", "aliases", "task_dates",
                              "rubrics"}, "invalid_case_or_budget_override")
        qid = case["question_id"]
        question = selected[qid]
        variants = membership(case, question, pool, fp,
                              reviewed_equivalents=run.reviewed_equivalents[qid])
        for name, photos, records, label in variants:
            key = digest([VERSION, link["sha256"], qid, name])
            root = out / "inputs" / key
            q, path, index = project(root, public, question, photos, records, pool, raw, fp, create)
            search = archive.ArchiveSearch(index, config, fp, synthetic=pool.synthetic,
                                           identities=pool.identities)
            require(search.eligible(q) == (records, []), "ineligible_derivative")
            mode, contract, binding = freeze_cell(
                q, path, search, name, config, spec, case["archive_target"], review["bindings"][qid], fp)
            cells.append({"key": key, "question_id": qid, "condition": name, "mode": mode,
                          "local": photos, "archive": records, "score_label": label,
                          "blocked_clues": target_clues(case, pool) if name in {"Removed", "Distractor"} else [],
                          "excluded": sorted(set(case["sources"]) - set(photos + records)),
                          "corpus_sha256": search.index["corpus_sha256"], "binding": binding,
                          "contract": contract})
    fp.verify()
    code = [Path(module.__file__) for module in (diag, diag.evaluation, diag.factual,
                                                 diag.factual.costs, runner.template)]
    code += [Path(__file__), Path(__file__).with_name("2026-12-18_www_interventions.py")]
    return qa._private("www_intervention_plan", version=VERSION, spec=link, input_sha256=inputs,
                       scoring_revision=SCORING_REVISION,
                       approval=reference(approval), cohort=spec["cohort"], cutoff=spec["cutoff"],
                       parent=run.source, members=run.members, pool=spec["pool"],
                       synthetic_fixture=pool.synthetic, cases=spec["cases"], cells=cells,
                       policy=policy.VERSION, pairs=PAIRS, aggregation_protocol=diag.evaluation.AGGREGATION,
                       implementation_sha256={p.name: sha256(p) for p in code})
