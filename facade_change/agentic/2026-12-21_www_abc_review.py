"""Private, outcome-blind review of one saved WWW A/B/C diagnosis."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

from ..history_features import Fingerprints, digest
from ..io import write_json
from .store import temporal_value

workflow = importlib.import_module(".2026-12-18_www_interventions", __package__)
plan, diag, qa = workflow.plan, workflow.diag, workflow.qa
require = diag.require
ABC = plan.runner.CONDITIONS
GROUP = ("cohort", "split", "task_mode", "knowledge_cutoff")
MATERIALS = "2026-12-21-materials.private.json"
CHECKS = ("view_and_detail", "separate_archive_id_same_bytes_date_and_availability",
          "copies_crops_reencodings_and_aliases", "distractor", "independent_alternatives",
          "question_after_removal", "derived_corpus_and_detached_review")


def verified_index(run):
    """Check the parent index journal even when diagnosis only bound the index itself."""
    expected = run.contract["archive_index_sha256"]
    if not expected:
        return False
    missing = []
    try:
        index = diag.linked_path(run.links, expected, "archive_index")
        record = diag.run_record(index.parent, "www_archive_index", run.fingerprints, missing)
    except FileNotFoundError:
        return False
    # run_record checks every declared digest but cannot detect omitted bindings.
    artifacts = record.get("artifact_sha256", {})
    return (not missing and record["status"] == "completed" and index.name == "index.json"
            and artifacts.get("index.json") == expected and "calls.json" in artifacts)


def bound_audit(root, path, fp):
    """Use the recorded diagnosis and its exact inputs. Never reconstruct lost traces."""
    plan.recorded(path, fp, "www_offline_diagnosis")
    audit = qa.read_bound(path, fp)
    source, links = audit["source"], audit["input_sha256"]
    require(path.name == "diagnosis.private.json" and audit["access"] == qa.PRIVATE
            and audit["kind"] == "www_offline_diagnosis" and not source["fragment"]
            and str(root / "inference/run.json") in links, "wrong_diagnosis")
    missing = []
    diag.check_links(links, fp, missing, "diagnosis")
    require(not missing, "lost_audited_inputs")
    run = diag.saved_inference(root / "inference", fp, [])
    contract = run.contract
    identifiers = ("conditions", "questions_sha256", "identity_source", "archive_index_sha256",
                   "prompt_revision", "prompt_sha256", "agentic_stage_prompts",
                   "protocol", "budgets")
    require(source["execution_contract_sha256"] == digest(contract)
            and source["config_sha256"] == digest(contract["config"])
            and source["run_id"] == run.record["run_id"]
            and diag.fields(source, *identifiers) == diag.fields(contract, *identifiers)
            and set(contract["conditions"]) <= set(ABC), "different_execution")
    identity = contract.get("identity_source") or {}
    run.identities = None
    if not identity or identity["path"] in links:
        run.identities = plan.archive.identity.Identities(
            identity.get("path"), fp, identity.get("sha256"), pending_candidates=True)
    frozen = None
    if audit["summary"]["quality_status"] == "available":
        parent = root / "plan/plan.private.json"
        require(str(parent) in links and str(root / "score/metrics.private.json") in links,
                "different_plan_or_score")
        run.archive = diag.frozen_archive(run, run.links)
        frozen = diag.checked_plan(run, parent, None)
        bindings = ("answers_sha256", "inventory_sha256", "archive_corpus_sha256")
        require(diag.fields(source, *bindings) == diag.fields(frozen.plan, *bindings),
                "different_reviewed_inputs")
    run.index_verified = verified_index(run)
    return audit, run, frozen


def scope(question, label, corpus):
    try:
        plan.check_scope(question, label)
    except diag.Conflict:
        return "ineligible", "task_or_archive_scope"
    if label["assessment"] != "earliest_presence" or "earliest_archive" in label:
        return "ineligible", "outside_local_target_scope"
    local = {o["observation_id"] for o in question["observations"]}
    if label.get("earliest_observation_id") not in local:
        return "blocked", "missing_local_target"
    if not question["view_id"] or not question["region_id"]:
        return "blocked", "unresolved_view_or_region"
    if not corpus or plan.controls.reviewed_corpus(label) not in (None, corpus):
        return "blocked", "unverified_archive"
    cutoff = temporal_value(question["knowledge_cutoff"])
    for obs in question["observations"]:
        date = temporal_value(obs["date"])
        available = temporal_value(obs["available_at"])
        if (obs["date_status"] != "confirmed" or None in (date, available, cutoff)
                or not date <= available <= cutoff):
            return "blocked", "unverified_local_dates"
    return "ready_for_review", "manual_review_required"


def project(audit, run, frozen):
    """Start from the input roster, never the successful or matched subset."""
    summary = audit["summary"]
    groups = diag.unique(audit["groups"], lambda g: g["group"], "group")
    versions = diag.unique(groups.values(), lambda g: tuple(g[k] for k in GROUP), "version")
    cases = defaultdict(dict)
    for case in audit["cases"]:
        qid, mode = case["question_id"], case["condition"]
        require(qid in run.questions and mode in run.contract["conditions"]
                and mode not in cases[qid], "unexpected_parent_case")
        cases[qid][mode] = case
    rows = []
    for qid, q in sorted(run.questions.items()):
        traces = cases[qid]
        cohort = frozen.members[qid]["cohort"] if frozen else next(
            (groups[c["group"]]["cohort"] for c in traces.values()), diag.UNKNOWN)
        version = (cohort, q["split"], q["task_mode"], q["knowledge_cutoff"])
        group = versions[version]["group"]
        building = q["building_id"]
        physical = run.identities.physical(building) if run.identities else None
        if physical and (run.identities.pending(building) or any(
                c["identity_pending"] is not False or c["physical_building_id"] != physical
                for c in traces.values())):
            physical = None
        missing = [m for m in ABC if m not in traces or traces[m]["status"] == "missing"]
        incomplete = [m for m in ABC
                      if m in traces and traces[m].get("calls_complete") is not True]
        checks = [
            (missing, "missing_conditions"),
            (any(c["group"] != group for c in traces.values()), "mixed_group"),
            (any(c["technical_error"] for c in traces.values()), "technical_error"),
            (incomplete, "incomplete_calls"),
            (summary["trace_status"] != "available", "incomplete_trace"),
            (not frozen or summary["quality_status"] != "available", "quality_unavailable"),
            (not physical, "unresolved_identity"),
            (not run.index_verified, "incomplete_index_provenance"),
            (run.record["status"] != "completed" or run.issues, "incomplete_source"),
        ]
        reason = next((reason for flag, reason in checks if flag), None)
        if reason:
            disposition = "blocked"
        else:
            corpus = frozen.plan["archive_corpus_sha256"]
            disposition, reason = scope(q, frozen.labels[qid], corpus)
        rows.append(dict(question_id=qid, physical_building_id=physical, group=group,
                         source_run=run.record["run_id"], missing_conditions=missing,
                         incomplete_calls=incomplete, trace_status=summary["trace_status"],
                         disposition=disposition, reason=reason, manual_checks=CHECKS))
    counts = []
    for number, group in sorted(groups.items()):
        subset = [r for r in rows if r["group"] == number]
        require(len(subset) == group["questions"], "inconsistent_group_size")
        buildings = {r["physical_building_id"] for r in subset} - {None}
        reasons = Counter(r["reason"] for r in subset)
        by_reason = {key: len({r["physical_building_id"] for r in subset
                               if r["reason"] == key and r["physical_building_id"]})
                     for key in reasons}
        counts.append(dict(group, distinct_buildings=len(buildings), by_reason=reasons,
                           distinct_buildings_by_reason=by_reason))
    return counts, rows


def reconcile(audit):
    """Check the saved pairs on their own intersection, independent of screening."""
    results = []
    for pair in audit.get("pairs", []):
        a, b = pair["first"], pair["second"]
        result = diag.fields(pair, "group", "first", "second", "status", "cells", "matched_pairs")
        cases = {(c["question_id"], c["condition"]): c for c in audit["cases"]
                 if c["group"] == pair["group"] and c["condition"] in (a, b)}
        result["technical"] = Counter(m for (_, m), c in cases.items() if c["technical_error"])
        result["missing"] = Counter(m for (_, m), c in cases.items() if c["status"] == "missing")
        cells = pair["cells"]
        if cells is not None:
            matched = {q for q, m in cases if m == a
                       and all(cases[q, k]["status"] != "missing" for k in (a, b))}
            correct = [sum(cases[q, k]["correct"] for q in matched) for k in (a, b)]
            require(len(matched) == pair["matched_pairs"] == sum(cells.values())
                    and len(matched) + pair["missing_pairs"] == pair["planned_questions"]
                    and cells["second_only"] - cells["first_only"] == correct[1] - correct[0],
                    "inconsistent_paired_intersection")
            result.update(first_correct=correct[0], second_correct=correct[1],
                          missing_pairs=pair["missing_pairs"])
        results.append(result)
    return results


def archive_inventory(run, provenance):
    """Use only the original import referenced by the verified parent index."""
    pool, fp = run.archive, run.fingerprints
    corpus = Path(pool.index["corpus_path"]).resolve()
    missing = []
    record = diag.run_record(corpus.parent, "www_archive_import", fp, missing)
    hashes = record["artifact_sha256"]
    require(not missing and record["status"] == "completed"
            and hashes[corpus.name] == pool.index["corpus_sha256"],
            "unverified_archive_import")
    ledger = corpus.parent / "record_hashes.json"
    imported = qa.read_bound(ledger, fp, hashes[ledger.name])
    plan.archive.validate_package(pool.corpus, corpus.parent, fp)
    require(imported == {key: digest(row) for key, row in pool.records.items()},
            "different_import_records")
    index = diag.linked_path(run.links, run.contract["archive_index_sha256"], "archive_index")
    # Match the saved requests and responses to the original entries without opening a search.
    calls = qa.read_bound(index.parent / "calls.json", fp)
    original = SimpleNamespace(root=corpus.parent, records=pool.records,
                               synthetic=run.contract["synthetic_fixture"])
    plan.check_index(original, pool.index, calls)
    provenance.update(corpus_id=pool.corpus["corpus_id"], record_hashes_sha256=hashes[ledger.name],
                      corpus_cutoff=pool.corpus["knowledge_cutoff"],
                      import_run_sha256=fp.files[str(corpus.parent / "run.json")],
                      index_run_sha256=fp.files[str(index.parent / "run.json")],
                      index_calls_sha256=fp.files[str(index.parent / "calls.json")])
    inventory = []
    for key, row in sorted(pool.records.items()):
        building = row["building_id"]
        verified = row["identity_status"] == "verified" and not run.identities.pending(building)
        source = diag.fields(row, "evidence_id", "record_type", "parent_evidence_id",
                             "building_id", "view_id", "region_id", "observation_date",
                             "date_source", "publication_date", "first_known_available_at",
                             "available_at", "availability_basis", "collected_at",
                             "source_page_url", "media_url", "access_status")
        assets = [diag.fields(asset, "sha256", "media_type", "width", "height", "page_index")
                  for asset in row["assets"]]
        physical = run.identities.physical(building) if verified else None
        inventory.append(dict(source, record_sha256=imported[key], assets=assets,
                              physical_building_id=physical,
                              has_text=bool(plan.archive.source_excerpt(row, 1)[0])))
    return inventory


def local_inventory(run, q, seen):
    photos = []
    local = diag.unique(q["observations"], lambda o: o["observation_id"], "observation")
    require(local.keys().isdisjoint(run.archive.records), "ambiguous_local_archive_id")
    for key, obs in sorted(local.items()):
        for kind in ("rgb", "support"):
            require(obs[kind + "_sha256"], "unbound_local_file")
            run.fingerprints.add(obs[kind + "_path"], obs[kind + "_sha256"])
        source = diag.fields(obs, "observation_id", "rgb_sha256", "support_sha256",
                             "date_status", "available_at", "publication_date",
                             "first_known_available_at")
        source["observation_date"] = qa.earliest_interval({"present_by": obs["date"]})
        binding = (q["building_id"], q["view_id"], q["region_id"], source)
        require(seen.setdefault(key, binding) == binding, "different_observation_binding")
        photos.append(source)
    return photos


def byte_matches(rows, archive):
    """Group by file bytes only. Keep every source reference, including excluded copies."""
    files = defaultdict(list)
    for row in rows:
        for obs in row.get("local", []):
            ref = {"question_id": row["question_id"], "observation_id": obs["observation_id"]}
            files[obs["rgb_sha256"]].append((ref, obs["observation_date"]))
    for source in archive:
        for number, asset in enumerate(source["assets"]):
            ref = {"evidence_id": source["evidence_id"], "asset_index": number}
            files[asset["sha256"]].append((ref, source["observation_date"]))
    matches = []
    for sha, sources in sorted(files.items()):
        ids = {ref.get("observation_id", ref.get("evidence_id")) for ref, _ in sources}
        if len(ids) < 2:
            continue
        dates = {(d["start"], d["end"], d["precision"]) for _, d in sources}
        points = defaultdict(set)
        for start, end, precision in dates:
            if start and start == end and precision in {"year", "month", "day"}:
                points[precision].add(start)
        status = "consistent" if len(dates) == 1 and points else "ambiguous"
        if any(len(values) > 1 for values in points.values()):
            status = "conflicting"
        matches.append(dict(sha256=sha, sources=[ref for ref, _ in sources], date_status=status))
    return matches


def review_materials(run, report, availability):
    """Project only the shortlist, source metadata and pre-search availability."""
    archive = getattr(run, "archive", None)
    provenance = diag.fields(report, "parent_sha256", "diagnosis_sha256")
    provenance.update(questions_sha256=run.contract["questions_sha256"],
                      execution_contract_sha256=digest(run.contract),
                      identity_sha256=(run.contract.get("identity_source") or {}).get("sha256"),
                      archive_index_sha256=run.contract["archive_index_sha256"],
                      index_verified=run.index_verified,
                      archive_corpus_sha256=archive.index["corpus_sha256"] if archive else None)
    by_question = defaultdict(list)
    for item in availability:
        require(item["question_id"] in run.questions, "unknown_availability_question")
        by_question[item["question_id"]].append(item)
    groups, seen = [], {}
    inventory = None
    for group in report["groups"]:
        rows, pool = [], []
        for row in report["rows"]:
            if row["group"] != group["group"]:
                continue
            entry = diag.fields(row, "question_id", "physical_building_id",
                                "disposition", "reason")
            rows.append(entry)
            if row["disposition"] != "ready_for_review":
                continue
            if inventory is None:
                inventory = archive_inventory(run, provenance)
            pool = inventory
            qid = row["question_id"]
            q = run.questions[qid]
            available = diag.by_evidence(by_question[qid])
            require(available.keys() == run.archive.records.keys()
                    and available == diag.availability(run, q), "different_archive_availability")
            entry.update(building_id=q["building_id"], view_id=q["view_id"],
                         region_id=q["region_id"], local=local_inventory(run, q, seen),
                         eligible_archive_ids=[k for k in sorted(available)
                                               if available[k]["eligible"] == diag.YES],
                         excluded_archive=[diag.fields(available[k], "evidence_id", "reason")
                                           for k in sorted(available)
                                           if available[k]["eligible"] == diag.NO])
        # Even an excluded record may contain a duplicate or a textual clue.
        candidates = {
            "archive_images": [r["evidence_id"] for r in pool
                               if any(a["media_type"].startswith("image/") for a in r["assets"])],
            "archive_text": [r["evidence_id"] for r in pool if r["has_text"]],
        }
        groups.append(dict(diag.fields(group, "group", *GROUP), rows=rows, archive=pool,
                           manual_candidates=candidates, byte_matches=byte_matches(rows, pool)))
    return qa._private("www_abc_review_materials", provenance=provenance, groups=groups,
                       manual_checks={"all_photos": ["re-encodings", "crops", "thumbnails"],
                                      "archive_text": ["aliases", "captions"],
                                      "local_and_eligible": ["view_and_detail",
                                                             "independent_support",
                                                             "possible_distractors"]})


def screen(root, path, out, *, materials=False):
    fp = Fingerprints()
    audit, run, frozen = bound_audit(root, path, fp)
    workflow.separate(out, fp.files, root, path.parent)
    groups, rows = project(audit, run, frozen)
    pairs = reconcile(audit)
    report = qa._private("www_abc_review", diagnosis_sha256=fp.files[str(path)],
                         parent_sha256=fp.files[str(run.root / "run.json")],
                         quality_status=audit["summary"]["quality_status"],
                         groups=groups, rows=rows)
    if materials:
        require(not any((p / "review.private.json").is_file() for p in out.parents),
                "nested_review_destination")
        inventory = review_materials(run, report, audit.get("availability", []))
    fp.verify()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(out / "pairs.private.json", qa._private("www_abc_pairs", pairs=pairs))
    write_json(out / "review.private.json", report)
    if materials:
        write_json(out / MATERIALS, inventory)
        (out / MATERIALS).chmod(0o600)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "diagnosis", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--review-materials", action="store_true",
                        help="Write a private, outcome-blind inventory of the original sources")
    args = parser.parse_args(argv)
    try:
        screen(args.run.resolve(), args.diagnosis.resolve(), args.out.resolve(),
               materials=args.review_materials)
    except diag.INPUT_ERRORS:
        print("Cannot verify the saved audit or use this destination.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
