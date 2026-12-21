"""Private, outcome-blind review of one saved WWW A/B/C diagnosis."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib
from pathlib import Path
import sys

from ..history_features import Fingerprints, digest
from ..io import write_json
from .store import temporal_value

workflow = importlib.import_module(".2026-12-18_www_interventions", __package__)
plan, diag, qa = workflow.plan, workflow.diag, workflow.qa
require = diag.require
ABC = plan.runner.CONDITIONS
GROUP = ("cohort", "split", "task_mode", "knowledge_cutoff")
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


def screen(root, path, out):
    fp = Fingerprints()
    audit, run, frozen = bound_audit(root, path, fp)
    workflow.separate(out, fp.files, root, path.parent)
    groups, rows = project(audit, run, frozen)
    pairs = reconcile(audit)
    report = qa._private("www_abc_review", diagnosis_sha256=fp.files[str(path)],
                         parent_sha256=fp.files[str(run.root / "run.json")],
                         quality_status=audit["summary"]["quality_status"],
                         groups=groups, rows=rows)
    fp.verify()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(out / "pairs.private.json", qa._private("www_abc_pairs", pairs=pairs))
    write_json(out / "review.private.json", report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "diagnosis", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        screen(args.run.resolve(), args.diagnosis.resolve(), args.out.resolve())
    except diag.INPUT_ERRORS:
        print("Cannot verify the saved audit or use this destination.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
