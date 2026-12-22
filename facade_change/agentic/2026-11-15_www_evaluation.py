"""Private, fixed-cohort WWW endpoints. No labels are available to the runner."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import importlib
from pathlib import Path
import secrets

import numpy as np

from ..history_features import Fingerprints, digest
from ..io import read_json, sha256, write_json
from ..visualization import write_static_gallery
from .evaluation import _verify_recorded_artifacts
from .runner import new_run
from .store import PrivateEvidenceError, reject_forbidden, temporal_value

qa = importlib.import_module(".2026-11-10_questions", __package__)
evaluation = importlib.import_module(".2026-11-10_qa_evaluation", __package__)
runner = importlib.import_module(".2026-11-15_www_runner", __package__)
curation = importlib.import_module(".2026-11-15_www_curation", __package__)
factual = importlib.import_module(".2026-11-16_www_factual", __package__)
ratio = evaluation.ratio
AGGREGATION = {"unit": "physical_building", "seed": 20261116, "replicates": 2000, "confidence_level": .95}
PAIRED_CONTRASTS = (("photos_only", "fixed_retrieval"), ("fixed_retrieval", "bounded_agentic_retrieval"),
                    ("photos_only", "bounded_agentic_retrieval"))  # B−A, C−B, C−A.


def contrasts_for(contract):
    if runner.actions.F in contract:
        return ((runner.actions.MODE, runner.actions.F),)
    if runner.actions.MODE in contract:
        return (runner.actions.MODES,)
    if runner.template.E in contract:
        return (runner.template.MODES,)
    if runner.policy.D in contract:
        return (runner.policy.MODES,)
    if "diagnostic" in contract:
        fixed, plus, oracle = runner.controls.MODES
        return ((fixed, plus), (fixed, oracle), (plus, oracle))
    return PAIRED_CONTRASTS


def _reference_corpus(labels, corpus_sha256, identity_source=None):
    for label in labels.values():
        binding = label.get("earliest_archive")
        if binding is not None and binding["corpus_sha256"] != corpus_sha256:
            raise ValueError("Reviewed archive earliest target and the frozen retrieval corpus hashes differ (or archive is missing)")
        if binding and binding.get("identity_source") is not None and binding["identity_source"] != identity_source:
            raise ValueError("Reviewed archive earliest and execution use different frozen identities")


def plan(questions_path, answers_path, inventory_path, config, out, *, archive_index=None,
         allow_empty_archive=False, protocol=None, synthetic=False, identity_map=None, include_reviewed=False,
         conditions=runner.CONDITIONS, condition_major=False, diagnostic=False, policy_d=False,
         policy_e=False, distinct_photos=False, adaptive=False, adaptive_f=False):
    """Freeze reviewed stratum/cohort membership before any model outcomes exist."""
    fingerprints = Fingerprints()
    identities = runner.archive.identity.Identities(identity_map, fingerprints)
    public, labels = evaluation.approved_cohort(questions_path, answers_path, fingerprints)
    inv = qa.read_bound(inventory_path, fingerprints)
    if include_reviewed and inv.get("qa_policy", {}).get("id") != curation.rgb_policy.POLICY:
        raise ValueError("Including the full reviewed cohort requires the explicit RGB QA policy inventory")
    if inv.get("identity_source") != identities.source:
        raise ValueError("Inventory and plan must use the same reviewed identity mapping")
    private = qa.read_bound(answers_path, fingerprints)
    review = qa.read_bound(private["review_source"]["path"], fingerprints, private["review_source"]["sha256"])
    originals = qa._load_candidates(review["candidates_path"], fingerprints)
    ids = {r["question_id"] for r in public["questions"]}
    if any(r["source_provenance"]["history_manifest_sha256"] != inv.get("history_manifest_sha256")
           for r in originals["candidates"] if r["question_id"] in ids):
        raise ValueError("Approved questions and exposure inventory use different canonical history revisions")
    views = {(r["building_id"], r["view_id"]): r for r in inv["views"]}
    protocol, budgets = runner.protocol_config(config, protocol)
    archive = runner.archive.ArchiveSearch(archive_index, config, fingerprints, synthetic=synthetic, identities=identities) if archive_index else None
    if archive is None and not allow_empty_archive:
        raise ValueError("Explicit empty-archive plumbing flag required; no scientific retrieval comparison")
    corpus_sha = archive.index["corpus_sha256"] if archive else None
    _reference_corpus(labels, corpus_sha, identities.source)
    members = []
    for question in public["questions"]:
        view = views.get((question["building_id"], question["view_id"]), {})
        allowed_cohorts = {"development", "evaluation", "unassigned"} if include_reviewed else {"development", "evaluation"}
        if not view.get("eligible") or view.get("cohort") not in allowed_cohorts:
            raise ValueError("Cohort includes an unaudited/ineligible building; review inventory/exposure before freezing")
        stratum = labels[question["question_id"]].get("archival_stratum")
        if type(stratum) is not bool:
            raise ValueError("Set reviewed archival_stratum=true/false before running models; no outcome-based stratum selection")
        members.append({"question_id": question["question_id"], "building_id": question["building_id"],
                        "physical_building_id": identities.physical(question["building_id"]),
                        "cohort": view["cohort"], "archival_stratum": stratum,
                        "qa_exposure_status": view.get("qa_exposure_status", view.get("exposure_status")),
                        "evaluation_eligible": view.get("evaluation_eligible", view["cohort"] == "evaluation")})
        if archive:
            archive.eligible(question)
    if not runner.valid_conditions({"conditions": conditions}):
        raise ValueError("A plan requires distinct supported conditions; pairing needs both predeclared conditions")
    if diagnostic:
        if tuple(conditions) != runner.CONDITIONS or archive is None:
            raise ValueError("Use --diagnostic with a frozen index and without --conditions")
        conditions = runner.controls.MODES
        selected = runner.controls.selection(public["questions"], labels, archive)
    if policy_d or policy_e or adaptive or adaptive_f:
        if (sum(map(bool, (policy_d, policy_e, adaptive, adaptive_f))) != 1
                or tuple(conditions) != runner.CONDITIONS or archive is None):
            raise ValueError("Use one policy comparison with a frozen index and no other mode flags")
        conditions = runner.policy_modes(policy_e, adaptive, adaptive_f)
        runner.policy.check_review(labels, corpus_sha, archive.records)
    contract = runner.execution_contract(questions_path, config, archive.sha256 if archive else None,
                                         conditions, protocol, budgets, synthetic,
                                         identities.source, condition_major,
                                         distinct_photos=distinct_photos)
    if diagnostic:
        runner.controls.freeze(contract, public["questions"], selected)
    if policy_d or policy_e or adaptive or adaptive_f:
        runner.freeze_policy(contract, public["questions"], fingerprints, archive,
                             provenance=(originals["candidates"], inv))
    binding = {"questions_sha256": sha256(questions_path), "answers_sha256": sha256(answers_path),
               "inventory_sha256": sha256(inventory_path),
               "execution_contract_sha256": digest(contract)}
    if adaptive_f:
        binding[runner.actions.F] = contract[runner.actions.F]
    journal = new_run(out, binding, "www_cohort_freeze")
    try:
        runner.identify_trial(journal, contract)
        payload = qa._private("www_cohort_plan", created_at=datetime.now(timezone.utc).isoformat(),
            cohort_scope="all_reviewed" if include_reviewed else "audited_cohorts",
            qa_preparation_policy=inv.get("qa_policy", {"id": curation.rgb_policy.LEGACY}),
            questions_sha256=sha256(questions_path), answers_sha256=sha256(answers_path), inventory_sha256=sha256(inventory_path),
            execution_contract=contract, archive_corpus_sha256=corpus_sha, cases=members,
            aggregation_protocol=AGGREGATION, input_sha256=fingerprints.files)
        write_json(journal.out / "plan.private.json", payload)
        if diagnostic:
            write_json(journal.out / runner.controls.BINDING, selected)
        fingerprints.verify()
        summary = {"status": "completed", "questions": len(members), "cohorts": dict(Counter(r["cohort"] for r in members)),
            "archival_stratum_questions": sum(r["archival_stratum"] for r in members), "models_executed": False}
        write_json(journal.out / "summary.json", summary)
        runner.finish_stage(journal, "completed", summary=summary)
        return summary
    except BaseException as exc:
        runner.finish_stage(journal, "failed", error=str(exc))
        raise
    finally:
        journal.close()


def structured_correct(question, label, result):
    """A deterministic structured endpoint, explicitly not free-text entailment."""
    status, answer = result.get("status"), result.get("answer") or {}
    if label["assessment"] == "insufficient_evidence":
        return status == "abstained" and answer.get("decision") in {"insufficient_data", "incomparable"}
    if status != "completed":
        return False
    decision = answer.get("decision")
    if label["assessment"] in {"confirmed_change", "confirmed_stability"}:
        return decision == {"confirmed_change": "change", "confirmed_stability": "no_change"}[label["assessment"]]
    if label["assessment"] == "earliest_presence":
        allowed = {label["earliest_observation_id"], *label.get("equivalent_observation_ids", [])}
        ids = answer.get("observation_ids", [])
        interval = answer.get("date_interval") or {}
        return (decision == "earliest_presence" and len(ids) == 1 and ids[0] in allowed
                and {k: interval.get(k) for k in ("start", "end", "precision")} == qa.earliest_interval(label))
    actual = {k: answer.get(k) for k in ("decision", "observation_ids", "date_interval")}
    return actual in label.get("acceptable_structured_answers", [])


def change_stability_counts(rows):
    counts = np.zeros((2, 3), dtype=np.int64)  # TP, FP, FN for fixed change/stability labels.
    eligible = [r for r in rows if r.get("assessment") in {"confirmed_change", "confirmed_stability"}]
    for row in eligible:
        truth = "change" if row["assessment"] == "confirmed_change" else "no_change"
        predicted = row.get("decision") if row["status"] == "completed" else None
        for i, name in enumerate(("change", "no_change")):
            counts[i] += [truth == name and predicted == name, truth != name and predicted == name,
                          truth == name and predicted != name]
    return counts, len(eligible)


def _macro_f1(counts):
    denominator = 2*counts[..., 0] + counts[..., 1] + counts[..., 2]
    return np.divide(2*counts[..., 0], denominator, out=np.zeros_like(denominator, dtype=float), where=denominator != 0).mean(axis=-1)


def change_stability(rows):
    counts, total = change_stability_counts(rows)
    return {"questions": total, "macro_f1": float(_macro_f1(counts)) if total else None,
        "classes": {name: {"tp": int(c[0]), "fp": int(c[1]), "fn": int(c[2])}
                    for name, c in zip(("change", "no_change"), counts)},
        "denominator": "all reviewed change/stability cases; errors, missing and abstentions count as missed true class",
        "zero_division": 0, "insufficient_evidence_reference": "separate task, not stability"}


def physical_id(row):
    return row.get("physical_building_id", row["building_id"])


def paired_intervals(rows, a, b, protocol=AGGREGATION):
    left = {r["question_id"]: r for r in rows if r["condition"] == a}
    right = {r["question_id"]: r for r in rows if r["condition"] == b}
    if set(left) != set(right) or any((physical_id(left[k]), left[k]["assessment"]) !=
                                     (physical_id(right[k]), right[k]["assessment"]) for k in left):
        raise ValueError("Paired intervals require the same frozen questions, references and physical buildings")
    buildings = sorted({physical_id(r) for r in left.values()})
    differences, counts_a, counts_b = [], [], []
    for building in buildings:
        l = [r for r in left.values() if physical_id(r) == building]
        r = [right[x["question_id"]] for x in l]
        differences.append(sum(x["correct"] for x in r)/len(r) - sum(x["correct"] for x in l)/len(l))
        counts_a.append(change_stability_counts(l)[0])
        counts_b.append(change_stability_counts(r)[0])
    binary_present = bool(change_stability_counts(list(left.values()))[1])
    point_f1 = (float(_macro_f1(np.sum(counts_b, axis=0)) - _macro_f1(np.sum(counts_a, axis=0))) if binary_present else None)
    result = {"contrast": b + " minus " + a, **protocol, "independent_buildings": len(buildings),
        "method": "paired percentile cluster bootstrap; sample physical buildings with replacement, retaining all their questions for both conditions",
        "building_macro_accuracy": {"difference": float(np.mean(differences)) if differences else None, "interval": None},
        "change_stability_macro_f1": {"difference": point_f1, "interval": None}}
    binary_indices = [i for i, c in enumerate(counts_a) if c.sum()]
    result["change_stability_macro_f1"]["independent_buildings"] = len(binary_indices)
    if len(binary_indices) < 2:
        result["change_stability_macro_f1"]["unavailable_reason"] = "fewer_than_two_physical_buildings_with_change_stability_references"
    if len(buildings) < 2:
        result["unavailable_reason"] = "fewer_than_two_independent_physical_buildings"
        return result
    draws = np.random.default_rng(protocol["seed"]).integers(0, len(buildings), size=(protocol["replicates"], len(buildings)))
    alpha = (1-protocol["confidence_level"])/2
    result["building_macro_accuracy"]["interval"] = np.quantile(np.asarray(differences)[draws].mean(axis=1), [alpha, 1-alpha]).tolist()
    if len(binary_indices) >= 2:
        # This endpoint has its own fixed reference subset. Buildings with only
        # earliest/insufficient references must not create empty, zero-F1 draws.
        binary_draws = np.random.default_rng(protocol["seed"]).integers(0, len(binary_indices),
            size=(protocol["replicates"], len(binary_indices)))
        delta = (_macro_f1(np.asarray(counts_b)[binary_indices][binary_draws].sum(axis=1)) -
                 _macro_f1(np.asarray(counts_a)[binary_indices][binary_draws].sum(axis=1)))
        result["change_stability_macro_f1"]["interval"] = np.quantile(delta, [alpha, 1-alpha]).tolist()
    return result


def aggregate(rows, *, diagnostic=False):
    counts = Counter(r["status"] for r in rows)
    buildings = {}
    for building in sorted({physical_id(r) for r in rows}):
        members = [r for r in rows if physical_id(r) == building]
        buildings[building] = {"questions": len(members), "structured_accuracy": ratio(sum(r["correct"] for r in members), len(members)),
            "response_coverage": ratio(sum(r["status"] in {"completed", "abstained"} for r in members), len(members))}
    supported = [r for r in rows if r["known_archive_support_count"]]
    return {"questions": len(rows), "structured_correct": sum(r["correct"] for r in rows),
        "structured_accuracy": ratio(sum(r["correct"] for r in rows), len(rows)),
        "building_macro_accuracy": ratio(sum(r["structured_accuracy"] for r in buildings.values()), len(buildings)),
        "independent_buildings": len(buildings), "buildings": buildings, "outcome_counts": dict(counts),
        "change_stability": change_stability(rows),
        "response_coverage": ratio(counts["completed"] + counts["abstained"], len(rows)),
        "decision_coverage": ratio(counts["completed"], len(rows)),
        "legitimate_abstentions": sum(r["legitimate_abstention"] for r in rows),
        "known_support_questions": None if diagnostic else len(supported),
        "known_support_hit_rate": None if diagnostic else ratio(
            sum(r["known_support_hits"] > 0 for r in supported), len(supported)),
        "known_support_recall": None if diagnostic else ratio(
            sum(r["known_support_hits"] for r in supported),
            sum(r["known_archive_support_count"] for r in supported)),
        "citation_id_validity": ratio(sum(r["valid_citations"] for r in rows), sum(r["citations"] for r in rows)),
        "cost_totals": {k: sum(r["costs"].get(k, 0) for r in rows) for k in (
            "model_calls", "qwen_requests", "retrieval_rounds", "input_tokens", "output_tokens", "images", "repeated_images",
            "cache_hits", "model_loads", "worker_starts", "retries", "elapsed_seconds")},
        "incomplete_cost_cases": sum(bool(r["costs"].get("incomplete")) for r in rows)}


def annotation_diagnostics(answers_path, labels, fingerprints):
    """Audit annotation-derived drafting signals against reviewed cases, outside the primary endpoint."""
    private = qa.read_bound(answers_path, fingerprints)
    reviewed = qa.read_bound(private["review_source"]["path"], fingerprints, private["review_source"]["sha256"])
    candidates = qa._load_candidates(reviewed["candidates_path"], fingerprints)
    damage_classes = set(candidates["source"].get("damage_categories", []))
    rows = []
    for case in candidates["candidates"]:
        if case["question_id"] not in labels:
            continue
        label = labels[case["question_id"]]
        facts = curation.proposals(case, fingerprints, candidates["source"].get("annotation_targets"))["positive_annotation_facts"]
        positive = {r["observation_id"] for r in facts if r["category"] in damage_classes}
        first = next((r["observation_id"] for r in case["observations"] if r["observation_id"] in positive), None)
        rows.append({"question_id": case["question_id"], "candidate_family": case["candidate_type"],
            "reviewed_assessment": label["assessment"], "positive_annotation_facts": facts,
            "first_annotated_damage_observation_id": first,
            "earliest_annotation_matches_reviewed_visible_presence": first in {label.get("earliest_observation_id"),
                *label.get("equivalent_observation_ids", [])} if first is not None and label["assessment"] == "earliest_presence" else None})
    assessable = [r for r in rows if r["reviewed_assessment"] in {"confirmed_change", "confirmed_stability"}]
    flagged = [r for r in assessable if r["candidate_family"] == "possible_change"]
    changes = [r for r in assessable if r["reviewed_assessment"] == "confirmed_change"]
    hits = sum(r["reviewed_assessment"] == "confirmed_change" for r in flagged)
    earliest = [r for r in rows if r["reviewed_assessment"] == "earliest_presence"]
    return qa._private("www_annotation_drafting_diagnostics", cases=rows,
        scope="Separate annotation-derived drafting audit, not an answer-model condition or temporal gold source",
        unknown_policy="Unannotated pixels remain unknown; equal masks do not prove stability",
        reviewed_assessable_cases=len(assessable), change_proposal_precision=ratio(hits, len(flagged)),
        change_proposal_recall=ratio(hits, len(changes)), earliest_reviewed_cases=len(earliest),
        earliest_annotated_matches_reviewed_rate=ratio(sum(r["earliest_annotation_matches_reviewed_visible_presence"] is True for r in earliest), len(earliest)))


def validated_result(saved, folder, question, prepared, common, support, protocol, fingerprints,
                     *, contract=None, search=None, replay=False):
    result = (saved or {"status": "missing", "answer": None, "costs": {"incomplete": True}}).copy()
    exposed = {}
    try:
        if (folder / "exposure.json").is_file():
            exposure = qa.read_bound(folder / "exposure.json", fingerprints)
            reject_forbidden(exposure)
            if contract and runner.actions.MODE in contract:
                ledger = result.get("source_costs", result["costs"])
                runner.policy.verify_access(contract, question, exposure, ledger)
                runner.actions.verify_context(
                    contract, result, folder,
                    lambda path, sha: qa.read_bound(path, fingerprints, sha))
            exposed = exposure["evidence"]
        if result["status"] in {"completed", "abstained"}:
            raw = qa.read_bound(folder / "final_raw.json", fingerprints)
            answer = runner.validate_answer(raw, question, exposed, prepared, common, support, protocol)
            if result.get("condition") == runner.template.E:
                runner.verify_template_answer(question, prepared, exposure, folder, result,
                                              raw, answer, fingerprints, contract=contract or {})
            if result.get("condition") in runner.actions.ADAPTIVE_MODES:
                runner.actions.verify(contract, question, prepared, search, folder, exposure,
                                      result, raw, answer, fingerprints, replay=replay)
            if answer != result["answer"] or answer["status"] != result["status"]:
                raise ValueError("Saved answer differs from its validated raw final JSON")
    except PrivateEvidenceError:
        raise
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as exc:
        result.update(status="error", answer=None, error="Saved answer validation: " + str(exc))
    if result["status"] not in {"completed", "abstained", "error", "failed", "missing"}:
        result.update(status="error", answer=None, error="Unknown saved execution status")
    return result, exposed


def structured_case(question, condition, label, result, member, physical_building_id, local, exposed,
                    *, diagnostic=False):
    """The saved score row, after the runner's answer validation."""
    identifier = question["question_id"]
    answer = result.get("answer") or {}
    tool_ids = {k for k, v in exposed.items() if v.get("origin") == "archive"}
    gold_support = set(label.get("supporting_evidence_ids", [])) - set(local)
    citations = answer.get("citations", [])
    row = {
        "question_id": identifier, "building_id": question["building_id"], "family": question["task"],
        "physical_building_id": physical_building_id, "decision": answer.get("decision"),
        "assessment": label["assessment"], "condition": condition,
        **{k: member[k] for k in ("cohort", "archival_stratum")},
        "status": result["status"], "correct": structured_correct(question, label, result), "error": result.get("error"),
        "legitimate_abstention": label["assessment"] == "insufficient_evidence" and result["status"] == "abstained",
        "known_archive_support_count": len(gold_support), "known_support_hits": len(gold_support & tool_ids),
        "known_cited_support_hits": len(gold_support & set(citations)),
        "known_support_exhaustive": label.get("known_support_exhaustive", False),
        "citations": len(citations), "valid_citations": len(set(citations) & set(exposed)),
        "costs": result.get("costs", {}),
    }
    if diagnostic:
        # Legacy ID overlaps include staged evidence, even before a failed
        # request. Only diagnose joins the actual top K, copies and call bytes.
        row.update(known_archive_support_count=None, known_support_hits=None,
                   known_cited_support_hits=None, control_unavailable=result.get("control_unavailable"))
        if runner.controls.reviewed_corpus(label) is None:
            row["known_support_exhaustive"] = None
    return row


def checked_cohort(questions_path, answers_path, public, labels, plan_doc, record, contract, fingerprints,
                   *, replay=False):
    """Check a frozen plan against the terminal run and the original reviewed export."""
    if not runner.valid_conditions(contract, replay=replay):
        raise ValueError("Unknown/duplicate conditions in the saved execution contract")
    if record.get("status") not in {"completed", "completed_with_errors", "failed", "interrupted"}:
        raise ValueError("Score only a terminal immutable inference run")
    if (plan_doc.get("kind") != "www_cohort_plan" or plan_doc["questions_sha256"] != sha256(questions_path)
            or plan_doc["answers_sha256"] != sha256(answers_path) or contract != plan_doc["execution_contract"]):
        raise ValueError("Evaluation questions/labels/model/corpus/protocol differ from the predeclared plan")
    if temporal_value(plan_doc["created_at"]) > temporal_value(record["started_utc"]):
        raise ValueError("Cohort/archival stratum was not frozen before model outcomes")
    identity_source = contract.get("identity_source")
    identities = (runner.archive.identity.Identities(identity_source["path"], fingerprints, identity_source["sha256"])
                  if identity_source else runner.archive.identity.Identities())
    _reference_corpus(labels, plan_doc.get("archive_corpus_sha256"), identity_source)
    if runner.policy.D in contract:
        runner.policy.verify_policy(contract, public["questions"], replay=replay)
        runner.policy.check_review(labels, plan_doc["archive_corpus_sha256"])
    members = {}
    for row in plan_doc["cases"]:
        if row["question_id"] in members:
            raise ValueError("Duplicate question in the fixed cohort plan")
        members[row["question_id"]] = row
    questions = {r["question_id"]: r for r in public["questions"]}
    if set(members) != set(questions):
        raise ValueError("Plan must retain the exact fixed cohort")
    if any(members[k].get("physical_building_id", q["building_id"]) != identities.physical(q["building_id"]) for k, q in questions.items()):
        raise ValueError("Plan and score use different physical building identities")
    return members, questions, identities


def index_results(saved, questions, conditions):
    reject_forbidden(saved, private_only=True)
    results = {}
    for result in saved:
        key = (result["question_id"], result["condition"])
        if key in results or key[0] not in questions or key[1] not in conditions:
            raise ValueError("Duplicate/unknown saved question-condition; no result-based cohort selection")
        results[key] = result
    return results


def paired_comparison(subset, summaries, contract, a, b, protocol):
    """Use exactly the score denominator and condition-major interruption policy."""
    contrast = b + " minus " + a
    observed = {r["condition"] for r in subset if r["status"] != "missing"}
    if not {a, b} <= set(contract["conditions"]):
        status = "not_planned_in_this_execution"
    elif subset and contract.get("execution_order") == "conditions_first" and not {a, b} <= observed:
        status = "pending_condition"
    else:
        left, right = summaries[a]["buildings"], summaries[b]["buildings"]
        differences = {name: right[name]["structured_accuracy"] - left[name]["structured_accuracy"]
                       for name in left}
        return {"contrast": contrast, "buildings": differences,
                "independent_buildings": len(differences),
                "mean_paired_difference": ratio(sum(differences.values()), len(differences)),
                "paired_confidence_intervals": paired_intervals(subset, a, b, protocol)}
    return {"contrast": contrast, "status": status, "mean_paired_difference": None,
            "paired_confidence_intervals": None}


def score(questions_path, answers_path, run_path, plan_path, out):
    fingerprints = Fingerprints()
    public, labels = evaluation.approved_cohort(questions_path, answers_path, fingerprints)
    plan_doc = qa.read_bound(plan_path, fingerprints)
    _verify_recorded_artifacts(Path(plan_path).resolve().parent, fingerprints.files)
    root = Path(run_path).resolve()
    _verify_recorded_artifacts(root, fingerprints.files)
    record = qa.read_bound(root / "run.json", fingerprints)
    contract = qa.read_bound(root / "contract.json", fingerprints)
    conditions = contract["conditions"]
    paired_policy = runner.policy.D in contract
    diagnostic = runner.comparison(contract)
    if paired_policy:
        runner.policy.verify_private_plan(root, record, contract, Path(plan_path).resolve(), fingerprints)
    elif diagnostic:
        plan_root = Path(plan_path).resolve().parent
        selection = qa.read_bound(plan_root / runner.controls.BINDING, fingerprints)
        if (digest(selection) != contract["diagnostic"]["selection_sha256"]
                or record["config"] != contract):
            raise ValueError("Diagnostic binding differs from the frozen execution")
        runner.controls.verify_plan_link(root, record, plan_root, fingerprints,
                                         private_plan=Path(plan_path).resolve())
    members, questions, identities = checked_cohort(
        questions_path, answers_path, public, labels, plan_doc, record, contract, fingerprints)
    identity_source = contract.get("identity_source")
    if (root / "results.json").is_file():
        payload = qa.read_bound(root / "results.json", fingerprints)
        if payload.get("questions_sha256") != sha256(questions_path) or payload.get("contract_sha256") != digest(contract):
            raise ValueError("Saved results do not bind this execution contract")
        saved = payload["results"]
    else:
        saved = [qa.read_bound(p, fingerprints) for p in sorted((root / "questions").glob("*/*/result.json"))]
    results = index_results(saved, questions, conditions)
    search = None
    if runner.actions.MODE in contract:
        links = qa.read_bound(root / "input_hashes.json", fingerprints)
        index, = [p for p, h in links.items() if h == contract["archive_index_sha256"]]
        fingerprints.add(index, contract["archive_index_sha256"])
        search = runner.archive.ArchiveSearch(index, contract["config"], fingerprints,
                                              synthetic=contract["synthetic_fixture"],
                                              identities=identities)
    journal = new_run(out, {"questions_sha256": sha256(questions_path), "answers_sha256": sha256(answers_path),
        "plan_sha256": sha256(plan_path), "inference_run": str(root), "primary_endpoint": "reviewed_task_specific_structured_answer"}, "www_offline_metrics")
    try:
        runner.identify_trial(journal, contract)
        rows, normalized, blind, blind_key, panels, blind_items = [], {}, [], [], [], []
        (journal.out / "assets").mkdir()
        blind_salt = secrets.token_hex(16)
        gold_panels = []
        gold_root = journal.out / "reviewed-overlays.private"
        gold_root.mkdir()
        for identifier, question in questions.items():
            validation = journal.out / "validation" / identifier
            validation.mkdir(parents=True)
            prepared, local, common, support = runner._prepare(question, validation, fingerprints, contract["protocol"])
            label = labels[identifier]
            gold_dir = gold_root / identifier
            gold_dir.mkdir()
            images = []
            for number, event in enumerate(label.get("events", [])):
                path = runner._overlay(gold_dir, event, local[prepared["selected_observations"][-1]], number, reviewed=True)
                images.append({"src": path.relative_to(gold_root).as_posix(), "label": "PRIVATE REVIEWED / " + event["event_id"]})
            if images:
                gold_panels.append({"title": identifier, "caption": "Reviewed events on saved region_crop_pixels; geometric support is not localization accuracy.", "panels": images})
            for condition in conditions:
                folder = root / "questions" / identifier / condition
                if paired_policy and (identifier, condition) in results:
                    choice = runner.search_choice(contract, condition, question, prepared)
                    if qa.read_bound(folder / "exposure.json", fingerprints).get("search_decision") != choice:
                        raise ValueError("Search decision differs from the frozen plan")
                result, exposed = validated_result(results.get((identifier, condition)), folder, question,
                                                   prepared, common, support, contract["protocol"],
                                                   fingerprints, contract=contract, search=search)
                normalized[identifier, condition] = result
                row = structured_case(question, condition, label, result, members[identifier],
                                      identities.physical(question["building_id"]), local, exposed,
                                      diagnostic=diagnostic)
                rows.append(row)
                blind_id = digest([blind_salt, identifier, condition])[:16]
                blind_row, blind_item, section, trace = factual.blind_case(question, result, exposed, folder, journal.out,
                    fingerprints, blind_id, root=root, target={"reference_answer": label["reference_answer"]},
                    successful_only=diagnostic)
                blind.append(blind_row)
                blind_items.append(blind_item)
                panels.append(section)
                blind_key.append({"blind_id": blind_id, "question_id": identifier, "condition": condition, **trace})
        summaries, paired = {}, {}
        groups = [("development", "development"), ("evaluation", "evaluation")]
        if plan_doc.get("cohort_scope") == "all_reviewed":
            groups = [("all_reviewed", None)]
        for cohort, selected_cohort in groups:
            for stratum in ("all", "archival"):
                subset = [r for r in rows if (selected_cohort is None or r["cohort"] == selected_cohort)
                          and (stratum == "all" or r["archival_stratum"])]
                key = cohort + "/" + stratum
                summaries[key] = {}
                for condition in conditions:
                    selected = [r for r in subset if r["condition"] == condition]
                    summaries[key][condition] = {**aggregate(selected, diagnostic=diagnostic), "families": {
                        family: aggregate([r for r in selected if r["family"] == family],
                                          diagnostic=diagnostic)
                        for family in sorted({r["family"] for r in selected})}}
                paired[key] = []
                for a, b in contrasts_for(contract):
                    paired[key].append(paired_comparison(
                        subset, summaries[key], contract, a, b, plan_doc.get("aggregation_protocol", AGGREGATION)))
        localization, localization_strata = {}, {}
        for condition in conditions:
            wrapped = []
            for identifier in questions:
                result = normalized[identifier, condition]
                answer = result.get("answer") or {}
                wrapped.append({"question_id": identifier, "status": result["status"], "decision": answer.get("decision"),
                    "error": result.get("error"), "earliest_observation_id": (answer.get("observation_ids") or [None])[0],
                    "regions": [{**box, "prediction_id": identifier + f":box-{i+1}", "rank": i+1}
                        for i, box in enumerate(answer.get("boxes", []))] if answer.get("decision") == "change" else []})
            prediction = journal.out / ("predictions-" + condition + ".json")
            wrapper = {"schema_version": 1, "kind": "facade_qa_predictions", "model_manifest_sha256": sha256(questions_path),
                "ranking_source": {"kind": "saved_rank", "source": "saved model box order before private labels"}, "cases": wrapped}
            write_json(prediction, wrapper)
            evaluation.evaluate(questions_path, answers_path, prediction, journal.out / ("localization-" + condition), thresholds=(.25, .5),
                                identity_map=identity_source["path"] if identity_source else None)
            evaluated = read_json(journal.out / ("localization-" + condition) / "evaluation.json")
            # Preserve physical event matching and fixed-domain pixel diagnostics from qa evaluate.
            localization[condition] = [{**r, "physical_event_f1": ratio(2*r["matched"], r["eligible_events"] + r["available_predictions"])}
                                       for r in evaluated["pooled"]["localization"]]
            checked = evaluation._predictions(wrapper, questions, journal.out, fingerprints)
            localization_strata[condition] = {}
            for cohort, selected_cohort in groups:
                for stratum in ("all", "archival"):
                    ids = [key for key in questions if (selected_cohort is None or members[key]["cohort"] == selected_cohort)
                           and (stratum == "all" or members[key]["archival_stratum"])]
                    values = evaluation._aggregate({k: {**questions[k], "physical_building_id": identities.physical(questions[k]["building_id"])} for k in ids},
                                                  {k: labels[k] for k in ids}, {k: checked[k] for k in ids}, (.25, .5))
                    localization_strata[condition][cohort + "/" + stratum] = [{**r, "physical_event_f1": ratio(2*r["matched"], r["eligible_events"] + r["available_predictions"])} for r in values["localization"]]
        annotation_report = annotation_diagnostics(answers_path, labels, fingerprints)
        annotation_report["synthetic_fixture"] = contract["synthetic_fixture"]
        report = qa._private("www_metrics", primary_endpoint="task-specific structured correctness; free-text semantics require human review",
            cohort_scope=plan_doc.get("cohort_scope", "audited_cohorts"),
            frozen_exposure=[{k: member.get(k) for k in ("question_id", "cohort", "qa_exposure_status", "evaluation_eligible")}
                             for member in members.values()],
            synthetic_fixture=contract["synthetic_fixture"],
            denominator="all predeclared question-condition rows including errors and missing", summaries=summaries,
            aggregation_protocol=plan_doc.get("aggregation_protocol", AGGREGATION),
            aggregation_protocol_source="frozen_plan" if "aggregation_protocol" in plan_doc else "fixed_code_defaults_for_legacy_plan",
            identity_source=identities.source,
            paired_building_differences=paired, localization=localization, localization_by_cohort_and_stratum=localization_strata, cases=rows,
            citation_scope="ID exposure validity and known-support hit/recall; not entailment; other sources are not automatically irrelevant",
            archive_scope=(read_json(root / "summary.json").get("comparison_scope") if (root / "summary.json").is_file()
                           else "plumbing_no_archive" if contract["archive_index_sha256"] is None else "frozen_archive_incomplete_run"),
            input_sha256=fingerprints.files)
        if diagnostic:
            report["citation_scope"] = "ID validity only. See www diagnose for verified delivery and Hit@K."
            key = runner.policy.D if paired_policy else "diagnostic"
            report[key] = contract[key]
            if runner.template.E in contract:
                report[runner.template.E] = contract[runner.template.E]
            for mode in runner.actions.ADAPTIVE_MODES:
                if mode in contract:
                    report[mode] = contract[mode]
        write_json(journal.out / "metrics.private.json", report)
        write_json(journal.out / "annotation-diagnostics.private.json", annotation_report)
        write_static_gallery(gold_root, "PRIVATE — reviewed localization, never an inference input", gold_panels)
        curation.csv_rows(journal.out / "structured-cases.private.csv", rows)
        factual.write_blind(journal.out, blind, blind_items, panels, blind_key)
        fingerprints.verify()
        summary = {"status": "completed", "questions": len(questions), "conditions": list(conditions),
            "cohort_condition_rows": len(rows), "report_path": str(journal.out / "gallery.html"),
            "synthetic_fixture": contract["synthetic_fixture"],
            "metrics": str(journal.out / "metrics.private.json"), "statistical_unit": "physical_building"}
        write_json(journal.out / "summary.json", summary)
        runner.finish_stage(journal, "completed", summary=summary)
        return summary
    except BaseException as exc:
        runner.finish_stage(journal, "failed", error=str(exc))
        raise
    finally:
        journal.close()
