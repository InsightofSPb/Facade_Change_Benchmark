"""Read one immutable WWW execution. No inference, re-ranking or new scoring."""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import importlib
import json
from pathlib import Path
import re
import time
from types import SimpleNamespace

import numpy as np

from ..history_features import Fingerprints, digest
from ..io import sha256, write_json
from .runner import new_run
from .store import temporal_value

evaluation = importlib.import_module(".2026-11-15_www_evaluation", __package__)
qa, runner, factual = evaluation.qa, evaluation.runner, evaluation.factual
A, B, C = runner.CONDITIONS
controls = runner.controls
PLUS, ORACLE = controls.PLUS, controls.ORACLE
D = runner.policy.D
E = runner.template.E
ADAPTIVE = runner.actions.MODE
F = runner.actions.F
ADAPTIVE_MODES = runner.actions.ADAPTIVE_MODES
WORKER_CONSUMPTION = ("input_tokens", "output_tokens", "model_calls", "images")
YES, NO, UNKNOWN, NA = "yes", "no", "unknown", "not_applicable"
STEPS = ("allowed", "proposed", "accepted", "started", "delivered")
CELLS = ("both_correct", "first_only", "second_only", "both_wrong")
INPUT_ERRORS = (ValueError, OSError, TypeError, KeyError, IndexError, AttributeError)


class Conflict(ValueError):
    """Stable reason codes, without input values in the public report."""


class Missing(FileNotFoundError):
    """Absence and disagreement have different implications for a comparison."""


def require(valid, reason):
    if not valid:
        raise Conflict(reason)


def state(value):
    return UNKNOWN if value is None else YES if value else NO


def fields(row, *keys):
    return {k: row.get(k) for k in keys}


def unique(rows, key, name):
    result = {}
    for row in rows:
        identifier = key(row)
        require(identifier not in result, "duplicate_" + name)
        result[identifier] = row
    return result


def by_question(rows, name):
    return unique(rows, lambda r: r["question_id"], name)


def by_evidence(rows):
    return unique(rows, lambda r: r["evidence_id"], "evidence_id")


def check_file(path, expected, fingerprints, reason):
    # Keep the actual hash even for a rejected input.
    path = Path(path).resolve()
    actual = fingerprints.files.get(str(path)) or fingerprints.add(path)
    require(expected == actual, reason)
    return actual


def linked_path(links, expected, name):
    """Follow an exact frozen digest. Never glob for labels or choose a recent run."""
    paths = [Path(p) for p, h in sorted(links.items()) if h == expected and Path(p).is_file()]
    if not paths:
        raise Missing("missing_bound_" + name)
    return paths[0]


def check_links(links, fingerprints, issues, scope):
    for name, expected in sorted(links.items()):
        if Path(name).is_file():
            check_file(name, expected, fingerprints, scope + "_input_hash_mismatch")
        else:
            issues.append({"reason": scope + "_input_unavailable", "path": name,
                           "expected_sha256": expected})


def run_record(folder, kind, fingerprints, issues):
    record = qa.read_bound(folder / "run.json", fingerprints)
    require(record.get("kind") == kind, "different_run_kind")
    require(record.get("status") in {"completed", "completed_with_errors", "failed", "interrupted"},
            "nonterminal_run")
    if "config" in record:
        require(digest(record["config"]) == record["config_sha256"], "config_hash_mismatch")
    # Unlike score, allow a partial archive. Check all surviving original bytes,
    # including call files. Missing calls must not erase a verified score.
    for name, expected in sorted(record.get("artifact_sha256", {}).items()):
        path = (folder / name).resolve()
        require(not Path(name).is_absolute() and folder in path.parents, "artifact_outside_run")
        if (kind == "www_task_qa" and runner.comparison(record.get("config", {}))
                and name == "input_hashes.json"):
            # Checked separately so a damaged plan link cannot erase intact calls.
            continue
        if path.is_file():
            check_file(path, expected, fingerprints, "artifact_hash_mismatch")
        else:
            issues.append({"reason": "missing_artifact", "path": str(path),
                           "expected_sha256": expected})
    return record


def check_predictions(root, read, contract, results, issues):
    conditions = contract["conditions"]
    expected = {root / f"predictions-{c}.json" for c in conditions}
    require(set(root.glob("predictions-*.json")) <= expected, "unplanned_predictions")
    for mode in conditions:
        path = root / f"predictions-{mode}.json"
        if not path.is_file():
            issues.append({"reason": "missing_predictions", "condition": mode})
            continue
        doc = read(path)
        require(doc["model_manifest_sha256"] == contract["questions_sha256"]
                and doc["kind"] == "facade_qa_predictions", "prediction_manifest_mismatch")
        short = by_question(doc["cases"], "prediction")
        require(set(short) == {q for q, c in results if c == mode}, "prediction_keys_mismatch")
        for qid, row in short.items():
            result = results[qid, mode]
            answer = result.get("answer") or {}
            keys = ("status", "decision", "error")
            require(fields(row, *keys) == fields(result, *keys)
                    and row["earliest_observation_id"] == (answer.get("observation_ids") or [None])[0],
                    "prediction_result_mismatch")
            boxes = answer.get("boxes", []) if result["decision"] == "change" else []
            require(row["regions"] == [{**box, "prediction_id": f"{qid}:box-{i}", "rank": i}
                                       for i, box in enumerate(boxes, 1)], "prediction_boxes_mismatch")


def saved_results(root, read, contract, questions, issues):
    conditions = contract["conditions"]
    individual = []
    for path in sorted((root / "questions").glob("*/*/result.json")):
        result = read(path)
        require((result["question_id"], result["condition"]) == (path.parent.parent.name, path.parent.name),
                "result_directory_mismatch")
        individual.append(result)
    per_case = evaluation.index_results(individual, questions, conditions)
    results = per_case
    if (root / "results.json").is_file():
        doc = read(root / "results.json")
        require(doc["questions_sha256"] == contract["questions_sha256"], "results_questions_mismatch")
        require(doc["contract_sha256"] == digest(contract), "results_contract_mismatch")
        require(doc["conditions"] == conditions, "results_conditions_mismatch")
        require(doc["kind"] == "www_public_answers", "different_results_format")
        results = evaluation.index_results(doc["results"], questions, conditions)
        for key, result in per_case.items():
            require(results.get(key) == result, "individual_result_mismatch")
    else:
        issues.append({"reason": "missing_results_json"})
    for (qid, mode), result in sorted(results.items()):
        require(all(result[k] == questions[qid][k] for k in ("building_id", "task", "split")),
                "result_ownership_mismatch")
        if (qid, mode) not in per_case:
            issues.append({"question_id": qid, "condition": mode, "reason": "missing_individual_result"})
    check_predictions(root, read, contract, results, issues)
    return results


def fragment_provenance(root, read, contract, questions):
    """Cross-check surviving RunStore copies without inventing a run ID or finish state."""
    snapshot = None
    if (root / "experiment_contract.json").is_file():
        experiment = read(root / "experiment_contract.json", public=False)
        require(experiment["config"] == contract, "experiment_contract_mismatch")
        snapshot = experiment["source"]
    if (root / "source_snapshot.json").is_file():
        source = read(root / "source_snapshot.json", public=False)
        require(snapshot is None or source == snapshot, "different_source_snapshot")
        snapshot = source
    if snapshot is not None:
        require(digest(snapshot["files"]) == snapshot["source_sha256"], "snapshot_hash_mismatch")
        for name, expected in contract.get("implementation_sha256", {}).items():
            path = ("facade_change/" + name[3:] if name.startswith("../")
                    else "facade_change/agentic/" + name)
            if path in snapshot["files"]:
                require(snapshot["files"][path] == expected, "implementation_hash_mismatch")
    for folder in (root / "questions").glob("*/*"):
        if folder.is_dir():
            require(folder.parent.name in questions and folder.name in contract["conditions"],
                    "unplanned_trace_directory")


def saved_inference(root, fingerprints, issues):
    manifest = root / "run.json"
    try:
        manifest.lstat()
    except FileNotFoundError:
        record = {}
        issues.append({"reason": "missing_run_manifest", "path": str(manifest)})
    else:
        require(manifest.is_file() and not manifest.is_symlink(), "invalid_run_manifest")
        record = run_record(root, "www_task_qa", fingerprints, issues)
        require(record.get("run_id") and record.get("started_utc")
                and isinstance(record.get("artifact_sha256"), dict), "invalid_run_manifest")
    hashes = record.get("artifact_sha256", {})

    def read(path, expected=None, *, public=True):
        if expected is not None:
            check_file(path, expected, fingerprints, "call_hash_mismatch")
        return factual.read_saved(path, fingerprints, root, hashes, public_evidence=public)

    contract = read(root / "contract.json", public=False)
    require(record.get("config", contract) == contract, "run_contract_mismatch")
    require(runner.valid_conditions(contract, replay=True), "invalid_conditions")
    for name in ("config.json", "request.json"):
        if (root / name).is_file():
            require(read(root / name, public=False) == contract, "run_config_mismatch")
    links = {}
    inputs = root / "input_hashes.json"
    if inputs.is_file():
        try:
            links = read(inputs, public=False)
            require(isinstance(links, dict), "invalid_inference_input_hashes")
        except INPUT_ERRORS:
            if not runner.comparison(contract):
                raise
            links = {}
            issues.append({"reason": "invalid_diagnostic_input_hashes"})
    if not record and not links:
        issues.append({"reason": "missing_inference_input_hashes"})
    if links:
        require(contract["questions_sha256"] in links.values(), "input_questions_hash_mismatch")
        if contract.get("archive_index_sha256"):
            require(contract["archive_index_sha256"] in links.values(), "input_index_hash_mismatch")
    trace_links = links
    if "diagnostic" in contract:
        private = {str(folder / name) for folder in controls.plan_inputs(links)
                   for name in ("run.json", controls.BINDING)}
        trace_links = {p: h for p, h in links.items() if p not in private}
    elif D in contract:
        manifest = (record.get("policy_plan") or {}).get("path")
        trace_links = {p: h for p, h in links.items() if p != manifest}
    check_links(trace_links, fingerprints, issues, "inference")
    path = root / "questions.json"
    frozen = contract["questions_sha256"]
    if fingerprints.add(path) != frozen:
        # The runner serializes a copy. Only a byte-bound original can explain
        # a noncanonical JSON encoding; never substitute a semantic hash.
        # A fragment lacks the manifest hash for that serialized copy.
        require(record, "questions_hash_mismatch")
        source = linked_path(links, frozen, "questions")
        require(qa.read_bound(source, fingerprints, frozen) == read(path), "questions_mismatch")
    questions = by_question(runner.public_questions(path)["questions"], "question")
    if not questions:
        raise Missing("no_questions")
    if D in contract:
        runner.policy.verify_policy(contract, questions.values(), replay=True)
    if "diagnostic" in contract:
        source = Path(controls.__file__)
        if contract["implementation_sha256"].get(source.name) != sha256(source):
            issues.append({"reason": "different_diagnostic_implementation"})
        limit = contract["protocol"]["max_query_chars"]
        policies = [controls.query_policy(q, limit) for q in questions.values()]
        require(digest(policies) == contract["diagnostic"]["policy_sha256"],
                "different_diagnostic_policy")
    if not record:
        fragment_provenance(root, read, contract, questions)
    results = saved_results(root, read, contract, questions, issues)
    return SimpleNamespace(root=root, record=record, fragment=not record, read=read, contract=contract, links=links,
                           questions=questions, results=results, fingerprints=fingerprints, issues=issues)


def frozen_archive(run, links):
    """Read only bound metadata. No ArchiveSearch construction or vector operations."""
    index_sha = run.contract["archive_index_sha256"]
    if not index_sha:
        return None
    try:
        index_path = linked_path(links, index_sha, "archive_index")
        index = qa.read_bound(index_path, run.fingerprints, index_sha)
        require(index["kind"] == "www_archive_jina_index"
                and index["synthetic_fixture"] == run.contract["synthetic_fixture"]
                and index["jina_options"] == run.contract["config"]["models"]["jina"],
                "archive_index_protocol_mismatch")
        corpus = qa.read_bound(index["corpus_path"], run.fingerprints, index["corpus_sha256"])
    except FileNotFoundError:
        run.issues.append({"reason": "archive_metadata_unavailable"})
        return None
    records = by_evidence(corpus["records"])
    for entry in index["entries"]:
        require(digest(records[entry["evidence_id"]]) == entry["record_sha256"],
                "indexed_record_mismatch")
    return SimpleNamespace(index=index, corpus=corpus, records=records, identities=run.identities,
                           root=Path(index["corpus_path"]).parent)


def preparation(run, q):
    folder = run.root / "questions" / q["question_id"]
    path = folder / "preparation.json"
    local = unique(q["observations"], lambda r: r["observation_id"], "observation")
    prepared = None
    if path.is_file():
        prepared = run.read(path)
        require(isinstance(prepared, dict), "invalid_preparation")
    selected = prepared["selected_observations"] if prepared is not None else []
    for key, observation in local.items():
        for kind in ("rgb", "support"):
            source = Path(observation[kind + "_path"])
            if source.is_file():
                check_file(source, observation[kind + "_sha256"], run.fingerprints,
                           "local_observation_hash_mismatch")
            elif prepared is None or key in selected:
                run.issues.append({"question_id": q["question_id"], "reason": "local_bytes_unavailable",
                                   "observation_id": key, "component": kind})
    if prepared is None:
        run.issues.append({"question_id": q["question_id"], "reason": "missing_preparation"})
        return {}
    require(prepared["question"] == q, "preparation_question_mismatch")
    omitted = [r["observation_id"] for r in prepared["omitted_observations"]]
    require(set(selected + omitted) == set(local) and len(selected + omitted) == len(local)
            and len(selected) <= run.contract["protocol"]["max_local_images"],
            "local_selection_mismatch")
    require(selected == sorted(selected, key=lambda k: (temporal_value(local[k]["date"]), k))
            and set(q["task_dates"]) <= {local[k]["date"] for k in selected},
            "local_dates_mismatch")
    dates = sorted(q["task_dates"], key=temporal_value)
    require(prepared["compared_observations"] == [
        next(k for k in selected if local[k]["date"] == date) for date in (dates[0], dates[-1])],
        "compared_observations_mismatch")
    support = folder / "common_support.npy"
    if support.is_file():
        check_file(support, prepared["common_support_sha256"], run.fingerprints, "support_hash_mismatch")
    return prepared


def matched_case(run, qid, mode, label, member, row):
    """Compare the bound row with the same score endpoint. Never generate a missing row."""
    q = run.questions[qid]
    folder = run.root / "questions" / qid / mode
    saved = run.results.get((qid, mode))
    if not saved and row["status"] != "missing":
        raise Missing("missing_scored_result")
    prepared = run.prepared[qid]
    common = support = None
    if saved and saved["status"] in {"completed", "abstained"}:
        if not prepared:
            raise Missing("missing_score_preparation")
        if row["status"] in {"completed", "abstained"} and not all(
                (folder / name).is_file() for name in ("exposure.json", "final_raw.json")):
            raise Missing("missing_saved_answer_validation")
        common = np.load(folder.parent / "common_support.npy", allow_pickle=False)
        require(common.dtype == bool and list(common.shape) == q["frame"]["shape"]
                and int(common.sum()) == prepared["common_pixels"], "support_grid_mismatch")
        compared = prepared["compared_observations"]
        support = {"evidence_id": "support-" + digest([qid, compared])[:20],
                   "geometry": {"crop_shape": list(common.shape),
                                "anchor_sha256": q["frame"]["anchor_sha256"],
                                "bbox_xyxy": q["frame"]["anchor_bbox_xyxy"]}}
    result, exposed = evaluation.validated_result(
        saved, folder, q, prepared, common, support, run.contract["protocol"], run.fingerprints,
        contract=run.contract, search=run.archive, replay=True)
    local = prepared.get("selected_observations", [r["observation_id"] for r in q["observations"]])
    expected = evaluation.structured_case(
        q, mode, label, result, member, run.identities.physical(q["building_id"]), local, exposed,
        diagnostic=runner.comparison(run.contract))
    require(type(row["correct"]) is bool and all(row[k] == v for k, v in expected.items()),
            "score_case_mismatch")


def private_document(path, kind, run_kind, run):
    if not path or not path.is_file():
        raise Missing("missing_" + kind)
    record = {}
    if (path.parent / "run.json").is_file():
        record = run_record(path.parent, run_kind, run.fingerprints, run.issues)
        require(record["status"] == "completed" and path.name in record["artifact_sha256"],
                "unbound_private_artifact")
    doc = qa.read_bound(path, run.fingerprints)
    if not doc.get("cases"):
        raise Missing("missing_" + kind + "_cases")
    require(doc["kind"] == kind and doc["access"] == qa.PRIVATE, "unexpected_private_format")
    return doc, record.get("config", {})


def checked_plan(run, plan_path, launch):
    """Validate frozen membership before looking at any scored rows."""
    contract = run.contract
    if D in contract:
        try:
            runner.policy.verify_private_plan(run.root, run.record, contract, plan_path, run.fingerprints)
        except FileNotFoundError as exc:
            raise Missing("missing_policy_plan_link") from exc
        except ValueError as exc:
            raise Conflict("different_policy_plan") from exc
    if "diagnostic" in contract:
        try:
            controls.verify_plan_link(run.root, run.record, plan_path.parent, run.fingerprints,
                                      private_plan=plan_path)
        except FileNotFoundError as exc:
            raise Missing("missing_diagnostic_plan_link") from exc
        except ValueError as exc:
            raise Conflict("different_diagnostic_plan") from exc
        source = Path(controls.__file__)
        require(contract["implementation_sha256"].get(source.name) == sha256(source),
                "different_diagnostic_implementation")
    plan, config = private_document(plan_path, "www_cohort_plan", "www_cohort_freeze", run)
    require(plan["execution_contract"]["conditions"] == contract["conditions"], "different_conditions")
    require(plan["execution_contract"]["archive_index_sha256"] == contract["archive_index_sha256"],
            "different_archive_index")
    require(plan["execution_contract"] == contract, "different_execution_contract")
    require(plan["questions_sha256"] == contract["questions_sha256"], "different_questions")
    protocol = plan.get("aggregation_protocol", evaluation.AGGREGATION)
    require(type(protocol.get("seed")) is int and protocol["seed"] >= 0
            and protocol == {**evaluation.AGGREGATION, "seed": protocol["seed"]}, "different_aggregation")
    declared = by_question(plan["cases"], "plan_question")
    require(declared.keys() == run.questions.keys(), "different_plan_questions")
    for qid, member in declared.items():
        building = run.questions[qid]["building_id"]
        require(member["building_id"] == building, "different_plan_building")
        if run.identities:
            require(member.get("physical_building_id", building) == run.identities.physical(building),
                    "different_plan_physical_building")
    sources = plan["input_sha256"]
    check_links(sources, run.fingerprints, run.issues, "plan")
    archive = run.archive
    if contract["archive_index_sha256"]:
        archive = archive or frozen_archive(run, plan["input_sha256"])
        if archive is None:
            raise Missing("missing_bound_archive_index")
        require(archive.index["corpus_sha256"] == plan["archive_corpus_sha256"]
                and plan["archive_corpus_sha256"] in plan["input_sha256"].values()
                and contract["archive_index_sha256"] in plan["input_sha256"].values(), "different_corpus")
    else:
        require(plan["archive_corpus_sha256"] is None, "different_corpus")
    bindings = fields(plan, "questions_sha256", "answers_sha256")
    if config:
        expected = {**bindings, "inventory_sha256": plan["inventory_sha256"],
                    "execution_contract_sha256": digest(contract)}
        if F in contract:
            expected[F] = contract[F]
        require(config == expected, "plan_config_mismatch")
    if launch and launch.is_file():
        original = qa.read_bound(launch, run.fingerprints)
        check_links(original, run.fingerprints, run.issues, "launch")
        for expected in bindings.values():
            path = linked_path(sources, expected, "export")
            require(original.get(str(path)) == expected, "different_launch_export")
        require(plan["inventory_sha256"] in original.values(), "different_launch_inventory")
        if archive:
            require(archive.index["corpus_sha256"] in original.values(), "different_launch_corpus")
    if run.fragment:
        raise Missing("unverified_plan_freeze_time")
    questions = linked_path(sources, plan["questions_sha256"], "questions")
    answers = linked_path(sources, plan["answers_sha256"], "answers")
    public, labels = evaluation.evaluation.approved_cohort(questions, answers, run.fingerprints)
    members, cohort, identities = evaluation.checked_cohort(
        questions, answers, public, labels, plan, run.record, contract, run.fingerprints, replay=True)
    require(cohort == run.questions, "different_public_questions")
    if "diagnostic" in contract:
        selected = controls.selection(public["questions"], labels, archive)
        require(digest(selected) == contract["diagnostic"]["selection_sha256"],
                "different_oracle_selection")
        run.selection = selected
    inventory = qa.read_bound(linked_path(sources, plan["inventory_sha256"], "inventory"),
                              run.fingerprints, plan["inventory_sha256"])
    require(inventory.get("identity_source") == identities.source, "different_inventory_identity")
    views = unique(inventory["views"], lambda v: (v["building_id"], v["view_id"]), "view")
    for qid, q in cohort.items():
        member = members[qid]
        view = views[q["building_id"], q["view_id"]]
        require(view["split"] == q["split"] and view["cohort"] == member["cohort"] and view["eligible"]
                and member["archival_stratum"] == labels[qid]["archival_stratum"]
                and not identities.pending(q["building_id"]), "different_identity_split_or_stratum")
    run.archive = archive
    return SimpleNamespace(plan=plan, path=plan_path, members=members, labels=labels,
                           questions=questions, answers=answers)


def checked_quality(run, frozen, report_path):
    plan, members, labels = frozen.plan, frozen.members, frozen.labels
    contract = run.contract
    report, config = private_document(report_path, "www_metrics", "www_offline_metrics", run)
    require(report.get("diagnostic") == contract.get("diagnostic"), "different_diagnostic_policy")
    require(report.get(D) == contract.get(D), "different_search_policy")
    require(report.get(E) == contract.get(E), "different_evidence_template")
    for mode in ADAPTIVE_MODES:
        require(report.get(mode) == contract.get(mode), "different_adaptive_policy")
    scored = unique(report["cases"], lambda r: (r["question_id"], r["condition"]), "score_case")
    expected = {(q, c) for q in run.questions for c in contract["conditions"]}
    require(not set(scored) - expected, "different_score_cohort_or_conditions")
    if expected - set(scored):
        raise Missing("missing_score_cases")
    if config:
        bindings = fields(plan, "questions_sha256", "answers_sha256")
        require(Path(config["inference_run"]).resolve() == run.root, "different_inference_run")
        require(config["plan_sha256"] == sha256(frozen.path)
                and fields(config, *bindings) == bindings, "score_plan_mismatch")
    links = report["input_sha256"]
    for path in (frozen.path, run.root / "run.json", run.root / "contract.json",
                 run.root / "questions.json", run.root / "results.json"):
        if path.is_file():
            require(links.get(str(path)) == run.fingerprints.files[str(path)], "score_binding_mismatch")
    if not (run.root / "results.json").is_file():
        for qid, mode in run.results:
            path = run.root / "questions" / qid / mode / "result.json"
            require(links.get(str(path)) == run.fingerprints.files[str(path)], "unbound_result")
    check_links(links, run.fingerprints, run.issues, "score")
    require(links.get(str(frozen.questions)) == plan["questions_sha256"]
            and links.get(str(frozen.answers)) == plan["answers_sha256"], "different_score_export")
    require(report.get("identity_source") == run.identities.source
            and report["synthetic_fixture"] == contract["synthetic_fixture"]
            and report["cohort_scope"] == plan["cohort_scope"], "different_score_protocol")
    if "frozen_exposure" in report:
        exposure = by_question(report["frozen_exposure"], "frozen_exposure")
        require(exposure == {qid: fields(m, "question_id", "cohort", "qa_exposure_status",
                                        "evaluation_eligible") for qid, m in members.items()},
                "different_frozen_exposure")
    require(report.get("aggregation_protocol", evaluation.AGGREGATION)
            == plan.get("aggregation_protocol", evaluation.AGGREGATION), "different_aggregation")
    for (qid, mode), row in sorted(scored.items()):
        matched_case(run, qid, mode, labels[qid], members[qid], row)
    return scored


def contrasts(rows, contract, protocol, *, comparisons=None):
    """Score totals retain missing rows. The auxiliary intersection is descriptive."""
    conditions = contract["conditions"]
    cases = unique(rows, lambda r: (r["question_id"], r["condition"]), "pair_key")
    ids = sorted({q for q, _ in cases})
    require(set(cases) == {(q, c) for q in ids for c in conditions}, "different_pair_keys")
    totals = {c: evaluation.aggregate([cases[q, c] for q in ids], diagnostic=runner.comparison(contract))
              for c in conditions}
    pairs = []
    for a, b in evaluation.contrasts_for(contract) if comparisons is None else comparisons:
        comparison = evaluation.paired_comparison(rows, totals, contract, a, b, protocol)
        pair = {"first": a, "second": b, "planned_questions": len(ids), **comparison}
        pairs.append(pair)
        if "status" in comparison:
            pair.update(matched_pairs=0, cells=None)
            continue
        cells = {key: [] for key in CELLS}
        missing = []
        for qid in ids:
            x, y = cases[qid, a], cases[qid, b]
            if "missing" in (x["status"], y["status"]):
                missing.append(qid)
                continue
            cell = CELLS[2 * int(not x["correct"]) + int(not y["correct"])]
            cells[cell].append(qid)
        counts = {key: len(value) for key, value in cells.items()}
        n = len(ids) - len(missing)
        delta = totals[b]["structured_correct"] - totals[a]["structured_correct"]
        if not missing:
            require(delta == counts["second_only"] - counts["first_only"], "paired_identity_failed")
        pair.update(status="incomplete_intersection" if missing else "complete",
                    matched_pairs=n, missing_pairs=len(missing), missing_ids=missing,
                    cell_ids=cells, cells=counts,
                    ideal_correct=n - counts["both_wrong"], ideal_denominator=n,
                    full_question_difference=evaluation.ratio(delta, len(ids)),
                    full_correct_difference=delta, identity_checked=not missing)
    return totals, pairs


def qwen_action(response, reply, control, condition):
    """A present-day transport parse can locate a proposal, never a historical dispatch."""
    choice = condition in (C, *ADAPTIVE_MODES) and control.get("stage") == "choose_action"
    search = "search_archive" if condition in ADAPTIVE_MODES else "retrieve"
    allowed = control.get("allowed_action")
    saved = (reply or {}).get("normalized_action")
    error = (reply or {}).get("validation_error")
    raw = response.get("text")
    parsed = current = None
    if isinstance(raw, str):
        try:
            parsed = runner.parse_reply(raw)
            if condition in ADAPTIVE_MODES:
                current = parsed.get("type")
            elif choice:
                normalized, kind = runner.normalize_stage_reply(parsed, "choose_action")
                current = normalized["type"] if kind == "action" else kind
        except (ValueError, KeyError, TypeError):
            current = "rejected"
    if reply:
        require(reply.get("stage", control.get("stage")) == control.get("stage")
                and reply.get("allowed_action", allowed) == allowed, "reply_control_mismatch")
        if reply.get("parsed") is not None and parsed is not None:
            require(reply["parsed"] == parsed, "reply_content_mismatch")
    discriminators = [parsed.get(k) for k in ("type", "action")] if parsed else []
    proposed = search in discriminators if parsed else None
    if condition in ADAPTIVE_MODES and saved is not None:
        # Even a rejected object must be exactly the proposal in the bound call.
        require(saved == parsed == reply.get("parsed"), "reply_action_mismatch")
    accepted = None
    if reply and ("normalized_action" in reply or error):
        accepted = bool(saved and saved.get("type") == search and not error)
    if accepted:
        query = saved.get("query")
        require(proposed and isinstance(query, str) and query.strip()
                and parsed.get("query") == query, "reply_action_mismatch")
    inactive = UNKNOWN if condition == C and not control.get("stage") else NA
    description = control.get("action_contract")
    permitted = allowed == "retrieve_or_decide" if allowed else None
    if condition in ADAPTIVE_MODES:
        permitted = search in description
    return {"stage": control.get("stage"), "allowed_action": allowed,
            "allowed": state(permitted) if choice else inactive,
            "description_in_request": state(search in description if description else None)
            if choice else inactive,
            "proposed": state(proposed) if choice else inactive,
            "accepted": state(accepted) if choice else inactive,
            "saved_action": (saved or {}).get("type"), "saved_rejection": error,
            "current_transport_parse": current if choice else NA,
            "source_call_sha256": (reply or {}).get("source_call_sha256")}


def tool_observations(run, folder, recorded, blocks, metadata, crop_hashes):
    """Bind receipts to tool messages and crop bytes inside the recorded request."""
    for message in blocks[2:]:
        if message["role"] != "user":
            continue
        head, *content = message["content"]
        try:
            data = json.loads(head["text"])
        except ValueError:
            continue
        if not isinstance(data, dict) or "tool" not in data:
            continue
        if data["tool"] == "search_archive":
            require(not content, "unexpected_search_content")
            for item in data["candidates"]:
                metadata.setdefault(item["evidence_id"], {**item, "origin": "archive"})
        elif data["tool"] in runner.actions.tools.REGION_ACTIONS:
            crop = data["crop_id"]
            require(re.fullmatch(r"crop-[a-f0-9]{24}", crop)
                    and len(content) == len(data["files"]) == len(data["parents"]) + 1,
                    "different_crop_blocks")
            for n, (block, item) in enumerate(zip(content, data["files"])):
                name = f"{crop}-{n}.png"
                require(block == {"type": "image", "path": str(recorded / name)},
                        "different_crop_path")
                # A resumed request still names the original folder. Bind the local copy.
                crop_hashes[block["path"]] = check_file(
                    folder / name, item["sha256"], run.fingerprints, "different_crop")
        yield digest(data)


def message_hashes(blocks):
    """Hash both the exact control messages and a copy ignoring prior input charges."""
    exact = digest(blocks)
    balances = []
    for message in blocks[2:]:
        if message["role"] != "user":
            continue
        first = message["content"][0]
        if not first.get("text", "").startswith("{"):
            continue
        data = json.loads(first["text"])
        if data.get("stage") == "choose_action":
            balances.append(data["remaining"].pop("input_tokens"))
            first["text"] = json.dumps(data, ensure_ascii=False)
    return exact, digest(blocks), balances[-1]


def comparable_request(run, mode, request, response, exposure, crop_hashes):
    """Keep the serialized paths for audit. Align on verified images in message order."""
    blocks = copy.deepcopy(request["messages"])
    if mode == F:
        text = blocks[0]["content"][0]
        text["text"] = text["text"].removesuffix(run.contract[F]["block"])
    exact, normalized, balance = message_hashes(copy.deepcopy(blocks))
    for message in blocks:
        for block in message["content"]:
            if block["type"] != "image":
                continue
            if "evidence_id" in block:
                photo = exposure["evidence"][block["evidence_id"]]
                require(photo["image_path"] == block["path"], "requested_image_mismatch")
                block["path"] = check_file(block["path"], photo["image_sha256"],
                                           run.fingerprints, "evidence_image_hash_mismatch")
            else:
                require(block["path"] in crop_hashes, "unbound_crop")
                block["path"] = crop_hashes[block["path"]]
    content, aligned, _ = message_hashes(blocks)
    return {"messages_without_examples_sha256": exact,
            "without_input_balances_sha256": normalized,
            "content_without_examples_sha256": content,
            "content_without_input_balances_sha256": aligned,
            "remaining_input_tokens": balance,
            "reply_sha256": digest([response.get("status"), response.get("text")]),
            "request_limits": fields(request, "max_input_tokens", "max_new_tokens", "max_images"),
            "timeout_seconds": request["timeout_seconds"]}


def request_comparison(calls):
    """Stop at the first divergent trajectory, retaining that turn and its incoming balances."""
    arms = [[c for c in calls if c["role"] == "qwen" and c["condition"] == mode]
            for mode in ADAPTIVE_MODES]
    prefix = []
    marginal = None
    for number, (left, right) in enumerate(zip(*arms), 1):
        serialized = (left["messages_without_examples_sha256"]
                      == right["messages_without_examples_sha256"])
        identical = (left["content_without_examples_sha256"]
                     == right["content_without_examples_sha256"])
        limits = left["request_limits"] == right["request_limits"]
        if number == 1:
            require(serialized and identical and limits, "different_initial_adaptive_requests")
        aligned = (left["content_without_input_balances_sha256"]
                   == right["content_without_input_balances_sha256"])
        same_reply = left["reply_sha256"] == right["reply_sha256"]
        balance = right["remaining_input_tokens"] - left["remaining_input_tokens"]
        first, second = left["context"], right["context"]
        delta = None
        if (first["counter"] == second["counter"] != "scripted"
                and None not in (first["context_tokens"], second["context_tokens"])):
            delta = second["context_tokens"] - first["context_tokens"]
        # Full worker inputs yield a marginal count only for exactly matched contexts.
        if (serialized and identical and delta is not None and first["counter"] == "worker"
                and first["truncated"] is False and second["truncated"] is False):
            require(delta >= 0, "inconsistent_matched_context_lengths")
            if number == 1:
                marginal = delta
            second.update(example_tokens=delta, example_token_source="matched_full_inputs")
            second["unavailable"].pop("example_tokens", None)
        prefix.append({"turn": number, "equal_without_examples": identical,
                       "same_serialized_messages": serialized,
                       "equal_except_input_balances": aligned, "same_reply": same_reply,
                       "remaining_input_tokens_delta": balance, "same_limits": limits,
                       "context_tokens_delta": delta})
        if not (aligned and same_reply and limits):
            break
    if marginal is not None:
        for call in arms[1]:
            context = call["context"]
            if context["example_tokens"] is None:
                context.update(example_tokens_estimate=marginal,
                               estimate_source="same_question_first_matched_worker_inputs")
    return {"turns": prefix, "adaptive_requests": len(arms[0]), "f_requests": len(arms[1])}


def trajectory_measures(ledger, measured, calls, status):
    """Describe the selected attempts, independently of this invocation's billing."""
    values, unknown = {}, {}
    missing = status == "missing"
    complete = (len(calls) == len(ledger.get("calls", [])) == len(measured["calls"])
                and ledger.get("qwen_requests") == measured["roles"]["qwen"]["requests"]
                and all("budget" in c for c in calls))

    def record(key, value, reason=None):
        key = "trajectory_" + key
        if missing:
            reason = "missing_result"
        if reason or value is None:
            unknown[key] = reason or "not_recorded"
        values[key] = None if reason else value

    searches = measured["retrieval_calls"]
    verified = (searches == ledger.get("retrieval_rounds")
                == sum(measured["retrieval_status_counts"].values())
                and not ledger.get("pending_retrieval"))
    record("searches", searches, None if verified else "unconfirmed_retrieval_count")
    record("elapsed_seconds", measured["elapsed_seconds"])
    for role, usage in measured["roles"].items():
        rows = [c for c in measured["calls"] if c["role"] == role]
        # Supervisor counters can start at zero or include only earlier attempts.
        unobserved = any(c["usage"].get("unobserved_worker_cost") for c in rows)
        for field in ("requests", *WORKER_CONSUMPTION, "retries", "elapsed_seconds",
                      "cache_hits", "cached_source_input_tokens", "cached_source_output_tokens"):
            reason = None
            if not complete:
                reason = "unconfirmed_call"
            elif unobserved and field in WORKER_CONSUMPTION:
                reason = "unobserved_worker_cost"
            elif usage["missing_measurements"].get(field):
                reason = "missing_worker_measurement"
            elif field.startswith("cached_source_"):
                token = field.removeprefix("cached_source_")
                known = sum(factual.costs.number(c["source_usage"].get(token)) for c in rows)
                if usage["missing_measurements"].get("cache_hits"):
                    reason = "unknown_cache_hits"
                elif known != usage["cache_hits"]:
                    reason = "missing_cached_source_usage"
            record(role + "_" + field, usage[field], reason)
    # A worker cache hit can have zero billable tokens and images. The public
    # presentation and the budget debit are bound to the actual request.
    totals = Counter()
    for call in calls:
        totals.update(call.get("budget", {}))
    totals["presented_images"] = sum(c.get("presented_images", 0) for c in calls)
    for key in ("presented_images", "budget_requests", "budget_images",
                "budget_input_tokens", "budget_output_tokens"):
        if complete and not missing and key in ledger:
            require(ledger[key] == totals[key], "trajectory_ledger_mismatch")
            record(key, totals[key])
        else:
            record(key, None, "unconfirmed_call" if not complete else "not_recorded")
    return values, unknown


def f_measures(trace, score):
    values = fields(trace, "new_searches", "hit_at_k", "verified_delivery",
                    "verified_citation", "avoidable_search")
    values.update(fields(score, "correct", "legitimate_abstention"))
    values.update(trace["trajectory_values"])
    values["new_presented_images"] = (0 if trace["reused"]
                                      else values["trajectory_presented_images"])
    values["completion"] = evaluation.ratio(trace["completion"]["completed"],
                                            trace["completion"]["applicable"])
    for role, usage in trace["costs"]["roles"].items():
        for field in ("requests", *WORKER_CONSUMPTION, "elapsed_seconds"):
            key = role + "_" + field
            # Fresh work shares the verified total. Reuse keeps its own zero charge.
            if field in WORKER_CONSUMPTION and not trace["reused"]:
                values[key] = values["trajectory_" + key]
            elif trace["status"] == "missing" or usage["missing_measurements"].get(field):
                values[key] = None
            else:
                values[key] = usage[field]
    return {k: int(v == YES) if v in (YES, NO) else v for k, v in values.items()}


def paired_f(tables, group, traces, scored, requests):
    """Keep physical buildings equally weighted and retain unknown denominators per endpoint."""
    cases = {(r["question_id"], r["condition"]): r for r in traces}
    by_building = defaultdict(list)
    for qid, calls in requests.items():
        building = cases[qid, ADAPTIVE]["physical_building_id"]
        left, right = [f_measures(cases[qid, m], scored.get((qid, m), {}))
                       for m in ADAPTIVE_MODES]
        delta = {k: right[k] - v if all(isinstance(x, (int, float)) for x in (v, right[k]))
                 else None for k, v in left.items()}
        tables["f_questions"].append({
            "group": group["group"], "question_id": qid, "physical_building_id": building,
            ADAPTIVE: left, F: right, "f_minus_adaptive": delta,
            "trajectory_unavailable": {m: cases[qid, m]["trajectory_unavailable"]
                                       for m in ADAPTIVE_MODES},
            "request_comparison": request_comparison(calls)})
        if building is not None:
            by_building[building].append(delta)
    macro = {}
    for building, rows in by_building.items():
        stats = {}
        for key in rows[0]:
            known = [r[key] for r in rows if r[key] is not None]
            mean = evaluation.ratio(sum(known), len(known))
            stats[key] = {"mean": mean, "paired_questions": len(known)}
            macro.setdefault(key, [])
            if known:
                macro[key].append(mean)
        tables["f_buildings"].append({"group": group["group"], "physical_building_id": building,
                                      "questions": len(rows), "f_minus_adaptive": stats})
    group["f_minus_adaptive"] = {
        key: {"mean": evaluation.ratio(sum(v), len(v)), "paired_buildings": len(v)}
        for key, v in macro.items()}


def model_calls(run, q, mode, folder, ledger, messages, final, reused, exposure):
    """Join by source bytes, checking both the Qwen ordinal and the mixed-role call index."""
    key = {"question_id": q["question_id"], "condition": mode}
    entries = unique(ledger.get("calls", []), lambda e: Path(e["artifact"]).name, "cost_call")
    paths = {p.name: p for p in (folder / "calls").glob("*.json")}
    replies = {}
    for path in sorted(folder.glob("reply-*.json")):
        reply = run.read(path)
        source = Path(reply.get("source_call", "")).name
        if not source or not reply.get("source_call_sha256"):
            run.issues.append({**key, "reason": "unbound_legacy_reply", "path": str(path)})
            continue
        if run.fragment:
            recorded = Path(reply["source_call"])
            if len(recorded.parts) >= 4:
                require(recorded.parts[-4:] == (q["question_id"], mode, "calls", source),
                        "reply_directory_mismatch")
            if source in entries and "sha256" in entries[source]:
                require(entries[source]["sha256"] == reply["source_call_sha256"],
                        "reply_call_hash_mismatch")
        require(source not in replies and source.endswith("-qwen.json"), "duplicate_or_non_qwen_reply")
        replies[source] = (int(path.stem.split("-")[1]), reply)
        if source not in paths:
            run.issues.append({**key, "reason": "missing_reply_source", "path": str(path)})
    names = sorted(set(entries) | set(paths), key=lambda s: int(s.split("-")[0]))
    require(len({int(s.split("-")[0]) for s in names}) == len(names), "duplicate_call_index")
    rows, requests, dispatched, embedded = [], {}, {}, []
    number = 0
    for name in names:
        index = int(name.split("-")[0])
        entry = entries.get(name, {})
        if name.endswith("-qwen.json"):
            number += 1
        pending = D in run.contract and entry.get("pending")
        path = folder / "calls" / name
        if name not in paths:
            run.issues.append({**key, "reason": "missing_call", "call_index": index})
            if not pending:
                continue
            role, request, response = entry["role"], entry["request"], {}
        else:
            call = run.read(path, entry.get("sha256"))
            role, response, request = call["role"], call["response"], call["request"]
        require(role in {"qwen", "jina"} and name.endswith("-" + role + ".json")
                and entry.get("role", role) == role, "call_role_mismatch")
        if pending:
            require((role == "jina" or E in run.contract) and entry["request"] == request,
                    "pending_request_mismatch")
        elif entry:
            require(entry["usage"] == response.get("usage", {}), "call_usage_mismatch")
        row = {**key, "call_index": index, "role": role, "reused": reused,
               "call_sha256": run.fingerprints.files.get(str(path.resolve())),
               "status": response.get("status", UNKNOWN), "cache_hit": response.get("cache_hit"),
               "retries": response.get("usage", {}).get("retries"),
               "attempts": [a.get("status") for a in response.get("usage", {}).get("attempts", [])]}
        if name not in paths:
            row["pending"] = True
        elif F in run.contract and mode in ADAPTIVE_MODES and not pending and entry.get("sha256"):
            require(entry.get("source_usage") == response.get("source_usage"),
                    "call_source_usage_mismatch")
            debit = Counter()
            runner.actions.charge(debit, request, response)
            row["budget"] = dict(debit)
            if role == "qwen":
                row["presented_images"] = runner.actions.image_count(request["messages"])
        if role == "jina":
            rows.append(row)
            embedded.append((index, digest(fields(call, "request", "response")) if name in paths else None))
            continue
        geometry = request.get("geometry", {})
        if runner.comparison(run.contract):
            relative = path.relative_to(run.root).as_posix()
            recorded = run.record.get("artifact_sha256", {}).get(relative)
            if not (recorded or entry.get("sha256") or name in replies or pending):
                run.issues.append({**key, "reason": "unbound_request", "call_index": index})
                continue
            require("www_contract_sha256" in geometry, "missing_request_contract")
        if "www_contract_sha256" in geometry:
            require(geometry["www_contract_sha256"] == digest(run.contract)
                    and geometry["question_id"] == q["question_id"] and geometry["frame"] == q["frame"],
                    "request_contract_mismatch")
        blocks = request["messages"]
        if F in run.contract:
            row["context"] = runner.actions.context_cost(
                mode, request, response, run.contract["synthetic_fixture"])
            require(pending or entry.get("context") == row["context"], "context_cost_mismatch")
        if mode == E:
            runner.template.verify_request(q, run.prepared[q["question_id"]], exposure, blocks)
        initial = json.loads(blocks[1]["content"][0]["text"])
        for k in ("question_id", "question", "task", "task_dates", "building_id", "view_id",
                  "region_id", "knowledge_cutoff", "task_mode"):
            require(initial[k] == q[k], "request_question_mismatch")
        control = json.loads(blocks[-1]["content"][0]["text"])
        if mode in ADAPTIVE_MODES:
            expected = run.contract[mode]["prompt_sha256"]
            paired = run.contract[ADAPTIVE]
            if (paired.get("permission_version") == runner.policy.PERMISSION_VERSION
                    and not paired["permissions"][q["question_id"]]["photos"]):
                runner.template.verify_local_images(
                    q, run.prepared[q["question_id"]], blocks,
                    region_actions=runner.actions.tools.REGION_ACTIONS)
            require(initial.get("timeline") == runner.actions.tools.get_timeline(
                q, run.prepared[q["question_id"]], run.contract["protocol"]), "different_timeline")
        elif mode == C and "agentic_stage_prompts" in run.contract:
            expected = run.contract["agentic_stage_prompts"][control["stage"] + "_sha256"]
        else:
            expected = run.contract.get("prompt_sha256")
        if expected:
            require(digest(blocks[0]["content"][0]["text"]) == expected, "different_system_prompt")
        selected = run.prepared[q["question_id"]].get("selected_observations")
        if run.fragment:
            local = {o["observation_id"]: o["rgb_path"] for o in q["observations"]}
            require(all(local.get(b["evidence_id"]) == b["path"] for b in blocks[1]["content"]
                        if b["type"] == "image"), "different_local_request")
        if selected:
            shown_local = [b["evidence_id"] for b in blocks[1]["content"] if b["type"] == "image"]
            require(shown_local == selected, "different_local_request")
        if messages:
            require(messages[1:len(blocks)] == blocks[1:], "request_history_mismatch")
            if response.get("status") == "ok" and len(messages) > len(blocks):
                following = messages[len(blocks)]
                require(following["role"] == "assistant"
                        and following["content"][0]["text"] == response.get("text"), "response_history_mismatch")
        ordinal, reply = replies.get(name, (None, None))
        if reply:
            require(reply["source_call_sha256"] == row["call_sha256"], "reply_call_hash_mismatch")
            if entries and len(entries) == len(names):
                require(ordinal == number, "reply_ordinal_mismatch")
            if final and reply.get("normalized_final") and not reply.get("validation_error"):
                require(reply["parsed"] == final, "reply_final_mismatch")
        elif response.get("status") == "ok":
            run.issues.append({**key, "reason": "missing_reply", "call_index": index})
        row.update(qwen_number=ordinal or (number if entries else None),
                   **qwen_action(response, reply, control, mode))
        if mode in ADAPTIVE_MODES and row["proposed"] == YES:
            row["search_proposal"] = (reply or {}).get("parsed")
        if run.fragment and (not reply or "www_contract_sha256" not in geometry):
            run.issues.append({**key, "reason": "unbound_fragment_call", "call_index": index})
            continue
        rows.append(row)
        metadata, images = runner.template.request_blocks(blocks)
        if mode in ADAPTIVE_MODES:
            recorded = Path(entry.get("artifact", path)).parent.parent
            crop_hashes = {}
            row["observations"] = list(tool_observations(
                run, folder, recorded, blocks, metadata, crop_hashes))
            if F in run.contract:
                row.update(comparable_request(run, mode, request, response, exposure, crop_hashes))
        if selected:
            local = {o["observation_id"] for o in q["observations"]}
            require(set(images) & local == set(selected), "unplanned_local_photo")
        requests[index] = (metadata, images, response.get("status") == "ok")
        previous = control.get("archive_state", {}).get("searches_performed")
        if row["accepted"] == YES and previous is not None:
            require(previous + 1 not in dispatched, "duplicate_retrieval_round")
            dispatched[previous + 1] = (index, reply["normalized_action"])
    return rows, requests, dispatched, embedded


def search_rounds(run, key, folder, exposure, ledger, dispatched, embedded, reused, measured):
    """Tool records establish execution independently of text or subsequent generation."""
    mode = key["condition"]
    logged = {i: tool for i, tool in enumerate(exposure.get("tools", []), 1)}
    for path in sorted(folder.glob("retrieval-*.json")):
        number = int(path.stem.split("-")[1])
        tool = run.read(path)
        require(tool == logged.get(number, tool), "retrieval_log_mismatch")
        logged[number] = tool
    count = ledger.get("retrieval_rounds")
    if D in run.contract and not reused:
        if count is not None:
            require(count >= max(logged, default=0), "retrieval_count_mismatch")
        count = measured["retrieval_calls"]
        if measured.get("retrieval_blocked") and logged:
            version = run.contract[D]["version"]
            require(set(logged) == {1} and runner.policy.legacy_timeout(version, [logged[1]]),
                    "unexpected_blocked_search")
            logged.clear()
        pending = ledger.get("pending_retrieval")
        if pending:
            number = count if mode in ADAPTIVE_MODES else 1
            if number in logged:
                require(logged[number]["arguments"] == pending, "different_pending_search")
            else:
                logged[number] = {"arguments": pending, "status": UNKNOWN}
                run.issues.append({**key, "reason": "missing_retrieval_log"})
    if count is not None:
        require(count >= max(logged, default=0), "retrieval_count_mismatch")
        if count != len(logged):
            run.issues.append({**key, "reason": "missing_retrieval_log"})
    if mode in (A, ORACLE):
        require(not count and not logged and not embedded, "unexpected_search_without_retrieval")
    if mode in (B, PLUS, D, E) and runner.comparison(run.contract):
        require((not count or count == 1) and set(logged) <= {1}, "unexpected_fixed_round_count")
    rounds, candidates = [], []
    for number, tool in sorted(logged.items()):
        args, result = tool.get("arguments", {}), tool.get("result", {})
        source, action = dispatched.get(number, (None, None))
        if mode in ADAPTIVE_MODES:
            query = args.get("query")
            require(isinstance(query, str) and query.strip()
                    and len(query) <= run.contract["protocol"]["max_query_chars"],
                    "invalid_dispatched_query")
        if action:
            require(fields(action, "query", "observation_id") == fields(args, "query", "observation_id"),
                    "tool_arguments_mismatch")
        indices = []
        for saved in result.get("calls", []):
            hits = [entry for entry in embedded if entry[1] == digest(saved)]
            if hits:
                indices.append(hits[0][0])
                embedded.remove(hits[0])
            else:
                run.issues.append({**key, "reason": "unbound_jina_call", "round": number})
        if D in run.contract and (tool.get("error") or tool.get("status") == UNKNOWN):
            # Failed embeddings have a call ledger but no successful result envelope.
            indices.extend(i for i, _ in embedded)
            embedded.clear()
        ranked = by_evidence(result.get("ranking", []))
        excluded = by_evidence(result.get("excluded", []))
        matches = by_evidence(result.get("matches", []))
        require(not set(excluded) & (set(ranked) | set(matches)), "excluded_search_hit")
        limit = args.get("limit")
        base_rank, base, policy_excluded = {}, {}, {}
        if mode in ADAPTIVE_MODES:
            protocol = run.contract["protocol"]
            remaining = protocol["max_archive_records"] - sum(
                len(r["returned_ids"] or []) for r in rounds)
            require(number <= protocol["max_retrieval_rounds"] and args["observation_id"] is None
                    and limit == min(2, remaining), "different_adaptive_search_budget")
            if result and run.archive:
                raw = {**result, "ranking": result["base_ranking"]}
                expected, _ = runner.actions.tools.search_archive(
                    run.archive, run.questions[key["question_id"]], raw, limit,
                    legacy=runner.actions.legacy(run.contract))
                require(result == expected, "different_adaptive_candidate_list")
                if result.get("calls"):
                    call, = result["calls"]
                    require(call["request"]["texts"] == [args["query"]],
                            "different_adaptive_query")
        elif runner.comparison(run.contract) and (result or D in run.contract):
            prepared = run.prepared[key["question_id"]]
            if prepared:
                require(args["observation_id"] == prepared["selected_observations"][-1],
                        "different_fixed_query_image")
            protocol = run.contract["protocol"]
            require(limit == protocol["max_archive_records"], "different_fixed_limit")
            if mode in (PLUS, D, E):
                question = run.questions[key["question_id"]]
                access = runner.policy.checked_permission(run.contract, question)
                expected = runner.policy.archive_query(
                    question, protocol["max_query_chars"], access)
                require(expected["query"] == args["query"], "policy_query_mismatch")
                if D in run.contract and result.get("calls"):
                    text, image = (call["request"] for call in result["calls"])
                    local = {o["observation_id"]: o["rgb_path"] for o in question["observations"]}
                    require(text["texts"] == [args["query"]]
                            and image["image_paths"] == [local[args["observation_id"]]],
                            "different_search_inputs")
            if mode in (PLUS, D, E) and result:
                raw = result["base_ranking"]
                base = by_evidence(raw)
                base_rank = {name: i for i, name in enumerate(base, 1)}
                policy_excluded = by_evidence(result["policy_excluded"])
                require(not set(base_rank) & set(excluded) and not set(ranked) & set(policy_excluded)
                        and set(base_rank) == set(ranked) | set(policy_excluded)
                        and [r for r in raw if r["evidence_id"] not in policy_excluded] == result["ranking"],
                        "policy_ranking_mismatch")
                require(result["policy"] == expected, "policy_query_mismatch")
                if run.archive:
                    for name in base_rank:
                        reason = controls.policy_exclusion(run.archive.records[name], result["policy"])
                        require(policy_excluded.get(name, {}).get("reason") == reason,
                                "policy_exclusion_mismatch")
        if "ranking" in result and "matches" in result and limit is not None:
            require(list(matches) == list(ranked)[:limit], "ranking_cutoff_mismatch")
        status = "error" if tool.get("error") else result.get("status", tool.get("status"))
        rounds.append({**key, "round": number, "reused": reused,
                       "initiator": "code" if mode in (B, PLUS, D, E) else "agent",
                       "action_call_index": source, "jina_call_indices": indices, "limit": limit,
                       "status": status, "reason": tool.get("error") or result.get("reason"),
                       "delivered": state(bool(matches) if "matches" in result or status == "error" else None),
                       "returned_ids": list(matches)})
        if D in run.contract and status == UNKNOWN:
            rounds[-1]["returned_ids"] = None
        if E in run.contract and status == "error":
            rounds[-1].update(returned_ids=None, delivered=UNKNOWN)
        if runner.comparison(run.contract):
            rounds[-1].update(query=args["query"], query_image_id=args["observation_id"],
                              policy=result.get("policy"))
        rank = {name: i for i, name in enumerate(ranked, 1)}
        for name in sorted(set(ranked) | set(matches) | set(excluded) | set(policy_excluded)):
            reason = excluded.get(name, {}).get("reason")
            if name in ranked and name not in matches and limit is not None and rank[name] > limit:
                reason = "rank_beyond_limit"
            candidates.append({**key, "round": number, "action_call_index": source, "evidence_id": name,
                               "in_archive": YES, "eligible": state(name not in excluded),
                               "rank": rank.get(name), "limit": limit,
                               "ranked": state(name in ranked if "ranking" in result or name in excluded else None),
                               "returned": state(name in matches if "matches" in result else None),
                               "reason": reason, "score": ranked.get(name, {}).get("score")})
            if mode in (PLUS, D, E):
                candidates[-1].update(base_rank=base_rank.get(name),
                                      policy_exclusion=policy_excluded.get(name, {}).get("reason"),
                                      score=base.get(name, {}).get("score"))
    for number, (index, _) in dispatched.items():
        if number not in logged:
            run.issues.append({**key, "reason": "accepted_without_tool_log", "call_index": index})
    return rounds, candidates, count


def availability(run, q):
    """Reuse the frozen eligibility policy only with an actual, complete snapshot."""
    if run.archive is None:
        return {}
    source = Path(runner.archive.__file__)
    if run.contract.get("implementation_sha256", {}).get(source.name) != sha256(source):
        run.issues.append({"question_id": q["question_id"], "reason": "legacy_eligibility_logs_only"})
        return {}
    allowed, excluded = runner.archive.ArchiveSearch.eligible(run.archive, q)
    reasons = by_evidence(excluded)
    dates = ("publication_date",) if runner.comparison(run.contract) else ()
    return {name: {"question_id": q["question_id"], "evidence_id": name,
                   "in_archive": YES, "eligible": state(name in allowed),
                   "reason": reasons.get(name, {}).get("reason"),
                   "knowledge_cutoff": q["knowledge_cutoff"], "record_sha256": digest(record),
                   **fields(record, "building_id", "view_id", "identity_status", "record_type",
                            "observation_date", "available_at", "parent_evidence_id", *dates)}
            for name, record in sorted(run.archive.records.items())}


def evidence_rows(run, key, requests, exposed, names, citations, label, available):
    """Presentation means submitted in this successful request, never proof of attention."""
    qid = key["question_id"]
    q = run.questions[qid]
    local = {r["observation_id"]: r for r in q["observations"]}
    known = set((label or {}).get("supporting_evidence_ids", []))
    archive_ids = set(names) | set(available)
    names = names | set(exposed) | known | set(citations or [])
    for metadata, images, _ in requests.values():
        names.update(metadata)
        names.update(images)
    limit = run.contract["protocol"].get("max_archive_images")
    shown = sum(bool(r.get("image_path")) for r in exposed.values() if r.get("origin") == "archive")
    for name in sorted(names):
        record = exposed.get(name, {})
        original = run.archive.records.get(name) if run.archive else None
        if original and record:
            require(record["record_sha256"] == digest(original)
                    and all(record[k] == v for k, v in original.items()), "archive_record_mismatch")
        is_local = name in local
        if is_local and record:
            obs = local[name]
            require(record["origin"] == "local_photo" and record["date"] == obs["date"]
                    and record["image_sha256"] == obs["rgb_sha256"]
                    and record["support_sha256"] == obs["support_sha256"]
                    and record["geometry"] == obs["geometry"] and record["frame"] == q["frame"]
                    and record["image_path"] == obs["rgb_path"], "exposure_local_mismatch")
        source = original or record
        kind = source.get("record_type")
        path = record.get("image_path")
        image_hash = record.get("image_sha256")
        verified = bool(path and image_hash and Path(path).is_file())
        if verified:
            check_file(path, image_hash, run.fingerprints, "evidence_image_hash_mismatch")
            if E in run.contract and original:
                assets = runner.archive.image_assets(original)
                require(assets and image_hash == assets[0]["sha256"], "different_display_asset")
        omitted = record.get("omitted_image_assets")
        omission = record.get("image_omission_reason")
        if not omission and omitted and not path and limit == shown:
            omission = "archive_image_limit"
        support = YES if name in known else UNKNOWN
        if not is_local and (label or {}).get("known_support_exhaustive"):
            support = state(name in known)
        origin = "local_photo" if is_local else "archive" if name in archive_ids else record.get("origin")
        if record:
            require(record["origin"] == origin, "exposure_origin_mismatch")
        base = {**key, "evidence_id": name,
                "record_type": kind, "shape": record.get("shape", record.get("frame", {}).get("shape")),
                "coordinate_system": record.get("coordinate_system", "observation_native" if path else None),
                "image_sha256": image_hash, "image_bytes_verified": state(verified) if path else NA,
                "omitted_image_assets": omitted, "image_omission_reason": omission, "max_archive_images": limit,
                "in_exposure": state(name in exposed) if exposed else UNKNOWN,
                "in_archive": NA if is_local else available.get(name, {}).get("in_archive", UNKNOWN),
                "eligible": NA if is_local else available.get(name, {}).get("eligible", UNKNOWN),
                "cited": state(name in citations) if citations is not None else UNKNOWN,
                "known_support": support,
                "claim_support": "unreviewed"}
        for index, (metadata, images, ok) in (requests or {None: ({}, {}, False)}).items():
            meta = metadata.get(name, {})
            if name in images and record:
                require(images[name] == path, "requested_image_mismatch")
            if meta and origin:
                require(meta["origin"] == origin, "requested_origin_mismatch")
                if is_local and record:
                    require(meta["date"] == record["date"] and meta["region_id"] == q["region_id"],
                            "requested_photo_mismatch")
            excerpt = meta.get("source_excerpt")
            body = None
            if source and not is_local and excerpt is not None:
                prefix, _ = runner.archive.source_excerpt(source, len(excerpt))
                require(excerpt == prefix, "requested_excerpt_mismatch")
                body = runner.template.has_passage(source, excerpt)
            yield {**base, "origin": origin or meta.get("origin"), "call_index": index,
                   "request_ok": state(ok) if index is not None else UNKNOWN,
                   "metadata": state(name in metadata) if ok else UNKNOWN,
                   "record_sent": state(name in metadata or name in images) if ok else UNKNOWN,
                   "image_block": state(name in images) if index is not None else UNKNOWN,
                   "image": state(name in images) if ok and (name not in images or verified) else UNKNOWN,
                   "source_excerpt": NA if is_local else state(bool(excerpt)) if ok else UNKNOWN,
                   "document_text": (NA if is_local or kind in {"image", "image_in_document"}
                                     else state(body if meta else False) if ok and kind == "document" else UNKNOWN),
                   "photo_title": (state(bool(excerpt and source.get("title"))) if ok else UNKNOWN)
                   if kind in {"image", "image_in_document"} else NA}


def any_stage(values, complete):
    if YES in values:
        return YES
    if not complete or UNKNOWN in values:
        return UNKNOWN
    return NA if values and all(value == NA for value in values) else NO


def adaptive_rounds(case, rounds, count, calls):
    """An observed hit survives a later failure. Only a complete sequence proves a miss."""
    outcomes = [row["status"] for row in rounds]
    complete = (count == len(rounds) and all(
        row["round"] == i and row["status"] in ("ok", "no_matches")
        and row["returned_ids"] is not None for i, row in enumerate(rounds, 1)))
    case["round_outcomes"] = outcomes
    case["retrieval_complete"] = state(complete) if case["started"] == YES else NA
    case["first_known_round"] = case["first_known_rank_in_round"] = None
    dispatched = {row["action_call_index"] for row in rounds}
    for call in calls:
        if call.get("proposed") == YES:
            if call["call_index"] in dispatched:
                call["search_dispatched"] = YES
            else:
                call["search_dispatched"] = NO if call["accepted"] == NO or complete else UNKNOWN


def support_path(run, case, label, available, rounds, hits, evidence, requests, citations):
    """Join reviewed support with logged top K and successful requests, in that order."""
    mode = case["condition"]
    oracle = mode == ORACLE
    case.update(known_eligible_supports=None, first_known_rank=None,
                hit_at_k=NA if oracle else UNKNOWN, verified_delivery=UNKNOWN,
                support_cited=UNKNOWN, verified_supports=None)
    if not oracle:
        for hit in hits:
            hit["known_support"] = UNKNOWN
        case["k"] = run.contract["protocol"]["max_archive_records"]
        case["returned_ids"] = rounds[0]["returned_ids"] if rounds and rounds[0]["status"] in (
            "ok", "no_matches") else None
    # Check the public presentation even if this question has no relevance labels.
    if mode in ADAPTIVE_MODES:
        if any(r["returned_ids"] is not None for r in rounds):
            case["returned_ids"] = [k for r in rounds for k in (r["returned_ids"] or [])]
        if run.archive:
            for metadata, images, ok in requests.values():
                if ok:
                    sent = (set(metadata) | set(images)) & run.archive.records.keys()
                    require(sent <= set(case["returned_ids"] or []), "unreturned_source")
    elif D in run.contract and run.archive is not None:
        expected = [] if case["started"] == NO else case["returned_ids"]
        check_presentation(requests, run.archive.records, expected)
    if not label or run.archive is None or not available:
        return
    records = run.archive.records
    # Only the actual display asset establishes a copy. Document text and
    # photographs on other pages of the same document are distinct evidence.
    groups = {name: controls.photo_hash(records[name]) or "record:" + name
              for name, row in available.items() if row["eligible"] == YES}
    reviewed = set(label["supporting_evidence_ids"])
    known = {groups[k] for k in reviewed if k in groups}
    supported = {k for k in groups if groups[k] in known}
    case["known_eligible_supports"] = len(known)
    case["known_support_ids"] = sorted(supported)
    if oracle:
        case["control_source_id"] = run.selection[case["question_id"]]["evidence_id"]
    for row in hits + evidence:
        name = row["evidence_id"]
        if name in groups:
            row["source_group"] = groups[name]
            row["known_support"] = (YES if name in supported else
                                    NO if label.get("known_support_exhaustive") else UNKNOWN)
    if not oracle and case["returned_ids"] is not None:
        returned = case["returned_ids"]
        unique_groups = {groups[name] for name in returned}
        case["unique_returned"] = len(unique_groups)
        if known:
            if mode in ADAPTIVE_MODES:
                for row in rounds:
                    for rank, name in enumerate(row["returned_ids"] or [], 1):
                        if name in supported and case["first_known_round"] is None:
                            case.update(first_known_round=row["round"],
                                        first_known_rank_in_round=rank,
                                        first_known_rank=returned.index(name) + 1)
            else:
                case["first_known_rank"] = min((r["rank"] for r in hits
                                                if r["evidence_id"] in supported and r["rank"]),
                                               default=None)
            case["retrieved_supports"] = len(unique_groups & known)
            if unique_groups & known or case.get("retrieval_complete", YES) == YES:
                case["hit_at_k"] = state(bool(unique_groups & known))
    if oracle:
        expected = [] if case["control_unavailable"] else [case["control_source_id"]]
        check_presentation(requests, records, expected)
    elif D not in run.contract:
        check_presentation(requests, records, case["returned_ids"])
    if not known or case["control_unavailable"]:
        case["verified_delivery"] = NA
        return
    if citations is not None:
        case["support_cited"] = state(bool(set(citations) & supported))
    delivered, checks = set(), []
    for row in evidence:
        name = row["evidence_id"]
        if name not in supported:
            continue
        record = records[name]
        content = UNKNOWN
        if row["request_ok"] == YES:
            if record["record_type"] in controls.PHOTOS:
                content = row["image"]
                if content == YES:
                    require(row["image_sha256"] == controls.photo_hash(record),
                            "wrong_archive_image")
            else:
                metadata = requests[row["call_index"]][0].get(name, {})
                span = controls.text_span(label, record)
                content = state(controls.contains_span(record, metadata.get("source_excerpt"), span))
        row["required_content"] = content
        checks.append(content)
        if content == YES:
            delivered.add(groups[name])
    complete = (case["calls_complete"] and all(ok for _, _, ok in requests.values())
                and case.get("retrieval_complete") != NO)
    case["verified_delivery"] = any_stage(checks, complete)
    if delivered or case["verified_delivery"] == NO:
        case["verified_supports"] = len(delivered)


def check_presentation(requests, records, expected_ids):
    if expected_ids is None:
        return
    for metadata, images, ok in requests.values():
        if ok:
            require([k for k in metadata if k in records] == expected_ids
                    and set(images).intersection(records) <= set(expected_ids),
                    "unexpected_archive_presentation")


def support_summary(traces, scored):
    eligible = [r for r in traces if r["known_eligible_supports"]]
    measured = [r for r in traces if r["hit_at_k"] in (YES, NO)
                and r.get("retrieval_complete", YES) == YES]
    delivered = [r for r in traces if r["verified_delivery"] == YES]
    unavailable = Counter(r["control_unavailable"] for r in traces if r["control_unavailable"])
    result = {"planned_questions": len(traces), "known_eligible_questions": len(eligible),
              "known_eligible_supports": sum(r["known_eligible_supports"] for r in eligible),
              "unknown_eligibility": sum(r["known_eligible_supports"] is None for r in traces),
              "verified_deliveries": len(delivered),
              "delivery_unknown": sum(r["verified_delivery"] == UNKNOWN for r in traces),
              "unavailable_controls": sum(unavailable.values()), "unavailable_reasons": dict(unavailable)}
    for key in ("hit_at_k", "verified_delivery"):
        if key == "hit_at_k" and traces[0]["condition"] == ORACLE:
            continue
        by_building = defaultdict(list)
        for row in (measured if key == "hit_at_k" else traces):
            if row[key] in (YES, NO) and row["physical_building_id"] is not None:
                by_building[row["physical_building_id"]].append(row[key] == YES)
        rates = [sum(v) / len(v) for v in by_building.values()]
        result["building_macro_" + key] = evaluation.ratio(sum(rates), len(rates))
        result[key + "_buildings"] = len(rates)
        result[key + "_denominator"] = sum(map(len, by_building.values()))
    if "verified_citation" in traces[0]:
        result.update(verified_citation=dict(Counter(r["verified_citation"] for r in traces)),
                      completion={k: sum(r["completion"][k] for r in traces)
                                  for k in ("completed", "applicable")},
                      budget_failures=sum(bool(r["budget_failure"]) for r in traces))
    if traces[0]["condition"] != ORACLE:
        n = sum(r["hit_at_k"] == YES for r in measured)
        result.update(k=traces[0]["k"], hit_questions=n, hit_at_k=evaluation.ratio(n, len(measured)))
    if traces[0]["condition"] in ADAPTIVE_MODES:
        result.update(hit_at_k_denominator=len(measured),
                      end_to_end_verified_delivery=evaluation.ratio(len(delivered), len(eligible)),
                      end_to_end_verified_delivery_denominator=len(eligible))
    if scored:
        rows = [scored[r["question_id"], r["condition"]] for r in delivered]
        result["given_verified_delivery"] = fields(
            evaluation.aggregate(rows, diagnostic=True), "questions", "structured_correct",
            "structured_accuracy", "independent_buildings", "building_macro_accuracy", "outcome_counts")
    return result


def policy_trace(run, case, q, exposure, rounds, calls, saved):
    """Keep code intent, physical dispatch, retrieval and successful presentation distinct."""
    mode, qid = case["condition"], q["question_id"]
    decision = exposure.get("search_decision")
    if mode in ADAPTIVE_MODES:
        decision = {"initiator": "model", "action": "search" if rounds else "local",
                    "reason": "model_choice", "budget_blocked": False}
    elif decision is not None:
        expected = runner.search_choice(run.contract, mode, q, run.prepared[qid])
        require(decision == expected, "different_search_decision")
        if expected["action"] != "search" or expected["budget_blocked"]:
            require(not rounds and not any(c["role"] == "jina" for c in calls)
                    and case["started"] != YES, "unexpected_search_dispatch")
    elif saved:
        run.issues.append({"question_id": qid, "condition": mode, "reason": "missing_search_decision"})
    dispatched = case["started"]
    needed = case["search_needed"]
    outcome = UNKNOWN
    blocked = case["costs"].get("retrieval_blocked")
    if decision and decision["budget_blocked"]:
        blocked = "archive_record_limit"
    if blocked:
        require(dispatched == NO and not rounds and not any(c["role"] == "jina" for c in calls),
                "unexpected_search_dispatch")
        outcome = "budget_blocked"
        case["search_block_reason"] = blocked
    elif mode in ADAPTIVE_MODES and dispatched == YES:
        outcomes = case["round_outcomes"]
        if "error" in outcomes:
            outcome = "error"
        elif case["retrieval_complete"] == YES:
            outcome = "ok" if "ok" in outcomes else "no_matches"
    elif rounds:
        outcome = rounds[0]["status"]
    elif dispatched == NO and decision and decision["action"] in ("local", "abstain"):
        outcome = "local_only"
    case.update(task=q["task"], search_decision=decision, search_dispatched=dispatched,
                search_outcome=outcome, answer_decision=saved.get("decision"), error=saved.get("error"),
                citations=(saved.get("answer") or {}).get("citations"),
                truncated_ids=[name for name, row in exposure.get("evidence", {}).items()
                               if row.get("text_selection", {}).get("truncated")],
                missed_required_search=UNKNOWN, avoidable_search=UNKNOWN)
    if needed != UNKNOWN and dispatched != UNKNOWN:
        case["missed_required_search"] = state(dispatched == NO) if needed == YES else NA
        case["avoidable_search"] = state(dispatched == YES) if needed == NO else NA
    if dispatched == NO:
        case["hit_at_k"] = NA
    confirmed = mode in ADAPTIVE_MODES and case["verified_delivery"] == YES
    if outcome in ("error", UNKNOWN) and not confirmed:
        case["verified_delivery"] = UNKNOWN


def template_trace(case, exposure, calls, requests, evidence, prepared, rounds, nodes):
    """Replay only public decisions and measured calls. Missing delivery is not a negative."""
    key = fields(case, "question_id", "condition", "reused")
    mode = case["condition"]
    decision = case["search_decision"]
    check = exposure.get("evidence_check")
    selected = prepared.get("selected_observations")
    records = exposure.get("evidence", {})
    planned = list(records) if records else None
    steps = []

    def step(node, inputs, action, result, ids, reason, indices=(), *, complete=True):
        steps.append({**key, "node": node, "predicate": nodes[node],
                      "input_ids": inputs, "action": action, "result": result, "evidence_ids": ids,
                      "reason": reason, "call_indices": list(indices), "complete": complete})

    def delivered(field):
        if not any(ok for _, _, ok in requests.values()):
            return None
        rows = [r for r in evidence if r["request_ok"] == YES]
        if any(r[field] == UNKNOWN and r["record_sent"] == YES for r in rows):
            return None
        return sorted({r["evidence_id"] for r in rows if r[field] == YES})

    attempted = sorted({name for meta, images, _ in requests.values() for name in set(meta) | set(images)})
    executed = delivered("record_sent")
    pixels, passages = delivered("image"), delivered("document_text")
    titles = delivered("photo_title")
    content = None if pixels is None or passages is None else sorted(set(pixels + passages))
    case.update(planned_ids=planned, attempted_ids=attempted if requests or case["calls_complete"] else None,
                executed_ids=executed, delivered_image_ids=pixels, delivered_passage_ids=passages,
                delivered_title_ids=titles, cited_ids=case["citations"], evidence_check=check,
                final_action=UNKNOWN, steps=steps)
    # Legacy delivered counts matched tool records. D/E can verify archive payloads too.
    case["matched"] = case["delivered"]
    for search in rounds:
        search["matched"] = search["delivered"]
        returned = search["returned_ids"]
        payload = None if returned is None or content is None else sorted(set(returned) & set(content))
        search["delivered_ids"] = payload
        search["delivered"] = case["delivered"] = state(payload)
    route = decision["action"] if decision else UNKNOWN
    step("route", selected, "apply_d", route, selected, decision["reason"] if decision else UNKNOWN,
         complete=bool(decision))
    if decision and decision["intent"] == "search":
        outcome = case["search_outcome"]
        reason = case.get("search_block_reason") or outcome
        step("search", selected[-1:] if selected else None, route, outcome, case["returned_ids"],
             reason, [r["call_index"] for r in calls if r["role"] == "jina"],
             complete=outcome in ("ok", "no_matches", "budget_blocked"))
        if outcome in (UNKNOWN, "error") or reason == "time_budget_exhausted":
            return
    if not decision:
        return
    step("context", (selected or []) + (case["returned_ids"] or []), "select_blocks",
         "selected" if planned else UNKNOWN, planned, "check" if mode == E else "generate",
         complete=bool(planned))
    if mode == E:
        step("check", planned, check["requirement"] if check else UNKNOWN,
             check["action"] if check else UNKNOWN, check["usable_ids"] if check else None,
             check["reason"] if check else UNKNOWN, complete=bool(check))
        if not check:
            return
        case["final_action"] = check["action"]
    else:
        case["final_action"] = "abstain_only" if route == "abstain" else "allow_answer"
    qwen = [r for r in calls if r["role"] == "qwen"]
    indices = [r["call_index"] for r in qwen]
    confirmed = [i for i, (_, _, ok) in requests.items() if ok]
    result = qwen[-1]["status"] if qwen else UNKNOWN
    step("generate", planned, case["final_action"], result, case["attempted_ids"],
         "verify_request" if confirmed else case["error"] or result, indices, complete=result == "ok")
    if not indices:
        return
    step("delivery", attempted, "verify_blocks", "verified" if content is not None else UNKNOWN,
         content, "validate_reply" if confirmed else result, indices, complete=content is not None)
    if confirmed:
        valid = case["status"] in ("completed", "abstained")
        step("validate", executed, "validate_answer", case["answer_decision"] or case["status"],
             case["citations"], case["error"] or case["status"], confirmed, complete=valid)


def adaptive_trace(case, exposure, calls, requests, evidence, rounds):
    """A tool result counts only when a subsequent successful request contains it."""
    steps = exposure.get("adaptive_steps", [])
    by_call = {c["call_index"]: c for c in calls if c["role"] == "qwen"}
    ok = {index for index, (_, _, success) in requests.items() if success}
    archive = [row for row in evidence if row["origin"] == "archive"]
    photos = {r["evidence_id"] for r in archive if r["image"] == YES}
    passages = {r["evidence_id"] for r in archive if r["document_text"] == YES}
    case.update(steps=[], final_action=UNKNOWN, delivered_image_ids=sorted(photos),
                delivered_passage_ids=sorted(passages), cited_ids=case["citations"],
                matched=case["delivered"], evidence_check=exposure.get("evidence_check"))
    for search in rounds:
        ids = set(search["returned_ids"] or [])
        search.update(matched=search["delivered"], delivered_ids=sorted(ids & (photos | passages)))
        search["delivered"] = any_stage(
            [state(bool(search["delivered_ids"]))],
            search["returned_ids"] is not None and case["calls_complete"] and ok == set(requests))
    case["delivered"] = any_stage([r["delivered"] for r in rounds], case["calls_complete"])
    key = fields(case, "question_id", "condition", "reused")

    def add(name, complete, **details):
        case["steps"].append({**key, "node": name, "complete": bool(complete), **details})

    add("get_timeline", ok, call_indices=sorted(ok))
    finished = False
    for step in steps:
        source = step["call_index"]
        call = by_call.get(source, {})
        if call.get("call_sha256"):
            require(step.get("call_sha256") == call["call_sha256"], "different_adaptive_step")
        if step["validation"] == "rejected":
            continue
        action = step.get("action")
        if step["dispatched"]:
            result = step.get("result", {})
            confirmed = [n for n in sorted(ok) if n > source
                         and digest(result) in by_call[n]["observations"]]
            selected = result.get("source_id")
            delivered = (step["validation"] == "accepted" and source in ok and confirmed
                         and (not selected or result.get("status") == "omitted"
                              or selected in photos | passages))
            add(action, delivered, **step, delivery_calls=confirmed)
        elif action in ("answer", "abstain"):
            finished = (source in ok and step["validation"] == "accepted"
                        and case["status"] in ("completed", "abstained"))
            case["final_action"] = action
    add("validate", finished, evidence_ids=case["citations"])


def branch_counts(rows):
    counts = {}
    for action in sorted({r["final_action"] for r in rows}):
        subset = [r for r in rows if r["final_action"] == action]
        counts[action] = {"questions": len(subset)}
        for field in ("required_steps", "completed_steps"):
            counts[action][field] = dict(Counter(node for r in subset for node in r[field]))
    return counts


def policy_summary(rows, scored):
    """One decision per question. A dispatched empty or failed round is still a search."""
    counts = Counter(r["search_needed"] for r in rows)
    result = {"questions": len(rows), "labelled": counts[YES] + counts[NO],
              "need_unknown": counts[UNKNOWN], "needed": counts[YES], "unneeded": counts[NO],
              "dispatched": sum(r["search_dispatched"] == YES for r in rows),
              "dispatch_unknown": sum(r["search_dispatched"] == UNKNOWN for r in rows),
              "outcomes": dict(Counter(r["search_outcome"] for r in rows)),
              "reasons": dict(Counter((r["search_decision"] or {}).get("reason", UNKNOWN) for r in rows))}
    if rows[0]["condition"] in ADAPTIVE_MODES:
        result.update(round_outcomes=dict(Counter(s for r in rows for s in r["round_outcomes"])),
                      completed_retrievals=sum(r["retrieval_complete"] == YES for r in rows),
                      completed_retrievals_denominator=result["dispatched"])
    if "verified_citation" in rows[0]:
        unneeded = [r for r in rows if r["search_needed"] == NO and r["new_searches"] is not None]
        result.update(avoidable_new_search_calls=sum(r["new_searches"] for r in unneeded),
                      avoidable_new_search_questions=len(unneeded))
    for field in ("missed_required_search", "avoidable_search"):
        values = [r[field] for r in rows if r[field] in (YES, NO)]
        result[field] = values.count(YES) if values else UNKNOWN
        result[field + "_denominator"] = len(values)
    if scored:
        metrics = evaluation.aggregate([scored[r["question_id"], r["condition"]] for r in rows],
                                       diagnostic=True)
        result.update(fields(metrics, "structured_correct", "structured_accuracy",
                             "building_macro_accuracy", "independent_buildings"))
    return result


def trace_case(run, q, mode, label, available):
    qid = q["question_id"]
    key = {"question_id": qid, "condition": mode}
    folder = run.root / "questions" / qid / mode
    saved = run.results.get((qid, mode), {})
    status = saved.get("status", "missing")

    def optional(name, default):
        path = folder / name
        if path.is_file():
            return run.read(path)
        if saved:
            run.issues.append({**key, "reason": "missing_" + name})
        return default

    exposure = optional("exposure.json", {})
    messages = optional("messages.json", [])
    costs = optional("costs.json", saved.get("costs", {}))
    if (folder / "final_raw.json").is_file() or status in {"completed", "abstained"}:
        final = optional("final_raw.json", None)
    else:
        final = None
    reused = bool(saved.get("resumed_from") or costs.get("resumed_from"))
    if saved.get("costs") and costs:
        require(all(costs.get(k) == v for k, v in saved["costs"].items()), "result_cost_mismatch")
    if reused:
        prior = saved.get("resumed_from") or costs["resumed_from"]
        require(costs.get("resumed_from", prior) == prior, "different_resume_source")
        ledger = saved.get("source_costs", costs.get("source_costs", {}))
        require(costs.get("source_costs", ledger) == ledger, "different_resume_costs")
        if Path(prior["path"]).is_file():
            check_file(prior["path"], prior["sha256"], run.fingerprints, "resume_hash_mismatch")
            if F in run.contract:
                original = qa.read_bound(prior["path"], run.fingerprints, prior["sha256"])
                require(fields(original, *key) == key
                        and original.get("source_costs", original["costs"]) == ledger,
                        "different_trajectory_source")
        else:
            run.issues.append({**key, "reason": "resume_source_unavailable"})
    else:
        ledger = costs
    if ADAPTIVE in run.contract:
        runner.policy.verify_access(run.contract, q, exposure, ledger)
    measured = factual.costs.case_costs(saved or {"status": status}, folder, run.read,
                                       policy_version=run.contract.get(D, {}).get("version"))
    for issue in measured["issues"]:
        run.issues.append({**key, "reason": "cost_issue", "detail": issue})
    calls, requests, actions, embedded = model_calls(
        run, q, mode, folder, ledger, messages, final, reused, exposure)
    rounds, hits, count = search_rounds(
        run, key, folder, exposure, ledger, actions, embedded, reused, measured)
    if ADAPTIVE in run.contract:
        access = runner.policy.checked_permission(run.contract, q)
        if access is not None and not access["archive"]:
            require(not rounds and not any(
                c["role"] == "jina" or c.get("allowed") == YES for c in calls),
                "unexpected_search_dispatch")
    for hit in hits:
        if available:
            require(available[hit["evidence_id"]]["eligible"] == hit["eligible"],
                    "search_eligibility_mismatch")
    if run.fragment:
        # A Jina payload has no question or contract of its own. Require a
        # bound Qwen request in this case and a match in the saved tool log.
        linked = {i for r in rounds for i in r["jina_call_indices"]} if requests else set()
        kept = [c for c in calls if c["role"] == "qwen" or c["call_index"] in linked]
        if len(kept) != len(calls):
            run.issues.append({**key, "reason": "unbound_fragment_jina"})
            calls = kept
        if not requests:
            rounds, hits, count = [], [], None
    answer = saved.get("answer") or {}
    if status == "abstained" and runner.actions.shared_abstention(run.contract):
        # Inference-only traces have no score row to trigger matched_case.
        check = exposure["evidence_check"]
        require(answer["decision"] in runner.template.ABSTAIN and isinstance(check, dict),
                "invalid_paired_abstention")
        runner.template.validate_abstention(answer, check)
        if final is not None:
            raw = runner.normalize_final(final)
            keys = ("decision", "limitations", "date_interval", "observation_ids", "citations")
            require(fields(raw, *keys) == fields(answer, *keys), "abstention_reply_mismatch")
    citations = answer.get("citations")
    # Keep the independent search-need judgment. An unbound ID cannot label
    # even an exact duplicate, a cited item or an exhaustive negative.
    support_label = label
    if "diagnostic" in run.contract and label and run.selection[qid] is None:
        support_label = None
    if D in run.contract and label and (label.get("archival_status") != "verified_useful"
                                       or not controls.reviewed_corpus(label)):
        support_label = None
    evidence = list(evidence_rows(run, key, requests, exposure.get("evidence", {}),
                                  {name for r in rounds for name in (r["returned_ids"] or [])},
                                  citations, support_label, available))
    qwen = [c for c in calls if c["role"] == "qwen"]
    unavailable = saved.get("control_unavailable")
    complete = (bool(qwen) and len(qwen) == ledger.get("qwen_requests")
                and not any(c.get("pending") for c in qwen))
    if unavailable:
        require(mode == ORACLE and status == "missing" and not calls
                and ledger.get("qwen_requests") == 0, "invalid_unavailable_control")
        complete = True
    if D in run.contract and status == "error" and ledger.get("qwen_requests") == 0 and not qwen:
        # A recorded pre-generation failure is not a missing answer request.
        complete = not any(c.get("pending") for c in calls)
    if not complete:
        run.issues.append({**key, "reason": "incomplete_qwen_trace"})
    stages = dict.fromkeys(STEPS, NA)
    if mode in (C, *ADAPTIVE_MODES):
        for step in STEPS[:3]:
            stages[step] = any_stage([c[step] for c in qwen], complete)
    if mode not in (A, ORACLE):
        stages["started"] = YES if rounds else state(count)
        stages["delivered"] = any_stage([r["delivered"] for r in rounds], count == len(rounds))
    archived = [e for e in evidence if e["origin"] == "archive"]

    def archive_stage(field):
        if mode == A:
            return NA
        # A failed request cannot confirm either presence or absence.
        covered = complete and all(ok for _, _, ok in requests.values())
        return any_stage([e[field] for e in archived], covered)

    case = {**key, "status": status, "reused": reused, "qwen_calls_logged": len(qwen),
            "calls_complete": complete, "search_configured": NA if mode in (A, ORACLE) else state(
                bool(run.contract.get("archive_index_sha256"))),
            "search_policy": {A: NA, B: "before_generation", C: "model_choice",
                              PLUS: "fixed_public_policy", ORACLE: "provided_source",
                              D: "code", E: "code", ADAPTIVE: "model_choice",
                              F: "model_choice"}[mode],
            **stages, "new_searches": 0 if reused else count if count is not None else len(rounds) or None,
            "original_searches": count if reused else None, "retrieval_logs": len(rounds),
            "resumed_from": saved.get("resumed_from") or costs.get("resumed_from"),
            "presentation": any_stage([e["record_sent"] for e in evidence], complete),
            "archive_presentation": archive_stage("record_sent"),
            "archive_image_presentation": archive_stage("image"),
            "costs": measured}
    if runner.comparison(run.contract):
        case["search_needed"] = state((label or {}).get("search_needed"))
        if mode in ADAPTIVE_MODES:
            adaptive_rounds(case, rounds, count, calls)
        if mode in ADAPTIVE_MODES or F in run.contract:
            case["invalid_replies"] = ledger.get("invalid_replies")
            measured["invalid_replies"] = 0 if reused else case["invalid_replies"]
        case["control_unavailable"] = unavailable
        case["physical_building_id"] = run.identities.physical(q["building_id"]) if run.identities else None
        support_path(run, case, support_label, available, rounds, hits, evidence, requests, citations)
    if D in run.contract:
        case["archive_text_presentation"] = archive_stage("document_text")
        case["archive_title_presentation"] = archive_stage("photo_title")
        policy_trace(run, case, q, exposure, rounds, calls, saved)
    if E in run.contract:
        if mode in ADAPTIVE_MODES:
            adaptive_trace(case, exposure, calls, requests, evidence, rounds)
        else:
            template_trace(case, exposure, calls, requests, evidence, run.prepared[qid], rounds,
                           run.contract[E]["nodes"])
        case["required_steps"] = [s["node"] for s in case["steps"]]
        case["completed_steps"] = [s["node"] for s in case["steps"] if s["complete"]]
        if ADAPTIVE in run.contract:
            case["completion"] = {"completed": len(case["completed_steps"]),
                                  "applicable": len(case["required_steps"])}
    if F in run.contract:
        if mode in ADAPTIVE_MODES:
            trajectory = measured
            if reused:
                trajectory = factual.costs.case_costs(
                    saved, folder, run.read, policy_version=run.contract[D]["version"],
                    trajectory=True)
            case["trajectory_values"], case["trajectory_unavailable"] = trajectory_measures(
                ledger, trajectory, calls, status)
        case["verified_citation"] = UNKNOWN
        if case["verified_delivery"] in (YES, NO) and citations is not None:
            case["verified_citation"] = state(any(
                r.get("required_content") == YES and r["evidence_id"] in citations
                for r in evidence))
        error = saved.get("error") or ""
        exhausted = re.search(r"budget|invalid_reply_limit|max_input_tokens|deadline", error)
        case["budget_failure"] = error if exhausted else None
    return case, calls, rounds, hits, evidence


def trace_summary(cases, mode):
    subset = [r for r in cases if r["condition"] == mode]
    if not subset:
        return {"status": "not_planned_in_this_execution"}
    totals = factual.costs.aggregate(subset, [mode])[mode]
    # Only measured fields and counters with a closed vocabulary go to stdout.
    roles = {}
    for role, values in totals["roles"].items():
        roles[role] = {"requests": values["requests"], "incomplete_requests": values["incomplete_requests"]}
        for k in factual.costs.FIELDS:
            missing = values["missing_measurements"][k]
            roles[role][k] = values[k] if missing < values["requests"] else None
            roles[role][k + "_missing_requests"] = missing
    return {"questions": len(subset), "reused": totals["reused_result_rows"],
            "missing_results": totals["status_counts"].get("missing", 0),
            "technical_errors": sum(totals["status_counts"].get(s, 0) for s in ("error", "failed")),
            "new_searches_observed": sum(r["new_searches"] or 0 for r in subset),
            "search_count_unknown": sum(r["new_searches"] is None for r in subset),
            "original_searches_observed": sum(r["original_searches"] or 0 for r in subset),
            "elapsed_seconds_observed": (totals["elapsed_seconds_observed"]
                                         if totals["elapsed_seconds_missing_rows"] < len(subset) else None),
            "elapsed_seconds_missing_rows": totals["elapsed_seconds_missing_rows"],
            "incomplete_cost_rows": totals["incomplete_rows"], "roles": roles,
            "stages": {s: {k: sum(r[s] == k for r in subset) for k in (YES, NO, UNKNOWN, NA)}
                       for s in STEPS}}


def describe_error(issues, exc, **context):
    missing = isinstance(exc, FileNotFoundError)
    if isinstance(exc, (Conflict, Missing)):
        reason = str(exc)
    elif missing:
        reason = "missing_input"
    elif str(exc).startswith("Duplicate/unknown saved"):
        reason = "duplicate_or_unknown_result"
    else:
        reason = "invalid_saved_input"
    issues.append({**context, "reason": reason, "detail": str(exc)})
    return "insufficient_artifacts" if missing else "incompatible"


def analyze(run, plan_path, report_path, launch, tables):
    contract = run.contract
    source = contract.get("identity_source")
    identities = runner.archive.identity.Identities
    try:
        run.identities = (identities(source["path"], run.fingerprints, source["sha256"])
                          if source else identities())
    except FileNotFoundError:
        run.identities = None
        run.issues.append({"reason": "frozen_identity_unavailable"})
    run.archive = frozen_archive(run, run.links)
    run.prepared = {qid: preparation(run, q) for qid, q in sorted(run.questions.items())}
    scored, labels, plan, members = {}, {}, {}, {}
    quality = "insufficient_artifacts"
    for name, path in (("plan", plan_path), ("metrics", report_path)):
        if path is None or not path.is_file():
            run.issues.append({"scope": "quality", "reason": "missing_" + name})
    if plan_path and plan_path.is_file():
        try:
            frozen = checked_plan(run, plan_path, launch)
            plan, members = frozen.plan, frozen.members
            if runner.comparison(contract):
                labels = frozen.labels
            if report_path and report_path.is_file():
                scored = checked_quality(run, frozen, report_path)
                labels = frozen.labels
                quality = "available"
        except INPUT_ERRORS as exc:
            quality = describe_error(run.issues, exc, scope="quality")

    if run.fragment and report_path and report_path.is_file():
        # Surviving score digests can contradict the trace, never certify a terminal run.
        try:
            report, _ = private_document(report_path, "www_metrics", "www_offline_metrics", run)
            check_links(report["input_sha256"], run.fingerprints, run.issues, "score")
        except Missing as exc:
            describe_error(run.issues, exc, scope="quality")

    versions = defaultdict(list)
    for qid, q in sorted(run.questions.items()):
        member = members.get(qid, {})
        version = (member.get("cohort", UNKNOWN), q["split"], q["task_mode"], q["knowledge_cutoff"])
        versions[version].append(qid)
    groups = []
    incompatible_trace = False
    for group, (version, ids) in enumerate(sorted(versions.items()), 1):
        cohort, split, task_mode, cutoff = version
        group_summary = {"group": group, "questions": len(ids)}
        groups.append(group_summary)
        tables["groups"].append({**group_summary, "cohort": cohort, "split": split,
                                 "task_mode": task_mode, "knowledge_cutoff": cutoff})
        traces = []
        requests = {qid: [] for qid in ids}
        for qid in ids:
            q = run.questions[qid]
            available = availability(run, q) if run.identities else {}
            tables["availability"].extend(available.values())
            prepared = run.prepared[qid]
            context = fields(q, "task", "building_id", "view_id", "region_id", "split", "task_mode",
                             "task_dates", "knowledge_cutoff", "frame", "observations")
            context.update(fields(prepared, "selected_observations", "omitted_observations",
                                  "compared_observations", "common_support_sha256"))
            building = q["building_id"]
            context.update(group=group, question_id=qid, question_sha256=digest(q),
                           physical_building_id=run.identities.physical(building) if run.identities else None,
                           identity_pending=run.identities.pending(building) if run.identities else None)
            for mode in contract["conditions"]:
                key = {"question_id": qid, "condition": mode}
                result = run.results.get((qid, mode), {})
                score = scored.get((qid, mode), {})
                status = score.get("status", result.get("status", "missing"))
                row = {**context, **key, **fields(score, "correct", "legitimate_abstention", "assessment",
                                                  "archival_stratum", "known_support_exhaustive"),
                       "status": status, "claim_support": "unreviewed",
                       "technical_error": status in {"error", "failed"}}
                tables["cases"].append(row)
                if status in {"missing", "error", "failed"} and not result.get("control_unavailable"):
                    run.issues.append({**key, "reason": "missing_result" if status == "missing" else "technical_error",
                                       "detail": score.get("error", result.get("error"))})
                try:
                    case, calls, rounds, hits, evidence = trace_case(run, q, mode, labels.get(qid), available)
                except INPUT_ERRORS as exc:
                    if run.fragment or (isinstance(exc, Conflict) and "hash_mismatch" in str(exc)):
                        raise
                    describe_error(run.issues, exc, scope="trace", **key)
                    incompatible_trace = True
                    row.update(presentation=UNKNOWN, archive_presentation=UNKNOWN,
                               archive_image_presentation=UNKNOWN)
                    continue
                if E in contract:
                    tables["steps"].extend(case.pop("steps"))
                traces.append(case)
                if F in contract:
                    requests[qid].extend(calls)
                row.update({k: v for k, v in case.items() if k not in (
                    "costs", "status", "trajectory_values", "trajectory_unavailable")})
                tables["costs"].append({**key, **case["costs"]})
                tables["calls"].extend(calls)
                tables["searches"].extend(rounds)
                tables["candidates"].extend(hits)
                tables["evidence"].extend(evidence)
        if len(traces) == len(ids) * len(contract["conditions"]):
            if F in contract:
                paired_f(tables, group_summary, traces, scored, requests)
            modes = contract["conditions"] if runner.comparison(contract) else runner.CONDITIONS
            group_summary["trace"] = {m: trace_summary(traces, m) for m in modes}
            if runner.comparison(contract):
                group_summary["support"] = {
                    m: support_summary([r for r in traces if r["condition"] == m], scored)
                    for m in modes}
            if D in contract:
                summaries = group_summary["search_decisions"] = {}
                for mode in modes:
                    subset = [r for r in traces if r["condition"] == mode]
                    summaries[mode] = policy_summary(subset, scored)
                    if E in contract:
                        summaries[mode]["branches"] = branch_counts(subset)
                    summaries[mode]["by_task"] = {
                        task: policy_summary([r for r in subset if r["task"] == task], scored)
                        for task in sorted({r["task"] for r in subset})}
                comparison = (ADAPTIVE, F) if F in contract else modes
                first, second = (group_summary["trace"][m] for m in comparison)
                delta = "new_calls_e_minus_d" if E in contract else "new_calls_d_minus_plus"
                if F in contract:
                    delta = "new_calls_adaptive_f_minus_adaptive"
                elif ADAPTIVE in contract:
                    delta = "new_calls_adaptive_minus_e"
                group_summary[delta] = {
                    role: second["roles"][role]["requests"] - first["roles"][role]["requests"]
                    for role in ("jina", "qwen")}
        if scored:
            rows = [scored[qid, m] for qid in ids for m in contract["conditions"]]
            totals, pairs = contrasts(rows, contract, plan.get("aggregation_protocol", evaluation.AGGREGATION))
            group_summary["quality"] = {m: fields(
                total, "questions", "structured_correct", "structured_accuracy", "building_macro_accuracy",
                "independent_buildings", "outcome_counts", "legitimate_abstentions", "change_stability")
                for m, total in totals.items()}
            group_summary["pairs"] = [{k: v for k, v in pair.items()
                                       if k not in {"buildings", "cell_ids", "missing_ids"}} for pair in pairs]
            tables["pairs"].extend({"group": group, **pair} for pair in pairs)
    if run.fragment and not any(c["role"] == "qwen" for c in tables["calls"]):
        raise Missing("no_bound_fragment_calls")
    trace = "available"
    if incompatible_trace:
        trace = "incompatible"
    elif not tables["calls"] and not tables["searches"]:
        trace = "insufficient_artifacts"
    elif (run.fragment or any(not row["calls_complete"] for row in tables["cases"])
          or any(i["reason"] in {"missing_reply", "unbound_legacy_reply", "missing_retrieval_log",
                                 "unbound_jina_call", "missing_call", "missing_search_decision"}
                 for i in run.issues)):
        trace = "partial"
    status = "completed"
    if "incompatible" in (quality, trace):
        status = "incompatible"
    elif quality == trace == "insufficient_artifacts":
        status = "insufficient_artifacts"
    tables["source"] = {"run_id": run.record.get("run_id"), "status": run.record.get("status", UNKNOWN),
                        "fragment": run.fragment,
                        "git_commit": run.record.get("environment", {}).get("git_commit"),
                        "execution_contract_sha256": digest(contract),
                        "config_sha256": digest(contract.get("config")),
                        "archive_records": len(run.archive.records) if run.archive else None,
                        "synthetic_fixture": contract.get("synthetic_fixture"),
                        "archive_corpus_sha256": (run.archive.index["corpus_sha256"] if run.archive
                                                  else plan.get("archive_corpus_sha256")),
                        **fields(plan, "answers_sha256", "inventory_sha256", "cohort_scope", "aggregation_protocol"),
                        **fields(contract, "questions_sha256", "archive_index_sha256", "conditions", "execution_order",
                                 "identity_source", "protocol", "budgets", "implementation_sha256", "prompt_revision",
                                 "prompt_sha256", "agentic_stage_prompts", "action_transport_revision")}
    if "diagnostic" in contract:
        tables["source"].update(models=contract["config"]["models"], diagnostic=contract["diagnostic"])
    if "diagnostic_display" in contract:
        tables["source"]["diagnostic_display"] = contract["diagnostic_display"]
    if D in contract:
        tables["source"].update(models=contract["config"]["models"], policy_d=contract[D])
    if E in contract:
        tables["source"][E] = contract[E]
    for mode in ADAPTIVE_MODES:
        if mode in contract:
            tables["source"][mode] = contract[mode]
    if F in contract:
        tables["source"]["paired_cost_basis"] = {
            "trajectory_*": "selected bound calls, including reused results",
            "other_cost_fields": "current execution only"}
    return {"status": status, "quality_status": quality, "trace_status": trace,
            "planned_questions": len(run.questions), "groups": groups,
            "synthetic_fixture": contract.get("synthetic_fixture")}


def diagnose(run_path, out, *, plan=None, metrics=None):
    base = Path(run_path).expanduser().resolve()
    root = base / "inference" if (base / "inference").is_dir() else base
    out = Path(out).expanduser().resolve()
    if root != base:
        plan = plan or base / "plan/plan.private.json"
        metrics = metrics or base / "score/metrics.private.json"
    plan = Path(plan).expanduser().resolve() if plan else None
    metrics = Path(metrics).expanduser().resolve() if metrics else None
    launch = None
    sources = [base, root.resolve(), *(p.parent for p in (plan, metrics) if p)]
    if plan and root.name == "inference" and plan.parent.parent == root.parent:
        launch = root.parent / "inputs/2026-11-17-launch-inputs.private.json"
        if launch.is_file():
            sources.append(root.parent)
    if any(out.is_relative_to(path) for path in sources):
        raise ValueError("Use a new --out outside the source directories")
    fingerprints, issues = Fingerprints(), []
    tables = defaultdict(list)
    started = time.monotonic()
    journal = new_run(out, {"models_executed": False, "quality_requested": bool(plan or metrics)},
                      "www_offline_diagnosis")
    try:
        try:
            run = saved_inference(root.resolve(), fingerprints, issues)
            runner.identify_trial(journal, run.contract)
            summary = analyze(run, plan, metrics, launch, tables)
        except INPUT_ERRORS as exc:
            tables.clear()
            status = describe_error(issues, exc, scope="inference")
            summary = {"status": status, "quality_status": status, "trace_status": status, "groups": []}
        try:
            fingerprints.verify()
        except (ValueError, OSError) as exc:
            issues.append({"reason": "source_changed_during_analysis", "detail": str(exc)})
            tables.clear()
            summary = {"status": "incompatible", "quality_status": "incompatible",
                       "trace_status": "incompatible", "groups": []}
        summary.update(models_executed=False, claim_support="unreviewed",
                       analysis_elapsed_seconds=time.monotonic() - started,
                       reasons=dict(sorted(Counter(i["reason"] for i in issues).items())))
        tables["issues"] = issues
        for name, rows in tables.items():
            if isinstance(rows, list):
                evaluation.curation.csv_rows(out / (name + ".private.csv"), rows)
        write_json(out / "diagnosis.private.json", qa._private(
            "www_offline_diagnosis", summary=summary, input_sha256=fingerprints.files, **tables))
        write_json(out / "summary.json", summary)
        runner.finish_stage(journal, summary["status"], summary=summary)
        return summary
    except BaseException as exc:
        runner.finish_stage(journal, "failed", error=type(exc).__name__)
        raise
    finally:
        journal.close()
