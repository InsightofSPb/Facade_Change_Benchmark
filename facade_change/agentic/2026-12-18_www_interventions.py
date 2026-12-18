"""WWW interventions. Staged preparation, explicit execution, and offline paired readback."""
from __future__ import annotations

from contextlib import contextmanager
import importlib
from pathlib import Path
from types import SimpleNamespace

from ..history_features import Fingerprints, digest
from ..io import read_json, sha256, write_json
from .runner import complete_run, new_run

plan = importlib.import_module(".2026-12-18_www_intervention_plan", __package__)
runner, qa, diag = plan.runner, plan.qa, plan.diag
metrics, require = diag.evaluation, plan.require
PLAN = "www_intervention_plan"
EXECUTION = "www_intervention_execution"


@contextmanager
def stage(out, kind, config, progress=None):
    journal = new_run(out, {"version": plan.VERSION, **config}, kind, progress)
    summary = {}
    try:
        yield journal, summary
        write_json(journal.out / "summary.json", summary)
        complete_run(journal, summary["status"], summary=summary)
    except BaseException as exc:
        complete_run(journal, "failed", error=str(exc))
        raise
    finally:
        journal.close()


def separate(out, files, *roots):
    # A standalone spec or identity map may live next to runs/. Protect the
    # actual immutable input trees, not every ancestor of a linked file.
    protected = {"run.json", "manifest.json", "corpus.json", "index.json"}
    roots = {*roots, *(Path(p).parent for p in files if Path(p).name in protected)}
    require(not any(out.is_relative_to(Path(p).resolve()) for p in roots),
            "use_a_fresh_output_outside_source_runs")


def prepare(spec, out):
    link = plan.reference(spec)
    private = read_json(spec)
    audit = plan.bound(private["diagnosis"], Fingerprints())
    pool = plan.bound(private["pool"], Fingerprints())
    separate(out, audit["input_sha256"], Path(pool["corpus_path"]).parent,
             *(Path(private[k]["path"]).parent for k in ("parent", "diagnosis", "review", "answers", "pool")))
    with stage(out, PLAN, {"phase": "preparation", "spec": link}) as (journal, summary):
        manifest = plan.build(link, journal.out, create=True)
        write_json(out / "plan.private.json", manifest)
        summary.update(status="completed", phase="preparation", models_executed=False, model_calls=0,
                       worker_calls=0, cells=len(manifest["cells"]), questions=len(manifest["cases"]),
                       spec_sha256=link["sha256"], plan_sha256=sha256(out / "plan.private.json"))
    return summary


def checked_record(link, kind, fp, *, partial=False):
    path = Path(link["path"])
    root = path.parent
    require(path.name == "run.json", "expected_run_json")
    plan.bound(link, fp)
    missing = []
    record = diag.run_record(root, kind, fp, missing)
    require(record["config"]["version"] == plan.VERSION
            and record["status"] in ({"completed", "completed_with_errors"} if partial else {"completed"}),
            "invalid_stage_status")
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p != path}
    require(actual <= set(record["artifact_sha256"]), "unrecorded_files_in_run")
    require(not missing or partial, "missing_run_artifact")
    return record, [Path(issue["path"]) for issue in missing]


def load_plan(link, fp):
    record, _ = checked_record(link, PLAN, fp)
    root = Path(link["path"]).parent
    manifest = qa.read_bound(root / "plan.private.json", fp, record["summary"]["plan_sha256"])
    require(manifest.get("scoring_revision") == plan.SCORING_REVISION,
            "incompatible_intervention_scoring: prepare a new plan for reviewed IDs "
            "and date precision")
    require(manifest == plan.build(record["config"]["spec"], root, create=False),
            "plan_inputs_or_implementation_changed")
    for path, expected in manifest["input_sha256"].items():
        fp.add(path, expected)
    return root, manifest


def inputs(root, cell, fp):
    folder = root / "inputs" / cell["key"]
    contract = cell["contract"]
    path = folder / "questions.json"
    fp.add(path, contract["questions_sha256"])
    question, = runner.public_questions(path)["questions"]
    identity = contract.get("identity_source") or {}
    ids = plan.archive.identity.Identities(identity.get("path"), fp, identity.get("sha256"),
                                           pending_candidates=True)
    search = plan.archive.ArchiveSearch(folder / "index.json", contract["config"], fp,
                                        synthetic=contract["synthetic_fixture"], identities=ids)
    require(search.sha256 == contract["archive_index_sha256"]
            and search.eligible(question) == (cell["archive"], []), "different_cell_index")
    return question, search


def run_cell(root, cell, journal, factory, fp):
    """Give the existing runner one context with no resume or model cache."""
    q, search = inputs(root, cell, fp)
    contract, mode = cell["contract"], cell["mode"]
    config, protocol = contract["config"], contract["protocol"]
    base = journal.out / cell["key"]
    path = base / "questions" / q["question_id"]
    path.mkdir(parents=True)
    prepared, local, common, support = runner._prepare(q, path, fp, protocol)
    choice = None
    if mode == plan.policy.D:
        choice = runner.search_choice(contract, mode, q, prepared)
    else:
        require(contract["diagnostic"]["selection_sha256"] == digest({q["question_id"]: cell["binding"]}),
                "changed_oracle_selection")
    with factory({r: config["models"][r] for r in ("qwen", "jina")}, base / "workers",
                 gpu_mode=config["gpu_mode"], timeout=config["worker_timeout"], cache_dir=None) as pool:
        violation = None

        def uncached(role, payload):
            # Check the entire outbound history before every dispatch. The
            # adapter receives no family map, case rubric or condition name.
            nonlocal violation
            if cell["blocked_clues"] and plan.contains_clue(payload, cell["blocked_clues"]):
                violation = "target_clue_in_request"
                raise RuntimeError(violation)
            response = pool.call(role, payload)
            if response.get("cache_hit") or response.get("usage", {}).get("cache_hits"):
                violation = "cache_replay_forbidden"
                raise RuntimeError(violation)
            return response

        result = runner._condition(q, mode, prepared, local, common, support, search,
                                   SimpleNamespace(call=uncached), config,
                                   protocol, contract["budgets"], path / mode, digest(contract), journal,
                                   oracle=cell["binding"], search_decision=choice)
        require(violation is None, violation)
    return result


def execute(link, out, progress=None, *, fixture=None):
    fp = Fingerprints()
    root, manifest = load_plan(link, fp)
    separate(out, manifest["input_sha256"], root)
    require(manifest["synthetic_fixture"] == (fixture is not None), "synthetic_execution_only_via_fixture")
    with stage(out, EXECUTION, {"plan": link}, progress) as (journal, summary):
        errors, calls = [], 0
        for cell in manifest["cells"]:
            result = run_cell(root, cell, journal, fixture or runner.ModelPool, fp)
            calls += result["costs"]["model_calls"]
            if result["status"] not in {"completed", "abstained"} or result["costs"]["incomplete"]:
                errors.append({"key": cell["key"], "status": result["status"],
                               "reason": result.get("control_unavailable") or result.get("error")
                               or "incomplete_costs"})
        fp.verify()
        summary.update(phase="execution", status="completed_with_errors" if errors else "completed",
                       cells=len(manifest["cells"]), model_calls=calls, errors=errors,
                       synthetic_fixture=manifest["synthetic_fixture"])
    return summary


def read_cell(root, execution, cell, case, manifest, fp, missing):
    q, search = inputs(root, cell, fp)
    contract, mode = cell["contract"], cell["mode"]
    qid, name = cell["question_id"], cell["condition"]
    base = execution / cell["key"]
    folder = base / "questions" / qid / mode
    target = case["local_target"] if name in {"Original", "Restored"} else case["archive_target"]
    row = {"question_id": qid, "condition": name, "policy": mode, "building_id": q["building_id"],
           "physical_building_id": case["physical_building_id"], "detail": case["detail"],
           "target_id": target, "asset_sha256": case["sources"][case["local_target"]]["sha256"],
           "protocol": contract["protocol"], "budgets": contract["budgets"],
           "contract_sha256": digest(contract), "eligible": False, "status": "missing",
           "decision": None, "correct": None, "unsupported": None, "refusal": None,
           "action": None, "hits": None, "delivery": None, "target_image": diag.UNKNOWN,
           "target_metadata": diag.UNKNOWN, "target_hit": diag.UNKNOWN, "target_cited": diag.UNKNOWN,
           "target_excerpt": diag.UNKNOWN, "target_rank": None, "cited_ids": None, "reason": None, "costs": None}

    def read(path, expected=None):
        return qa.read_bound(path, fp, expected)

    if any(p.is_relative_to(base) for p in missing):
        row["reason"] = "missing_trace"
        if (folder / "costs.json").is_file():
            row["costs"] = diag.factual.costs.case_costs({}, folder, read)
        return row
    protocol = contract["protocol"]
    prepared, local, common, support = runner._prepare(q, None, fp, protocol)
    saved = read(folder / "result.json")
    require(saved["condition"] == mode and saved["question_id"] == qid
            and not saved.get("resumed_from") and not saved["costs"]["cache_hits"], "unbound_or_reused_result")
    run = SimpleNamespace(root=base, record={}, contract=contract, fragment=False, issues=[],
                          questions={qid: q}, prepared={qid: prepared}, results={(qid, mode): saved},
                          fingerprints=fp, identities=search.identities, archive=search, read=read)
    trace, calls, rounds, hits, evidence = diag.trace_case(run, q, mode, None, diag.availability(run, q))
    require(not trace["reused"] and not any(c.get("cache_hit") for c in calls), "cache_replay_forbidden")
    row.update(costs=trace["costs"], calls=calls, searches=rounds, hits=hits, delivery=evidence,
               action=trace.get("search_decision") or "direct", issues=run.issues)
    if saved["status"] not in {"completed", "abstained"} or run.issues or trace["costs"]["incomplete"]:
        row.update(reason=saved.get("control_unavailable") or saved.get("error") or "incomplete_trace",
                   status=saved["status"] if saved["status"] in {"error", "missing"} else "missing")
        return row
    result, exposed = metrics.validated_result(saved, folder, q, prepared, common, support, protocol, fp)
    require(result["status"] == saved["status"], result.get("error", "invalid_saved_answer"))
    metadata, shown = verify_delivery(folder, read, cell, target, search, local, exposed, row)
    hit = next((h for h in hits if h["evidence_id"] == target), {})
    row.update(target_rank=hit.get("rank"), target_hit=hit.get("returned", diag.NO) if rounds else diag.NA,
               target_excerpt=metadata.get(target, {}).get("source_excerpt"))
    row.update(target_image=diag.state(target in shown), target_metadata=diag.state(target in metadata))
    return score_cell(row, q, case, result, manifest["members"][qid], local, exposed, shown,
                      label=cell["score_label"])


def verify_delivery(folder, read, cell, target, search, local, exposed, row):
    """A hit alone cannot establish delivery of bytes to the final successful answer call."""
    calls, rounds, evidence = row["calls"], row["searches"], row["delivery"]
    returned = [k for r in rounds for k in r["returned_ids"]]
    expected_ids = [target] if cell["mode"] == plan.controls.ORACLE else returned
    require(set(exposed) == set(local) | set(expected_ids)
            and set(expected_ids) <= set(search.records), "unplanned_exposure")
    final = calls[-1]
    require(final["role"] == "qwen" and final["status"] == "ok", "missing_final_generation")
    path = folder / "calls" / f"{final['call_index']:03d}-qwen.json"
    request = read(path, final["call_sha256"])
    require(runner.parse_reply(request["response"]["text"]) == read(folder / "final_raw.json"),
            "final_response_mismatch")
    # Reconstruct only public content blocks. Check each actual request, including retries.
    blocks = runner._photo_blocks(local)
    remaining = cell["contract"]["protocol"]["max_archive_images"]
    for key in expected_ids:
        record, content = runner._expose_archive(search, {"evidence_id": key}, remaining)
        require(exposed[key] == record, "different_archive_content")
        blocks.extend(content)
        remaining -= int(bool(record.get("image_path")))
    metadata, images = runner.template.request_blocks([{"role": "user", "content": blocks}])
    for call in calls:
        if call["role"] == "qwen":
            path = folder / "calls" / f"{call['call_index']:03d}-qwen.json"
            payload = read(path, call["call_sha256"])["request"]
            require(not plan.contains_clue(payload, cell["blocked_clues"]), "target_clue_in_request")
            require(runner.template.request_blocks(payload["messages"]) == (metadata, images),
                    "different_request_evidence")
    for item in evidence:
        if item["source_excerpt"] == diag.YES:
            item["excerpt"] = metadata[item["evidence_id"]]["source_excerpt"]
    shown = {e["evidence_id"]: e["image_sha256"] for e in evidence
             if e["call_index"] == final["call_index"] and e["image"] == diag.YES}
    expected = {k: v["image_sha256"] for k, v in local.items()}
    expected.update({k: plan.controls.photo_hash(v) for k, v in search.records.items()})
    require(set(shown) == set(images) and set(local) <= set(shown)
            and all(expected[k] == value for k, value in shown.items()), "unverified_delivery")
    if cell["mode"] == plan.controls.ORACLE:
        require(not rounds and shown.get(target) == cell["binding"]["asset_sha256"]
                and set(exposed) == set(local) | {target}, "missing_oracle_content")
    return metadata, shown


def score_cell(row, q, case, result, member, local, exposed, shown, *, label):
    name = row["condition"]
    rubric = case["rubrics"][name]
    answer = result["answer"]
    refused = result["status"] == "abstained"
    score = metrics.structured_case(q, name, label, result, member, row["physical_building_id"],
                                    local, exposed, diagnostic=True)
    cited = answer["citations"]
    # A later independent observation can support a date while missing an earlier one.
    supports = set(rubric["claims"]) | set(case["alternatives"])
    supports.update(label.get("equivalent_observation_ids", ()))
    grounded = set(cited) <= supports & set(shown)
    if refused:
        grounded = (answer["decision"] in rubric["refusals"] and not answer["observation_ids"]
                    and not answer["date_interval"] and not cited)
    correct = score["correct"] and grounded
    measured = row["costs"]
    row.update(score, eligible=True, correct=correct, refusal=refused,
               unsupported=not refused and not grounded,
               legitimate_abstention=refused and correct, cited_ids=cited,
               observation_ids=answer["observation_ids"], date_interval=answer["date_interval"],
               target_cited=diag.state(row["target_id"] in cited), consumption=measured)
    return row


def answer_key(row):
    return (row["decision"], row["date_interval"], sorted(row["observation_ids"]), sorted(row["cited_ids"]))


def paired(rows, manifest):
    by_key = diag.unique(rows, lambda r: (r["question_id"], r["condition"]), "cell")
    ids = sorted({q for q, _ in by_key})
    totals, pairs = {}, []
    for name in plan.VARIANTS:
        observed = [by_key[q, name] for q in ids if by_key[q, name]["eligible"]]
        totals[name] = {"eligible": len(observed), "missing": len(ids) - len(observed),
                        "buildings": len({r["physical_building_id"] for r in observed}),
                        **{k: sum(r[k] for r in observed) for k in
                           ("correct", "unsupported", "refusal", "legitimate_abstention")}}
    for a, b in manifest["pairs"]:
        matched = [q for q in ids if by_key[q, a]["eligible"] and by_key[q, b]["eligible"]]
        # Correctness was already scored against each condition's own permissible answers.
        subset = [{**by_key[q, name], "assessment": "reviewed_present_by"} for q in matched for name in (a, b)]
        _, (pair,) = diag.contrasts(subset, {"conditions": [a, b]}, manifest["aggregation_protocol"],
                                    comparisons=[(a, b)])
        counts = pair["cells"]
        pair.update(planned_questions=len(ids), missing_pairs=len(ids) - len(matched),
                    missing_ids=sorted(set(ids) - set(matched)), corrections=counts["second_only"],
                    regressions=counts["first_only"],
                    status="complete" if matched == ids else "incomplete_intersection")
        if matched != ids:
            pair.update(full_question_difference=None, full_correct_difference=None, identity_checked=False)
        pairs.append(pair)
    agreement = {"matched": 0, "same": 0}
    recovery = {"matched": 0, "original_correct": 0, "changed": 0, "recovered": 0,
                "after_appropriate_refusal": 0, "after_wrong_answer": 0, "after_revision": 0,
                "after_wrong_refusal": 0, "cases": []}
    for q in ids:
        original, removed, restored = (by_key[q, name] for name in ("Original", "Removed", "Restored"))
        if not original["eligible"] or not restored["eligible"]:
            continue
        agreement["matched"] += 1
        same = answer_key(original) == answer_key(restored)
        agreement["same"] += same
        if not removed["eligible"]:
            continue
        recovery["matched"] += 1
        if not original["correct"]:
            continue
        recovery["original_correct"] += 1
        if answer_key(original) == answer_key(removed) and removed["correct"]:
            continue
        recovery["changed"] += 1
        if removed["refusal"]:
            reason = "appropriate_refusal" if removed["correct"] else "wrong_refusal"
        else:
            reason = "revision" if removed["correct"] else "wrong_answer"
        recovered = restored["correct"]
        recovery["recovered"] += recovered
        recovery["after_" + reason] += recovered
        recovery["cases"].append({"question_id": q, "after_removal": reason, "recovered": recovered})
    return {"cohort": manifest["cohort"], "policy": manifest["policy"], "questions": len(ids),
            "buildings": len({r["physical_building_id"] for r in rows}), "cells": len(rows),
            "eligible": sum(r["eligible"] for r in rows), "conditions": totals, "pairs": pairs,
            "recovery": recovery, "agreement": agreement}


def readback(path, out):
    link, fp = plan.reference(path), Fingerprints()
    execution = Path(link["path"]).parent
    record, missing = checked_record(link, EXECUTION, fp, partial=True)
    root, manifest = load_plan(record["config"]["plan"], fp)
    separate(out, manifest["input_sha256"], root, execution)
    with stage(out, "www_intervention_readback", {"execution": link}) as (_, summary):
        cases = diag.by_question(manifest["cases"], "case")
        rows = [read_cell(root, execution, cell, cases[cell["question_id"]], manifest, fp, missing)
                for cell in manifest["cells"]]
        report = paired(rows, manifest)
        errors = [{k: row[k] for k in ("question_id", "condition", "reason")}
                  for row in rows if not row["eligible"]]
        complete = not errors and not missing and record["status"] == "completed"
        summary.update(status="completed" if complete else "completed_with_errors",
                       phase="readback", models_executed=False, errors=errors,
                       missing_artifacts=[str(p) for p in missing],
                       **{k: v for k, v in report.items() if k != "pairs"})
        write_json(out / "results.private.json", qa._private(
            "www_intervention_results", version=plan.VERSION, execution=link, plan=record["config"]["plan"],
            rows=rows, summary=summary, pairs=report["pairs"]))
        fp.verify()
    return summary


def synthetic(out, progress=None):
    fixture = importlib.import_module(".2026-12-18_www_intervention_fixture", __package__)
    with stage(out, "www_intervention_fixture", {"synthetic_fixture": True}) as (_, summary):
        spec = fixture.fixture(out / "source")
        prepare(spec, out / "plan")
        execute(plan.reference(out / "plan/run.json"), out / "execution", progress, fixture=fixture.ScriptedPool)
        report = readback(out / "execution/run.json", out / "report")
        summary.update(report, phase="synthetic", synthetic_fixture=True, quality_claim=None)
    return summary


def command(args, progress=None):
    out = Path(args.out).expanduser().resolve()
    require(not args.plan_only or args.spec, "--plan-only requires --spec")
    require(bool(args.execute) == bool(args.approve_plan_sha256),
            "--execute requires an explicit --approve-plan-sha256")
    if args.spec:
        return prepare(Path(args.spec).expanduser().resolve(), out)
    if args.execute:
        link = plan.reference(Path(args.execute).expanduser().resolve())
        require(link["sha256"] == args.approve_plan_sha256, "unapproved_plan_hash")
        return execute(link, out, progress)
    if args.readback:
        return readback(Path(args.readback).expanduser().resolve(), out)
    return synthetic(out, progress)
