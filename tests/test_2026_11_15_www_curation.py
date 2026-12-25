"""Focused CPU checks for inventory, review boundaries and fixed-cohort metrics."""
from collections import Counter
import contextlib
import copy
import importlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from facade_change.history_features import Fingerprints, digest
from facade_change.io import read_json, sha256, write_json

demo = importlib.import_module("facade_change.agentic.2026-11-15_www_demo")
qa = demo.qa
curation = importlib.import_module("facade_change.agentic.2026-11-15_www_curation")
metrics = importlib.import_module("facade_change.agentic.2026-11-15_www_evaluation")
diagnostic = importlib.import_module("facade_change.agentic.2026-12-16_www_diagnose")


class ReviewAndMetricsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        _, self.package, self.config = demo.fixture(self.root / "fixture")
        self.candidates = self.root / "fixture/candidates/candidates.json"
        self.rows = read_json(self.candidates)["candidates"]
        self.histories = self.root / "fixture/inputs/histories"
        self.audit = self.root / "audit.json"
        write_json(self.audit, {"kind": "www_exposure_audit", "buildings": [
            {"building_id": b, "cohort": "development", "reason": "explicit synthetic fixture"} for b in {r["building_id"] for r in self.rows}]})
        curation.inventory(self.histories, self.root / "inventory", candidates_path=self.candidates, exposure_path=self.audit)
        self.inventory = self.root / "inventory/inventory.json"

    def test_all_tracks_unknown_exposure_and_deterministic_overlap_cap(self):
        result = curation.inventory(self.histories, self.root / "unknown", candidates_path=self.candidates)
        self.assertEqual(result["tracks"], 8)
        self.assertEqual(result["eligible_views"], 0)
        self.assertTrue(all(r["address_metadata"] is None and r["cohort"] == "unassigned" for r in read_json(self.root / "unknown/inventory.json")["views"]))
        inv = read_json(self.inventory)
        first, exclusions = curation.select_batch(self.rows, inv)
        second, _ = curation.select_batch(list(reversed(self.rows)), inv)
        self.assertEqual([r["question_id"] for r in first], [r["question_id"] for r in second])
        self.assertIn("overlapping_anchor_region", {r["reason"] for r in exclusions})
        self.assertEqual(len({r["building_id"] for r in first}), 7)

    def test_pending_proposals_public_export_and_review_ui(self):
        curation.batch(self.candidates, self.inventory, self.root / "batch", size=100, per_building=12)
        selection = self.root / "batch/selection.private.json"
        summary = curation.review_page(self.candidates, selection, self.root / "ui")
        self.assertEqual(summary["approved"], 0)
        self.assertGreater(summary["automatic_proposals"], 0)
        drafts = read_json(self.root / "ui/drafts.private.json")
        self.assertTrue(all(r["label"]["events"] == [] for r in drafts["items"]))
        self.assertTrue(all(not b["confirmed"] and not b["event_id"] for r in drafts["items"] for b in r["proposed_boxes"]))
        self.assertTrue(all(not f["temporal_gold"] for r in drafts["items"] for f in r["positive_annotation_facts"]))
        curation.public_candidates(self.candidates, selection, self.root / "public", limit=3)
        value = read_json(self.root / "public/questions.json")
        self.assertEqual(len(value["questions"]), 3)
        self.assertNotIn("annotation_evidence", json.dumps(value))
        self.assertNotIn("provisional_answer", json.dumps(value))
        qa.validate_public(value)
        bad = {"assessment": "confirmed_change", "observability": "visible", "reference_answer": "Draft only", "events": []}
        with self.assertRaisesRegex(ValueError, "reviewed event identities"):
            qa._checked_label(next(r for r in self.rows if r["region_id"] == "change"), bad, Fingerprints())

    def approve(self):
        selected = [next(r for r in self.rows if r["region_id"] == region and (region != "earliest" or r["task"] == "earliest_evidence"))
                    for region in ("earliest", "change", "stable", "occluded", "error")]
        decisions = []
        for row in selected:
            label = {"assessment": "confirmed_change", "observability": "visible", "reference_answer": "Explicit synthetic reference",
                "limitations": [], "archival_status": "unknown", "supporting_evidence_ids": [], "events": [],
                "archival_stratum": row["region_id"] == "change", "known_support_exhaustive": False}
            if row["region_id"] == "earliest":
                label.update(assessment="earliest_presence", earliest_observation_id=row["observations"][0]["observation_id"], present_by="2009", onset="unknown")
            elif row["region_id"] == "stable":
                label["assessment"] = "confirmed_stability"
            elif row["region_id"] == "occluded":
                label.update(assessment="insufficient_evidence", observability="occluded", limitations=["Fixture occlusion"])
            else:
                label["events"] = [{"event_id": "fixture-" + row["region_id"], "bbox_xyxy": [3, 1, 6, 4],
                                    "coordinate_system": "region_crop_pixels", "region_id": row["region_id"]}]
                if row["region_id"] == "change":
                    label.update(supporting_evidence_ids=["fixture-archive-b1"], archival_status="verified_useful")
            decisions.append({"question_id": row["question_id"], "expected_revision": 0, "status": "approved",
                              "reviewer": "synthetic_only", "private_notes": "Explicit fixture, no human data", "label": label})
        decision_path = self.root / "decisions.private.json"
        write_json(decision_path, {"candidate_sha256": sha256(self.candidates), "decisions": decisions})
        qa.review(self.candidates, decision_path, self.root / "review", reviewed_gallery_only=True)
        self.assertEqual(len(read_json(self.root / "review/reviewed.json")["states"]), 5)
        qa.export(self.root / "review/reviewed.json", self.root / "export")
        questions, answers = self.root / "export/questions.json", self.root / "export/answers.private.json"
        demo.archive.import_archive(self.package, self.root / "archive")
        demo.archive.index_archive(self.root / "archive/corpus.json", self.config, self.root / "index", pool_factory=demo.SyntheticPool, synthetic=True)
        index = self.root / "index/index.json"
        metrics.plan(questions, answers, self.inventory, self.config, self.root / "plan", archive_index=index, synthetic=True)
        return questions, answers, index

    def test_plan_without_metrics_keeps_verified_cohorts_separate(self):
        questions, answers, index = self.approve()
        policy = self.root / "synthetic-policy.json"
        write_json(policy, {"synthetic_fixture": True})
        source = {"path": str(policy), "sha256": sha256(policy)}
        audit = self.root / "synthetic-audit.json"
        write_json(audit, {
            "kind": "www_exposure_audit", "exposure_domain": "rgb_qa",
            "qa_policy": curation.rgb_policy.POLICY, "protocol_source": source,
            "protocol_sha256": source["sha256"],
            "buildings": [
                {"building_id": f"b{i}", "reviewer": "synthetic", "audit_sources": [source],
                 "cohort": "development" if i == 1 else "evaluation",
                 "prior_exposure": "used_for_qa_development" if i == 1 else "none_found"}
                for i in range(8)
            ],
        })
        curation.inventory(self.histories, self.root / "mixed", candidates_path=self.candidates,
                           exposure_path=audit, qa_policy=curation.rgb_policy.POLICY)
        for name, modes in (("abc", demo.runner.CONDITIONS), ("c", (diagnostic.C,))):
            metrics.plan(questions, answers, self.root / "mixed/inventory.json", self.config,
                         self.root / name, archive_index=index, synthetic=True, conditions=modes)
        run = self.root / "inference"
        demo.runner.run(questions, self.config, run, archive_index=index,
                        pool_factory=demo.SyntheticPool, synthetic=True)
        plan = self.root / "abc/plan.private.json"
        metrics.score(questions, answers, run, plan, self.root / "score")
        report = self.root / "score/metrics.private.json"
        before = {p: sha256(p) for p in (plan, report, run / "run.json")}
        for name, path in (("plan-only", None), ("absent", self.root / "missing/metrics.json"), ("full", report)):
            with self.subTest(name=name):
                out = self.root / name
                summary = diagnostic.diagnose(run, out, plan=plan, metrics=path)
                data = read_json(out / "diagnosis.private.json")
                self.assertEqual(summary["status"], "completed")
                self.assertEqual(data["input_sha256"][str(plan)], before[plan])
                self.assertEqual([(g["cohort"], g["questions"]) for g in data["groups"]],
                                 [("development", 1), ("evaluation", 4)])
                self.assertEqual([g["trace"][diagnostic.C]["stages"]["delivered"]["yes"]
                                  for g in summary["groups"]], [1, 0])
                if path == report:
                    self.assertEqual(summary["quality_status"], "available")
                else:
                    self.assertEqual(summary["quality_status"], "insufficient_artifacts")
                    self.assertIn("missing_metrics", summary["reasons"])
                    self.assertNotIn(str(report), data["input_sha256"])
                    self.assertNotIn("pairs", data)
                    self.assertTrue(all(r["correct"] is None for r in data["cases"]))
        self.assertEqual({p: sha256(p) for p in before}, before)
        frozen = read_json(plan)
        first, *rest = frozen["cases"]
        invalid = {"different_conditions": self.root / "c/plan.private.json"}
        (self.root / "invalid").mkdir()
        invalid["different_aggregation"] = self.root / "invalid/aggregation.json"
        write_json(invalid["different_aggregation"], {
            **frozen, "aggregation_protocol": {**frozen["aggregation_protocol"], "replicates": 5}})
        for reason, changes in (
                ("different_plan_questions", {"question_id": "unplanned"}),
                ("duplicate_plan_question", {"question_id": rest[0]["question_id"]}),
                ("different_plan_building", {"building_id": "other"}),
                ("different_plan_physical_building", {"physical_building_id": "other"}),
                ("different_identity_split_or_stratum", {"cohort": "unassigned"})):
            path = self.root / "invalid" / (reason + ".json")
            write_json(path, {**frozen, "cases": [{**first, **changes}, *rest]})
            invalid[reason] = path
        for reason, path in invalid.items():
            with self.subTest(reason=reason):
                out = self.root / (reason + "-out")
                summary = diagnostic.diagnose(run, out, plan=path)
                data = read_json(out / "diagnosis.private.json")
                self.assertEqual(summary["status"], "incompatible")
                self.assertIn(reason, summary["reasons"])
                self.assertEqual(summary["trace_status"], "available")
                self.assertEqual(data["input_sha256"][str(path)], sha256(path))
                self.assertEqual({g["cohort"] for g in data["groups"]}, {"unknown"})
                self.assertNotIn("pairs", data)

    def test_fragment_cannot_use_scores_without_terminal_manifest(self):
        questions, answers, index = self.approve()
        plan = self.root / "plan/plan.private.json"
        completed = self.root / "inference"
        demo.runner.run(questions, self.config, completed, archive_index=index,
                        pool_factory=demo.SyntheticPool, synthetic=True)
        metrics.score(questions, answers, completed, plan, self.root / "score")
        fragment = self.root / "fragment"
        shutil.copytree(completed, fragment, ignore=shutil.ignore_patterns("run.json"))
        out = self.root / "diagnosis"
        summary = diagnostic.diagnose(fragment, out, plan=plan, metrics=self.root / "score/metrics.private.json")
        data = read_json(out / "diagnosis.private.json")
        self.assertEqual(summary["trace_status"], "partial")
        self.assertEqual(summary["quality_status"], "insufficient_artifacts")
        self.assertIn("unverified_plan_freeze_time", summary["reasons"])
        self.assertEqual({g["cohort"] for g in data["groups"]}, {"unknown"})
        self.assertTrue(all(r["correct"] is None for r in data["cases"]))
        self.assertNotIn("pairs", data)

    def test_all_reviewed_rgb_plan_preserves_unknown_exposure_and_scores_every_case(self):
        questions, answers, index = self.approve()
        order = ("photos_only", "bounded_agentic_retrieval", "fixed_retrieval")
        with self.assertRaisesRegex(ValueError, "explicit RGB QA policy"):
            metrics.plan(questions, answers, self.inventory, self.config, self.root / "invalid-legacy",
                         archive_index=index, synthetic=True, include_reviewed=True)
        curation.inventory(self.histories, self.root / "rgb", candidates_path=self.candidates,
                           qa_policy=curation.rgb_policy.POLICY)
        inventory = self.root / "rgb/inventory.json"
        before = sha256(inventory)
        with self.assertRaisesRegex(ValueError, "unaudited/ineligible"):
            metrics.plan(questions, answers, inventory, self.config, self.root / "strict",
                         archive_index=index, synthetic=True)
        metrics.plan(questions, answers, inventory, self.config, self.root / "all-plan",
                     archive_index=index, synthetic=True, include_reviewed=True, conditions=order, condition_major=True)
        plan = self.root / "all-plan/plan.private.json"
        frozen = read_json(plan)
        self.assertEqual(frozen["cohort_scope"], "all_reviewed")
        self.assertEqual({r["cohort"] for r in frozen["cases"]}, {"unassigned"})
        self.assertTrue(all(r["qa_exposure_status"] == "unknown" and not r["evaluation_eligible"] for r in frozen["cases"]))
        self.assertEqual(sha256(inventory), before)
        demo.runner.run(questions, self.config, self.root / "run", archive_index=index,
                        pool_factory=demo.SyntheticPool, synthetic=True, conditions=order, condition_major=True)
        metrics.score(questions, answers, self.root / "run", plan, self.root / "all-score")
        report = read_json(self.root / "all-score/metrics.private.json")
        self.assertEqual(len(report["cases"]), 15)
        for condition in demo.runner.CONDITIONS:
            self.assertEqual(report["summaries"]["all_reviewed/all"][condition]["questions"], 5)
        self.assertEqual(len(report["paired_building_differences"]["all_reviewed/all"]), 3)
        self.assertTrue(all(not r["evaluation_eligible"] for r in report["frozen_exposure"]))
        bad = read_json(inventory)
        for view in bad["views"]:
            view["eligible"] = False
        write_json(self.root / "ineligible.json", bad)
        with self.assertRaisesRegex(ValueError, "unaudited/ineligible"):
            metrics.plan(questions, answers, self.root / "ineligible.json", self.config, self.root / "bad-plan",
                         archive_index=index, synthetic=True, include_reviewed=True)

    def test_cpu_launcher_preserves_approved_ids_and_stops_before_models(self):
        questions, _, _ = self.approve()
        identity = self.root / "identity.json"
        write_json(identity, {"schema_version": 1, "kind": "www_physical_identity_review", "groups": []})
        curation.inventory(self.histories, self.root / "rgb", candidates_path=self.candidates,
                           qa_policy=curation.rgb_policy.POLICY, identity_map=identity)
        config = self.root / "config.json"
        write_json(config, self.config)
        script = Path(__file__).resolve().parents[1] / "scripts/2026-11-17-run-approved-www.py"
        source = self.root / "decisions.private.json"
        original = sha256(source)
        argv = [sys.executable, str(script), "--decisions", str(source), "--candidates", str(self.candidates),
                "--corpus", str(self.root / "archive/corpus.json"), "--inventory", str(self.root / "rgb/inventory.json"),
                "--config", str(config), "--prepare-only"]
        out = self.root / "launch"
        result = subprocess.run(argv + ["--out", str(out), "--expected-approved", "5"],
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(sha256(source), original)
        self.assertEqual(sha256(out / "inputs/2026-11-17-decisions.private.json"), original)
        expected = {q["question_id"] for q in read_json(questions)["questions"]}
        self.assertEqual({q["question_id"] for q in read_json(out / "public/questions.json")["questions"]}, expected)
        self.assertFalse((out / "archive-index").exists())
        self.assertFalse((out / "inference").exists())
        bad = self.root / "wrong-count"
        result = subprocess.run(argv + ["--out", str(bad), "--expected-approved", "4"],
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(bad.exists())

    def test_one_case_export_keeps_reference_and_supports_full_e2e_scoring(self):
        questions, answers, index = self.approve()
        original = read_json(answers)
        identifier = next(q["question_id"] for q in read_json(questions)["questions"] if q["region_id"] == "change")
        qa.export(self.root / "review/reviewed.json", self.root / "smoke-public", question_ids=[identifier])
        subset = read_json(self.root / "smoke-public/answers.private.json")
        self.assertEqual(subset["cases"], [r for r in original["cases"] if r["question_id"] == identifier])
        self.assertEqual(subset["review_source"], original["review_source"])
        smoke_q = self.root / "smoke-public/questions.json"
        smoke_a = self.root / "smoke-public/answers.private.json"
        order = ("photos_only", "bounded_agentic_retrieval", "fixed_retrieval")
        metrics.plan(smoke_q, smoke_a, self.inventory, self.config, self.root / "smoke-plan", archive_index=index,
                     synthetic=True, conditions=order, condition_major=True)
        demo.runner.run(smoke_q, self.config, self.root / "smoke", archive_index=index,
                        pool_factory=demo.SyntheticPool, synthetic=True, conditions=order, condition_major=True)
        metrics.score(smoke_q, smoke_a, self.root / "smoke", self.root / "smoke-plan/plan.private.json", self.root / "smoke-score")
        report = read_json(self.root / "smoke-score/metrics.private.json")
        self.assertEqual(len(report["cases"]), 3)
        self.assertTrue(all(row["correct"] for row in report["cases"]))
        with self.assertRaisesRegex(ValueError, "human-approved"):
            qa.export(self.root / "review/reviewed.json", self.root / "bad-subset", question_ids=["not-approved"])

    def test_launcher_reuses_frozen_inputs_for_new_smoke_and_continuation(self):
        _, _, index = self.approve()
        curation.inventory(self.histories, self.root / "rgb", candidates_path=self.candidates,
                           qa_policy=curation.rgb_policy.POLICY)
        inventory = self.root / "rgb/inventory.json"
        config = self.root / "config.json"
        write_json(config, self.config)
        script = Path(__file__).resolve().parents[1] / "scripts/2026-11-17-run-approved-www.py"
        spec = importlib.util.spec_from_file_location("www_launch_fixture", script)
        launch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launch)
        args = ["--decisions", str(self.root / "decisions.private.json"), "--candidates", str(self.candidates),
                "--corpus", str(self.root / "archive/corpus.json"), "--inventory", str(inventory),
                "--config", str(config), "--expected-approved", "5"]
        prior = self.root / "prior"
        self.assertEqual(launch.main(args + ["--out", str(prior), "--prepare-only"]), 0)
        (prior / "archive-index").mkdir()
        shutil.copyfile(index, prior / "archive-index/index.json")
        smoke_id = next(q["question_id"] for q in read_json(prior / "public/questions.json")["questions"]
                        if q["region_id"] == "change")
        qa.export(prior / "review/reviewed.json", prior / "smoke-public", question_ids=[smoke_id])
        order = ("photos_only", "bounded_agentic_retrieval", "fixed_retrieval")
        for folder, plan in (("public", "plan"), ("smoke-public", "smoke-plan")):
            metrics.plan(prior / folder / "questions.json", prior / folder / "answers.private.json", inventory,
                         self.config, prior / plan, archive_index=prior / "archive-index/index.json", synthetic=True,
                         include_reviewed=True, conditions=order, condition_major=True)
        originals = {str(p): sha256(p) for p in prior.rglob("*") if p.is_file()}
        calls = []
        cli = importlib.import_module("facade_change.agentic.2026-11-15_www")

        def command(repo, *arguments, allow_errors=False):
            calls.append(arguments[:2])
            self.assertEqual(arguments[0], "www")
            values = cli.parser().parse_args(list(map(str, arguments[1:])))
            if values.action == "plan":
                result = metrics.plan(values.questions, values.answers, values.inventory, self.config, values.out,
                    archive_index=values.archive_index, synthetic=True, include_reviewed=values.include_reviewed,
                    conditions=values.conditions, condition_major=values.condition_major)
            elif values.action == "run":
                result = demo.runner.run(values.questions, self.config, values.out, archive_index=values.archive_index,
                    pool_factory=demo.SyntheticPool, synthetic=True, conditions=values.conditions, condition_major=values.condition_major)
            elif values.action == "score":
                result = metrics.score(values.questions, values.answers, values.run, values.plan, values.out)
            else:
                self.fail("Prepared inputs must not rebuild the index or export reviews")
            return int(result["status"] == "completed_with_errors")

        out = self.root / "reused"
        with patch.object(launch, "command", side_effect=command):
            self.assertEqual(launch.main(args + ["--prepared-from", str(prior), "--out", str(out), "--smoke-only"]), 0)
            self.assertFalse((out / "inference").exists())
            self.assertEqual(launch.main(args + ["--out", str(out), "--continue"]), 0)
        for folder in ("public", "smoke-public"):
            for filename in ("questions.json", "answers.private.json"):
                self.assertEqual(sha256(prior / folder / filename), sha256(out / folder / filename))
        self.assertEqual(originals, {str(p): sha256(p) for p in prior.rglob("*") if p.is_file()})
        self.assertEqual(calls.count(("www", "run")), 2)
        self.assertEqual(calls.count(("www", "score")), 2)
        rows = read_json(out / "inference/results.json")["results"]
        self.assertEqual([row["condition"] for row in rows], [c for c in order for _ in range(5)])
        self.assertEqual(len(read_json(out / "score/metrics.private.json")["cases"]), 15)
        with (prior / "archive-index/index.json").open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "индекс"):
            launch.main(args + ["--prepared-from", str(prior), "--out", str(self.root / "changed"), "--prepare-only"])
        self.assertFalse((self.root / "changed").exists())

    def test_interrupted_condition_pass_scores_ac_and_marks_b_comparisons_pending(self):
        questions, answers, index = self.approve()
        order = ("photos_only", "bounded_agentic_retrieval", "fixed_retrieval")
        metrics.plan(questions, answers, self.inventory, self.config, self.root / "phased-plan",
                     archive_index=index, synthetic=True, conditions=order, condition_major=True)
        original = demo.runner._condition

        def before_b(question, condition, *args, **kwargs):
            if condition == "fixed_retrieval":
                raise KeyboardInterrupt("synthetic stop before B")
            return original(question, condition, *args, **kwargs)

        with patch.object(demo.runner, "_condition", side_effect=before_b), self.assertRaises(KeyboardInterrupt):
            demo.runner.run(questions, self.config, self.root / "partial", archive_index=index,
                            pool_factory=demo.SyntheticPool, synthetic=True, conditions=order, condition_major=True)
        metrics.score(questions, answers, self.root / "partial", self.root / "phased-plan/plan.private.json",
                      self.root / "partial-score")
        report = read_json(self.root / "partial-score/metrics.private.json")
        self.assertEqual(len(report["cases"]), 15)
        self.assertEqual(report["summaries"]["development/all"]["fixed_retrieval"]["outcome_counts"], {"missing": 5})
        pairs = report["paired_building_differences"]["development/all"]
        self.assertEqual(sum(p.get("status") == "pending_condition" for p in pairs), 2)
        ac = next(p for p in pairs if p["contrast"] == "bounded_agentic_retrieval minus photos_only")
        self.assertIsNotNone(ac["mean_paired_difference"])
        summary = diagnostic.diagnose(
            self.root / "partial", self.root / "diagnosis", plan=self.root / "phased-plan/plan.private.json",
            metrics=self.root / "partial-score/metrics.private.json")
        pairs = summary["groups"][0]["pairs"]
        self.assertEqual([p["status"] for p in pairs], ["pending_condition", "pending_condition", "complete"])
        self.assertEqual(summary["reasons"]["missing_result"], 5)

    def test_reviewed_endpoint_costs_support_and_all_error_denominators(self):
        questions, answers, index = self.approve()
        class Responses(demo.SyntheticPool):
            def call(self, role, payload):
                if role == "qwen" and payload["geometry"]["frame"]["region_id"] == "error":
                    return {"status": "error", "error": "explicit fixture worker failure", "usage": {"model_calls": 1}}
                result = super().call(role, payload)
                if role == "qwen":
                    value = json.loads(result["text"])
                    region = payload["geometry"]["frame"]["region_id"]
                    if value["type"] == "final" and region in {"stable", "occluded"}:
                        value.update(decision="no_change" if region == "stable" else "insufficient_data", boxes=[], limitations=["Fixture occlusion"] if region == "occluded" else [])
                        result["text"] = json.dumps(value)
                return result
        demo.runner.run(questions, self.config, self.root / "run", archive_index=index, pool_factory=Responses, synthetic=True)
        metrics.score(questions, answers, self.root / "run", self.root / "plan/plan.private.json", self.root / "score")
        result = read_json(self.root / "score/metrics.private.json")
        for condition in demo.runner.CONDITIONS:
            summary = result["summaries"]["development/all"][condition]
            self.assertEqual(summary["questions"], 5)
            self.assertEqual(summary["structured_accuracy"], .8)
            self.assertEqual(summary["building_macro_accuracy"], .8)
            self.assertEqual(summary["outcome_counts"], {"completed": 3, "abstained": 1, "error": 1})
            self.assertEqual(summary["legitimate_abstentions"], 1)
            self.assertEqual(summary["known_support_recall"], 0. if condition == "photos_only" else 1.)
        self.assertEqual(len(result["cases"]), 15)
        contrasts = {"fixed_retrieval minus photos_only", "bounded_agentic_retrieval minus fixed_retrieval",
                     "bounded_agentic_retrieval minus photos_only"}
        for comparisons in result["paired_building_differences"].values():
            self.assertEqual({r["contrast"] for r in comparisons}, contrasts)
        direct = next(r for r in result["paired_building_differences"]["development/all"]
                      if r["contrast"] == "bounded_agentic_retrieval minus photos_only")
        self.assertEqual(direct["mean_paired_difference"], 0.)
        self.assertEqual(direct["paired_confidence_intervals"]["building_macro_accuracy"]["interval"], [0., 0.])
        self.assertEqual(direct["paired_confidence_intervals"]["change_stability_macro_f1"]["interval"], [0., 0.])
        self.assertTrue(all("physical_event_f1" in r for r in result["localization"]["photos_only"]))
        self.assertEqual(result["localization_by_cohort_and_stratum"]["photos_only"]["evaluation/all"][0]["eligible_events"], 0)
        annotations = read_json(self.root / "score/annotation-diagnostics.private.json")
        self.assertEqual(annotations["access"], qa.PRIVATE)
        self.assertIn("change_proposal_precision", annotations)
        self.assertTrue((self.root / "score/reviewed-overlays.private/gallery.html").is_file())
        blind_header = (self.root / "score/blind-review.private.csv").read_text().splitlines()[0]
        self.assertNotIn("condition", blind_header)
        self.assertEqual(len(read_json(self.root / "score/blind-key.private.json")["cases"]), 15)
        summary = diagnostic.diagnose(
            self.root / "run", self.root / "diagnosis", plan=self.root / "plan/plan.private.json",
            metrics=self.root / "score/metrics.private.json")
        self.assertEqual(summary["quality_status"], "available")
        self.assertEqual(summary["reasons"]["technical_error"], 3)
        for value in summary["groups"][0]["quality"].values():
            self.assertEqual(value["legitimate_abstentions"], 1)
            self.assertEqual(value["structured_correct"], 4)
            self.assertEqual(value["change_stability"]["questions"], 3)

    def test_interrupted_run_keeps_missing_questions_in_denominator(self):
        questions, answers, index = self.approve()
        class Interrupted(demo.SyntheticPool):
            def call(self, role, payload):
                if role == "qwen" and payload["geometry"]["frame"]["region_id"] == "change":
                    raise KeyboardInterrupt("synthetic interruption")
                return super().call(role, payload)
        with self.assertRaises(KeyboardInterrupt):
            demo.runner.run(questions, self.config, self.root / "run", archive_index=index, pool_factory=Interrupted, synthetic=True)
        metrics.score(questions, answers, self.root / "run", self.root / "plan/plan.private.json", self.root / "score")
        result = read_json(self.root / "score/metrics.private.json")
        for condition in demo.runner.CONDITIONS:
            summary = result["summaries"]["development/all"][condition]
            self.assertEqual(summary["questions"], 5)
            self.assertGreater(summary["outcome_counts"].get("missing", 0), 0)
        direct = next(r for r in result["paired_building_differences"]["development/all"]
                      if r["contrast"] == "bounded_agentic_retrieval minus photos_only")
        all_conditions = result["summaries"]["development/all"]
        expected = all_conditions["bounded_agentic_retrieval"]["building_macro_accuracy"] - all_conditions["photos_only"]["building_macro_accuracy"]
        self.assertAlmostEqual(direct["mean_paired_difference"], expected)
        self.assertEqual(direct["paired_confidence_intervals"], metrics.paired_intervals(
            result["cases"], "photos_only", "bounded_agentic_retrieval"))
        diagnosis = diagnostic.diagnose(
            self.root / "run", self.root / "diagnosis", plan=self.root / "plan/plan.private.json",
            metrics=self.root / "score/metrics.private.json")
        group = diagnosis["groups"][0]
        self.assertEqual(diagnosis["quality_status"], "available")
        for pair in group["pairs"]:
            self.assertEqual(pair["status"], "incomplete_intersection")
            self.assertEqual(pair["planned_questions"], 5)
            self.assertLess(pair["matched_pairs"], 5)
            self.assertFalse(pair["identity_checked"])
            self.assertEqual(pair["matched_pairs"], sum(pair["cells"].values()))

    def test_equivalent_observation_and_archival_answer_contract(self):
        row = next(r for r in self.rows if r["task"] == "earliest_evidence")
        label = {"assessment": "earliest_presence", "observability": "unknown", "reference_answer": "Fixture",
            "earliest_observation_id": row["observations"][0]["observation_id"], "present_by": "2009", "onset": "unknown",
            "equivalent_observation_ids": [row["observations"][-1]["observation_id"]]}
        with self.assertRaisesRegex(ValueError, "preserve the same date precision"):
            qa._checked_label(row, label, Fingerprints())
        case = {**row, "task": "archival_qa"}
        label = {"assessment": "archival_fact", "observability": "unknown", "reference_answer": "Fixture archive answer",
            "supporting_evidence_ids": ["fixture-source"], "acceptable_structured_answers": [
                {"decision": "supported", "observation_ids": [], "date_interval": {"start": "2010-02", "end": "2010-03", "precision": "month", "uncertain": True}}]}
        checked = qa._checked_label(case, label, Fingerprints())
        self.assertEqual(checked["events"], [])
        self.assertTrue(metrics.structured_correct(case, checked, {"status": "completed", "answer": label["acceptable_structured_answers"][0]}))


class ControlPool(demo.SyntheticPool):
    """Equal vectors force evidence_id order. Only public messages drive replies."""
    def call(self, role, payload):
        if role == "jina":
            return super().call(role, payload)
        qid = payload["geometry"]["question_id"]
        if qid == "failure":
            return {"status": "error", "error": "synthetic request failure", "usage": {}}
        reply = super().call(role, payload)
        answer = json.loads(reply["text"])
        blocks = [b for m in payload["messages"] for b in m["content"]]
        ids = json.loads(blocks[-1]["text"])["archive_state"]["exposed_archive_evidence_ids"]
        if qid in ("window", "wrong"):
            answer["citations"].extend(ids)
            answer["boxes"] = []
            if qid == "window" and any(b.get("evidence_id") == "b-in" for b in blocks):
                answer["decision"] = "no_change"
        if qid in ("view", "absent"):
            answer.update(decision="insufficient_data", limitations=["fixture"], boxes=[],
                          observation_ids=[], date_interval=None)
        reply["text"] = json.dumps(answer)
        return reply


def comparison_cli(root, flag, binding, pool, *, options=(), run_status=1, source=None):
    """Use the actual WWW parser and handlers. Only the workers/index are synthetic."""
    from contextlib import redirect_stdout
    from functools import partial
    from io import StringIO

    www = importlib.import_module("facade_change.agentic.2026-11-15_www")
    source = source or root
    public = ["--questions", source / "public/questions.json"]
    approved = [*public, "--answers", source / "public/answers.private.json"]
    shared = ["--archive-index", source / "index/index.json", "--config", source / "config.json",
              "--protocol", source / "protocol.json", *options]
    inference = root / "inference"
    commands = [
        ("plan", [*approved, "--inventory", source / "inventory/inventory.json", *shared, flag]),
        ("run", [*public, *shared, flag, binding]),
        ("score", [*approved, "--run", inference, "--plan", root / "plan/plan.private.json"]),
        ("costs", ["--run", inference]),
        ("diagnose", ["--run", root]),
    ]
    run = partial(demo.runner.run, synthetic=True, pool_factory=pool)
    with patch.object(metrics, "plan", partial(metrics.plan, synthetic=True)), \
            patch.object(demo.runner, "run", run):
        for action, args in commands:
            out = inference if action == "run" else root / action
            if action == "diagnose":
                out = root.with_name(root.name + "-diagnosis")
            with redirect_stdout(StringIO()) as log:
                code = www.main([action, *map(str, args), "--out", str(out), "--quiet"])
            if code != (run_status if action == "run" else 0):
                raise AssertionError((action, code, log.getvalue()[:500]))
    return read_json(out / "diagnosis.private.json")


class DiagnosticControlsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    @staticmethod
    def inputs(root, *, alternative=False, twins=False):
        from PIL import Image

        _, package, config = demo.fixture(root / "fixture")
        write_json(root / "config.json", config)
        source = read_json(root / "fixture/candidates/candidates.json")
        questions, decisions = [], []
        for region, qid, name in (
            ("change", "window", "b-in"), ("overlap", "wrong", "b-in"),
            ("stable", "view", "other-view"), ("occluded", "absent", "missing"),
            ("missing", "short", "doc-short"), ("error", "text", "doc-full"),
            ("unsupported", "failure", "failed-request"),
        ):
            row = next(r for r in source["candidates"] if r["region_id"] == region)
            row.update(question_id=qid, question="Что   не изменилось с 2009 по 2015?")
            label = {"assessment": "confirmed_stability", "observability": "visible",
                     "reference_answer": "NEVER_SEND_REFERENCE", "events": [],
                     "archival_stratum": True, "archival_status": "verified_useful",
                     "supporting_evidence_ids": [name]}
            if qid == "window":
                label["search_needed"] = True
                if alternative:
                    label.update(supporting_evidence_ids=["b-in", "c-copy"], oracle_evidence_id="b-in")
            if qid in ("text", "short"):
                row.update(task="archival_qa", question="Что сообщает документ?")
                label.update(assessment="archival_fact", acceptable_structured_answers=[
                    {"decision": "supported", "observation_ids": [], "date_interval": None}])
                start = 0 if qid == "text" else 60
                label["supporting_text_spans"] = {name: [start, start + 5]}
            questions.append(row)
            decisions.append({"question_id": qid, "expected_revision": 0, "reviewer": "synthetic",
                              "status": "approved", "private_notes": "NEVER_SEND_NOTES", "label": label})
        candidates = root / "candidates.json"
        write_json(candidates, {**source, "candidates": questions})
        write_json(root / "audit.json", {"kind": "www_exposure_audit", "buildings": [
            {"building_id": b, "cohort": "development", "reason": "synthetic"}
            for b in sorted({r["building_id"] for r in questions})]})
        curation.inventory(root / "fixture/inputs/histories", root / "inventory",
                           candidates_path=candidates, exposure_path=root / "audit.json")
        data = read_json(package)
        photo, = data["records"]

        def asset(number):
            image = package.parent / f"photo-{number}.png"
            Image.new("RGB", (10, 10), (40, 20, number)).save(image)
            return {**photo["assets"][0], "sha256": sha256(image), "path": image.name}

        outside = {**photo, "evidence_id": "a-old", "assets": [asset(1)],
                   "observation_date": {**photo["observation_date"], "start": "2005", "end": "2005"}}
        inside = {**photo, "evidence_id": "b-in", "publication_date": "2019", "available_at": "2019",
                  "assets": [asset(2)], "source_text": None, "publisher": None}
        doc = {**photo, "record_type": "document", "title": "Title", "publisher": None,
               "assets": [], "access_status": "metadata_only", "source_text": "proof" + "." * 55 + "proof"}
        data["records"] = [
            outside, inside, {**inside, "evidence_id": "c-copy"}, {**doc, "evidence_id": "d-doc"},
            {**inside, "evidence_id": "z-tail", "assets": [], "access_status": "metadata_only"},
            {**photo, "evidence_id": "other-view", "building_id": "b2", "view_id": "elsewhere",
             "assets": [asset(3)]},
            {**doc, "evidence_id": "doc-short", "building_id": "b4", "view_id": "b4-view"},
            {**doc, "evidence_id": "doc-full", "building_id": "b5", "view_id": "b5-view"},
            {**photo, "evidence_id": "failed-request", "building_id": "b6", "view_id": "b6-view",
             "assets": [asset(4)]},
        ]
        if twins:
            path = package.parent / "twins.png"
            Image.new("RGB", (10, 10), (76, 21, 13)).save(path)
            twin = {**photo["assets"][0], "path": path.name, "sha256": sha256(path)}
            data["records"].extend({**inside, "evidence_id": key, "assets": [twin]}
                                   for key in ("aa1", "aa2"))
            if twins == "different":
                data["records"][-1]["assets"] = [asset(9)]
        write_json(package.parent / "diagnostic.json", data)
        imported = demo.archive.import_archive(package.parent / "diagnostic.json", root / "archive")
        for decision in decisions:
            decision["label"]["archive_corpus_sha256"] = imported["corpus_sha256"]
        write_json(root / "decisions.json", {"candidate_sha256": sha256(candidates), "decisions": decisions})
        qa.review(candidates, root / "decisions.json", root / "review", reviewed_gallery_only=True)
        qa.export(root / "review/reviewed.json", root / "public")
        demo.archive.index_archive(root / "archive/corpus.json", config, root / "index",
                                   text_chars=40, synthetic=True, pool_factory=ControlPool)

    @staticmethod
    def example(root, k=1, images=1, *, twins=False, distinct=False):
        root = Path(root).resolve()
        DiagnosticControlsTest.inputs(root, twins=twins)
        write_json(root / "protocol.json", {"max_archive_records": k, "max_archive_images": images})
        options = ["--distinct-photos"] if distinct else []
        # Hold the answer fixed in the display experiment. The earlier control
        # deliberately changes its verdict when a particular image is present.
        pool = demo.SyntheticPool if twins else ControlPool
        return comparison_cli(root, "--diagnostic", root / "plan" / demo.runner.controls.BINDING,
                              pool, options=options, run_status=0 if twins else 1)

    def test_distinct_photos_within_returned_k(self):
        plus = demo.runner.controls.PLUS
        results = []
        for name, k, cap, twins, pixels in (
                ("original", 3, 2, True, ["aa1", "aa2"]),
                ("distinct", 3, 2, True, ["aa1", "b-in"]),
                ("two", 2, 2, True, ["aa1"]),
                ("zero", 3, 0, True, []),
                ("different", 3, 2, "different", ["aa1", "aa2"])):
            root = self.root / name
            report = self.example(root, k, cap, twins=twins, distinct=name != "original")
            case, = [r for r in report["cases"]
                     if r["condition"] == plus and r["question_id"] == "window"]
            folder = root / "inference/questions/window" / plus
            ids = ["aa1", "aa2", "b-in"][:k]
            self.assertEqual(case["returned_ids"], ids)
            self.assertEqual(case["verified_delivery"], "yes" if "b-in" in pixels else "no")
            self.assertEqual(case["hit_at_k"], "yes" if "b-in" in ids else "no")
            self.assertEqual(case["first_known_rank"], 3)
            call, = (folder / "calls").glob("*-qwen.json")
            saved = read_json(call)
            self.assertEqual(saved["response"]["status"], "ok")
            blocks = saved["request"]["messages"][2]["content"][1:]
            metadata = [json.loads(b["text"]) for b in blocks if b["type"] == "text"]
            self.assertEqual([m["evidence_id"] for m in metadata], ids)
            images = [b for b in blocks if b["type"] == "image"]
            self.assertEqual([b["evidence_id"] for b in images], pixels)
            self.assertEqual(len({sha256(b["path"]) for b in images}),
                             1 if name == "original" else len(images))
            if name != "different":
                row, = [r for r in report["evidence"] if r["condition"] == plus
                        and r["question_id"] == "window" and r["evidence_id"] == "aa2"]
                reason = {"original": None, "zero": "archive_image_limit"}.get(
                    name, "duplicate_display_file")
                self.assertEqual(row["image_omission_reason"], reason)
                self.assertEqual(row["image"], "yes" if name == "original" else "no")
                answer = json.loads(saved["response"]["text"])
                self.assertEqual(row["cited"], diagnostic.state("aa2" in answer["citations"]))
                self.assertEqual(row["cited"], "no")
            tool = read_json(folder / "retrieval-01.json")
            contract = read_json(root / "inference/contract.json")
            self.assertEqual("diagnostic_display" in contract, name != "original")
            scores = read_json(root / "score/metrics.private.json")["cases"]
            results.append((tool["result"]["matches"], tool["arguments"], contract["protocol"],
                            contract["budgets"], len(list(folder.glob("calls/*-jina.json"))),
                            saved["response"]["text"], [r["correct"] for r in scores]))
        self.assertEqual(results[0], results[1])
        old = self.root / "original"
        with self.assertRaisesRegex(ValueError, "differ from the frozen plan"):
            demo.runner.run(
                old / "public/questions.json", read_json(old / "config.json"), self.root / "stale",
                archive_index=old / "index/index.json", protocol=read_json(old / "protocol.json"),
                diagnostic=old / "plan" / demo.runner.controls.BINDING, distinct_photos=True,
                synthetic=True, pool_factory=ControlPool, resume_from=old / "inference")

    def test_scored_controls(self):
        root = self.root / "example"
        report = self.example(root)
        b, plus, oracle = demo.runner.controls.MODES
        summary = report["summary"]
        self.assertEqual((summary["quality_status"], summary["trace_status"]), ("available", "available"))
        group, = summary["groups"]
        self.assertEqual(set(group["quality"]), {b, plus, oracle})
        self.assertEqual(group["quality"][oracle]["questions"], 7)
        self.assertEqual(group["quality"][oracle]["independent_buildings"], 6)
        self.assertEqual(group["support"][oracle]["unavailable_reasons"], {
            "missing_source": 1, "different_building_or_view": 1, "supporting_text_outside_excerpt": 1})
        self.assertNotIn("hit_at_k", group["support"][oracle])
        conditional = group["support"][oracle]["given_verified_delivery"]
        self.assertEqual((conditional["structured_correct"], conditional["questions"]), (2, 3))
        self.assertEqual(conditional["building_macro_accuracy"], .75)
        self.assertEqual(group["support"][plus]["hit_at_k_denominator"], 5)
        self.assertEqual(group["support"][plus]["hit_questions"], 5)
        self.assertEqual(group["support"][plus]["verified_deliveries"], 3)
        self.assertEqual(group["support"][b]["hit_questions"], 3)
        self.assertEqual(group["support"][b]["building_macro_hit_at_k"], .75)
        self.assertEqual(group["support"][b]["hit_at_k"], .6)
        self.assertEqual(len(report["pairs"]), 3)
        self.assertEqual([p["contrast"] for p in report["pairs"]],
                         [f"{plus} minus {b}", f"{oracle} minus {b}", f"{oracle} minus {plus}"])
        self.assertEqual({r["condition"] for r in report["searches"]}, {b, plus})
        cases = {(r["question_id"], r["condition"]): r for r in report["cases"]}
        for mode, rank, hit, name, delivered in (
                (b, 2, "no", "a-old", "no"), (plus, 1, "yes", "b-in", "yes")):
            row = cases["window", mode]
            self.assertEqual((row["first_known_rank"], row["hit_at_k"]), (rank, hit))
            self.assertEqual((row["returned_ids"], row["verified_delivery"]), ([name], delivered))
            self.assertEqual(row["search_needed"], "yes")
        self.assertEqual(cases["wrong", plus]["search_needed"], "unknown")
        for mode in (plus, oracle):
            wrong = cases["wrong", mode]
            self.assertEqual((wrong["support_cited"], wrong["verified_delivery"], wrong["correct"]),
                             ("yes", "yes", False))
            self.assertEqual(wrong["claim_support"], "unreviewed")
        for mode in (b, plus, oracle):
            self.assertEqual(cases["failure", mode]["verified_delivery"], "unknown")
            self.assertTrue(cases["failure", mode]["technical_error"])
            text = cases["text", mode]
            self.assertEqual((text["verified_delivery"], text["support_cited"]), ("yes", "yes"))
        for mode in (plus, oracle):
            photo = cases["window", mode]
            self.assertEqual((photo["verified_delivery"], photo["support_cited"]), ("yes", "yes"))
        self.assertEqual(cases["window", oracle]["hit_at_k"], "not_applicable")
        self.assertIsNone(cases["window", oracle]["first_known_rank"])
        self.assertEqual(cases["absent", plus]["hit_at_k"], "unknown")
        self.assertEqual(cases["short", plus]["verified_delivery"], "no")
        self.assertEqual(cases["short", plus]["support_cited"], "yes")
        blind = read_json(root / "score/blind-review.private.json")
        failed = [r for r in blind["cases"] if r["execution_status"] == "error"]
        self.assertEqual([r["evidence"] for r in failed], [[], [], []])
        candidates = {r["evidence_id"]: r for r in report["candidates"]
                      if r["condition"] == plus and r["question_id"] == "window"}
        old = candidates["a-old"]
        self.assertEqual((old["eligible"], old["known_support"], old["policy_exclusion"]),
                         ("yes", "unknown", "outside_observation_window"))
        self.assertEqual(candidates["d-doc"]["policy_exclusion"], "source_type")
        self.assertEqual(candidates["b-in"]["base_rank"], 2)
        self.assertEqual(candidates["b-in"]["rank"], 1)
        self.assertTrue(all(candidates[k]["eligible"] == "yes" for k in ("a-old", "b-in")))
        self.check_calls(root)

    def check_calls(self, root):
        b, plus, oracle = demo.runner.controls.MODES
        costs = read_json(root / "costs/costs.private.json")["conditions"]
        self.assertEqual(costs[oracle]["roles"]["jina"]["requests"], 0)
        self.assertEqual(costs[oracle]["retrieval_calls"], 0)
        questions = root / "inference/questions"
        folder = questions / "window"
        requests = {}
        for mode in (b, plus, oracle):
            path, = (folder / mode / "calls").glob("*-qwen.json")
            requests[mode] = read_json(path)["request"]
            self.assertEqual(requests[mode]["messages"][:2], requests[b]["messages"][:2])
            for key in ("max_images", "max_input_tokens", "max_new_tokens"):
                self.assertEqual(requests[mode][key], requests[b][key])
        private_hashes = (sha256(root / "plan/run.json"), sha256(root / "public/answers.private.json"),
                          sha256(root / "archive/corpus.json"))
        for path in questions.glob("*/*/calls/*.json"):
            request = json.dumps(read_json(path)["request"]).lower()
            for word in ("never_send", "oracle", "selection_sha256", "verified_useful",
                         "supporting_evidence", "search_needed", "confirmed_stability", "text_span",
                         "archive_corpus_sha256", *private_hashes):
                self.assertNotIn(word, request)
        self.assertNotIn("b-in", json.dumps(requests[b]))
        for mode in (b, plus):
            for path in (folder / mode / "calls").glob("*-jina.json"):
                self.assertNotIn("b-in", json.dumps(read_json(path)["request"]))
        self.assertEqual(requests[oracle]["messages"][2], requests[plus]["messages"][2])
        for mode in (b, plus):
            for path in questions.glob(f"*/{mode}/exposure.json"):
                exposure = read_json(path)
                tool, = exposure["tools"]
                self.assertEqual([m["evidence_id"] for m in tool["result"]["matches"]],
                                 [k for k, r in exposure["evidence"].items() if r["origin"] == "archive"])
            calls = sorted((folder / mode / "calls").glob("*-jina.json"))
            photo = read_json(calls[1])["request"]["image_paths"]
            self.assertEqual(photo, [requests[mode]["messages"][1]["content"][-1]["path"]])
        self.assertFalse(any((folder / oracle).glob("retrieval-*")))
        self.assertFalse(any("answers.private" in k for k in read_json(root / "inference/input_hashes.json")))

    def test_title_only_and_copies_do_not_extend_k(self):
        root = self.root / "capped"
        report = self.example(root, k=2, images=1)
        b, plus, oracle = demo.runner.controls.MODES
        cases = {r["condition"]: r for r in report["cases"] if r["question_id"] == "window"}
        self.assertEqual(cases[b]["returned_ids"], ["a-old", "b-in"])
        self.assertEqual((cases[b]["hit_at_k"], cases[b]["support_cited"],
                          cases[b]["verified_delivery"]), ("yes", "yes", "no"))
        row, = [r for r in report["evidence"] if r["question_id"] == "window"
                and r["condition"] == b and r["evidence_id"] == "b-in"]
        self.assertEqual((row["photo_title"], row["image"], row["image_omission_reason"]),
                         ("yes", "no", "archive_image_limit"))
        path, = (root / "inference/questions/window" / b / "calls").glob("*-qwen.json")
        blocks = read_json(path)["request"]["messages"][2]["content"]
        second = json.loads(blocks[-1]["text"])
        self.assertEqual((second["evidence_id"], second["image_exposed"], second["source_excerpt"]),
                         ("b-in", False, "Explicit synthetic source"))
        self.assertEqual(cases[plus]["returned_ids"], ["b-in", "c-copy"])
        self.assertEqual(cases[plus]["unique_returned"], 1)
        self.assertEqual(cases[plus]["known_eligible_supports"], 1)
        self.assertEqual(cases[plus]["retrieved_supports"], 1)
        self.assertEqual(cases[plus]["verified_supports"], 1)
        self.assertEqual(cases[oracle]["verified_delivery"], "yes")

    def test_zero_image_cap_blocks_oracle_and_missing_requests_stay_unknown(self):
        root = self.root / "text-only"
        report = self.example(root, images=0)
        _, plus, oracle = demo.runner.controls.MODES
        cases = {(r["question_id"], r["condition"]): r for r in report["cases"]}
        self.assertEqual(cases["window", oracle]["control_unavailable"], "archive_image_limit")
        self.assertEqual(cases["window", oracle]["qwen_calls_logged"], 0)
        self.assertEqual(cases["window", plus]["verified_delivery"], "no")
        self.assertEqual(cases["text", oracle]["verified_delivery"], "yes")
        path, = (root / "inference/questions/text" / oracle / "calls").glob("*-qwen.json")
        path.unlink()
        out = self.root / "partial"
        summary = diagnostic.diagnose(root, out)
        self.assertEqual((summary["trace_status"], summary["quality_status"]), ("partial", "available"))
        case, = [r for r in read_json(out / "diagnosis.private.json")["cases"]
                 if r["question_id"] == "text" and r["condition"] == oracle]
        self.assertEqual(case["verified_delivery"], "unknown")
        self.assertTrue(case["correct"])

    def test_private_changes_and_frozen_contract(self):
        root = self.root / "original"
        self.example(root)
        runner = demo.runner
        b, plus, oracle = runner.controls.MODES
        config = read_json(root / "config.json")
        options = dict(archive_index=root / "index/index.json", synthetic=True,
                       protocol=read_json(root / "protocol.json"))
        for variant in ("answer", "selection"):
            new = self.root / variant
            review = read_json(root / "decisions.json")
            label = review["decisions"][0]["label"]
            if variant == "answer":
                label.update(reference_answer="DIFFERENT_PRIVATE_ANSWER", search_needed=False)
            else:
                label.update(supporting_evidence_ids=["b-in", "c-copy"], oracle_evidence_id="c-copy")
            self.freeze(new, review=review)
            questions = new / "public/questions.json"
            answers = new / "public/answers.private.json"
            binding = new / "plan" / runner.controls.BINDING
            before = root / "inference"
            after = new / "inference"
            inference = dict(**options, diagnostic=binding, pool_factory=ControlPool)
            runner.run(questions, config, after, **inference)
            for mode in (b, plus):
                logs = [read_json(p / "questions/window" / mode / "retrieval-01.json")
                        for p in (before, after)]
                self.assertEqual(logs[0]["arguments"], logs[1]["arguments"])
                for key in ("ranking", "matches", "excluded", "policy_excluded", "policy"):
                    self.assertEqual(logs[0]["result"].get(key), logs[1]["result"].get(key))
            if variant == "selection":
                result = read_json(after / "questions/window" / oracle / "result.json")
                self.assertIn("c-copy", result["exposed_evidence_ids"])
                with self.assertRaisesRegex(ValueError, "Resume .*changed"):
                    runner.run(questions, config, new / "resume", resume_from=before, **inference)
                with self.assertRaisesRegex(ValueError, "binding differs"):
                    metrics.score(questions, answers, before, new / "plan/plan.private.json", new / "score")
            else:
                with self.assertRaisesRegex(ValueError, "different frozen plan"):
                    metrics.score(questions, answers, before, new / "plan/plan.private.json", new / "score")
            with self.assertRaisesRegex(ValueError, "differ from the frozen plan"):
                runner.run(questions, config, new / "bad-policy",
                           **{**inference, "protocol": {"max_archive_records": 2}})
            write_json(binding, {})
            with self.assertRaisesRegex(ValueError, "Hash mismatch"):
                runner.run(questions, config, new / "tampered", **inference)

    def freeze(self, target, *, review=None, index=None):
        source = self.root / "original"
        public = source / "public"
        if review is not None:
            target.mkdir()
            write_json(target / "decisions.json", review)
            qa.review(source / "candidates.json", target / "decisions.json", target / "review",
                      reviewed_gallery_only=True)
            public = target / "public"
            qa.export(target / "review/reviewed.json", public)
            self.assertEqual(sha256(public / "questions.json"), sha256(source / "public/questions.json"))
        metrics.plan(public / "questions.json", public / "answers.private.json",
                     source / "inventory/inventory.json", read_json(source / "config.json"), target / "plan",
                     archive_index=index or source / "index/index.json", protocol=read_json(source / "protocol.json"),
                     diagnostic=True, synthetic=True)

    def two_plans(self):
        original, revised = self.root / "original", self.root / "revised"
        self.example(original)
        review = read_json(original / "decisions.json")
        label = next(d["label"] for d in review["decisions"] if d["question_id"] == "text")
        label["acceptable_structured_answers"][0]["date_interval"] = {
            "start": "2009", "end": "2009", "precision": "year", "uncertain": False}
        self.freeze(revised, review=review)
        binding = demo.runner.controls.BINDING
        self.assertEqual(sha256(original / "plan" / binding), sha256(revised / "plan" / binding))
        self.assertNotEqual(sha256(original / "public/answers.private.json"),
                            sha256(revised / "public/answers.private.json"))
        return original, revised

    def execute(self, plan, out, resume=None):
        source = self.root / "original"

        def pool(*args, **kwargs):
            links = read_json(out / "input_hashes.json")
            manifest = plan / "plan/run.json"
            self.assertEqual(links[str(manifest)], sha256(manifest))
            return ControlPool(*args, **kwargs)

        demo.runner.run(plan / "public/questions.json", read_json(source / "config.json"), out,
                        archive_index=source / "index/index.json", protocol=read_json(source / "protocol.json"),
                        diagnostic=plan / "plan" / demo.runner.controls.BINDING, resume_from=resume,
                        synthetic=True, pool_factory=pool)

    def stop_before_failure(self, plan, exception):
        original = demo.runner._condition
        out = self.root / exception.__name__

        def stop(question, *args, **kwargs):
            if question["question_id"] == "failure":
                raise exception("synthetic stop")
            return original(question, *args, **kwargs)

        with patch.object(demo.runner, "_condition", side_effect=stop), self.assertRaises(exception):
            self.execute(plan, out)
        return out

    def assess(self, plan, run, tag, *, saved_metrics=None):
        frozen = plan / "plan/plan.private.json"
        if saved_metrics is None:
            out = self.root / (tag + "-metrics")
            metrics.score(plan / "public/questions.json", plan / "public/answers.private.json", run, frozen, out)
            saved_metrics = out / "metrics.private.json"
        audit = self.root / (tag + "-audit")
        diagnostic.diagnose(run, audit, plan=frozen, metrics=saved_metrics)
        return read_json(audit / "diagnosis.private.json")

    def test_changed_scoring_key_blocks_resume(self):
        original, revised = self.two_plans()
        with self.assertRaisesRegex(ValueError, "different frozen plan"):
            self.execute(revised, revised / "resume", original / "inference")
        self.assertFalse((revised / "resume").exists())
        self.execute(revised, revised / "fresh")
        for mode in demo.runner.controls.MODES[:2]:
            path = Path("questions/text") / mode / "retrieval-01.json"
            before, after = (read_json(root / path) for root in (original / "inference", revised / "fresh"))
            self.assertEqual(before["arguments"], after["arguments"])
            for key in ("ranking", "matches", "policy", "policy_excluded"):
                self.assertEqual(before["result"].get(key), after["result"].get(key))

    def test_terminal_runs_keep_original_plan(self):
        original, revised = self.two_plans()
        for error, status in ((KeyboardInterrupt, "interrupted"), (RuntimeError, "failed")):
            with self.subTest(status=status):
                run = self.stop_before_failure(original, error)
                self.assertEqual(read_json(run / "run.json")["status"], status)
                report = self.assess(original, run, status)
                self.assertEqual(report["summary"]["quality_status"], "available")
                self.assertEqual(report["summary"]["trace_status"], "partial")
                self.assertEqual([r["correct"] for r in report["cases"] if r["question_id"] == "text"],
                                 [True] * 3)
                with self.assertRaisesRegex(ValueError, "different frozen plan"):
                    self.assess(revised, run, status + "-wrong")
                with self.assertRaisesRegex(ValueError, "different frozen plan"):
                    self.execute(revised, revised / status, run)
                wrong = self.assess(revised, run, status + "-revised",
                                    saved_metrics=self.root / (status + "-metrics/metrics.private.json"))
                self.assertEqual(wrong["summary"]["quality_status"], "incompatible")
                self.assertIn("different_diagnostic_plan", wrong["summary"]["reasons"])
                self.assertEqual(wrong["summary"]["trace_status"], "partial")
                self.assertFalse(wrong.get("pairs"))
                self.assertTrue(all(r["correct"] is None and r["verified_delivery"] == "unknown"
                                    for r in wrong["cases"]))

    def test_same_plan_continuation_preserves_costs(self):
        original = self.root / "original"
        self.example(original)
        partial = self.stop_before_failure(original, KeyboardInterrupt)
        after = self.root / "continuation"
        self.execute(original, after, partial)
        report = self.assess(original, after, "continued")
        self.assertEqual((report["summary"]["quality_status"], report["summary"]["trace_status"]),
                         ("available", "available"))
        self.assertEqual([r["correct"] for r in report["cases"] if r["question_id"] == "text"], [True] * 3)
        cached = [r for r in report["costs"] if r["reused_result"]]
        self.assertEqual(len(cached), 15)
        for row in cached:
            previous = partial / "questions" / row["question_id"] / row["condition"] / "result.json"
            self.assertEqual(row["source_costs"], read_json(previous)["costs"])
            self.assertEqual((row["retrieval_calls"], row["result_cache_hits"]), (0, 1))
            self.assertTrue(all(role["requests"] == 0 for role in row["roles"].values()))

    def test_missing_plan_link_preserves_trace(self):
        original = self.root / "original"
        baseline = self.example(original)
        for variant in ("missing", "damaged", "unbound", "no-manifest-link"):
            with self.subTest(variant=variant):
                run = self.root / variant
                shutil.copytree(original / "inference", run)
                links = run / "input_hashes.json"
                if variant == "damaged":
                    write_json(links, {})
                else:
                    record = read_json(run / "run.json")
                    if variant == "no-manifest-link":
                        values = read_json(links)
                        del values[str(original / "plan/run.json")]
                        write_json(links, values)
                        record["artifact_sha256"]["input_hashes.json"] = sha256(links)
                    else:
                        del record["artifact_sha256"]["input_hashes.json"]
                    write_json(run / "run.json", record)
                    if variant == "missing":
                        links.unlink()
                with self.assertRaises((FileNotFoundError, ValueError)):
                    self.execute(original, self.root / (variant + "-resume"), run)
                with self.assertRaises((FileNotFoundError, ValueError)):
                    self.assess(original, run, variant + "-score")
                report = self.assess(original, run, variant,
                                     saved_metrics=original / "score/metrics.private.json")
                self.assertEqual(report["summary"]["trace_status"], "available")
                self.assertNotEqual(report["summary"]["quality_status"], "available")
                if variant != "damaged":
                    self.assertIn("missing_diagnostic_plan_link", report["summary"]["reasons"])
                self.assertEqual(report["calls"], baseline["calls"])
                self.assertFalse(report.get("pairs"))
                self.assertTrue(all(r["correct"] is None and r["verified_delivery"] == "unknown"
                                    for r in report["cases"]))

    def reject_replacement(self, name):
        source, changed = self.root / "original", self.root / "replacement"
        self.inputs(source, alternative=name == "c-copy")
        write_json(source / "protocol.json", {"max_archive_records": 1, "max_archive_images": 1})
        config = read_json(source / "config.json")
        reviewed = sha256(source / "archive/corpus.json")
        decisions = read_json(source / "decisions.json")["decisions"]
        self.assertTrue(all(d["label"]["archive_corpus_sha256"] == reviewed for d in decisions))
        self.assertNotIn(reviewed, (source / "public/questions.json").read_text())
        self.freeze(source)
        binding = read_json(source / "plan" / demo.runner.controls.BINDING)
        self.assertEqual(binding["window"]["evidence_id"], "b-in")
        self.assertEqual(binding["text"]["text_span"], [0, 5])

        shutil.copytree(source / "fixture", changed / "fixture")
        path = changed / "fixture/diagnostic.json"
        data = read_json(path)
        records = {row["evidence_id"]: row for row in data["records"]}
        if name == "doc-full":
            body = records[name]["source_text"]
            self.assertEqual(body[:5], "proof")
            records[name]["source_text"] = "noise" + body[5:]
        else:
            records[name]["assets"] = records["a-old"]["assets"]
        write_json(path, data)
        demo.archive.import_archive(path, changed / "archive")
        demo.archive.index_archive(changed / "archive/corpus.json", config, changed / "index",
                                   text_chars=40, synthetic=True, pool_factory=ControlPool)
        old, new = (read_json(p / "archive/record_hashes.json") for p in (source, changed))
        self.assertEqual(old.keys(), new.keys())
        self.assertEqual([k for k in old if old[k] != new[k]], [name])
        with self.assertRaisesRegex(ValueError, "Reviewed support .* corpus hashes differ"):
            self.freeze(changed, index=changed / "index/index.json")
        self.assertFalse((changed / "plan").exists())

    def test_replaced_document_rejected(self):
        self.reject_replacement("doc-full")

    def test_replaced_photo_rejected(self):
        self.reject_replacement("b-in")

    def test_replaced_alternative_rejected(self):
        self.reject_replacement("c-copy")

    def test_missing_review_provenance_stays_unknown(self):
        original, legacy = self.root / "original", self.root / "legacy"
        baseline = self.example(original)
        review = read_json(original / "decisions.json")
        for row in review["decisions"]:
            if row["question_id"] in ("text", "window"):
                del row["label"]["archive_corpus_sha256"]
                row["label"]["known_support_exhaustive"] = True
        self.freeze(legacy, review=review)
        self.execute(legacy, legacy / "inference")
        report = self.assess(legacy, legacy / "inference", "legacy")
        self.assertEqual(report["summary"]["quality_status"], "available")
        b, plus, oracle = demo.runner.controls.MODES
        cases = {(r["question_id"], r["condition"]): r for r in report["cases"]}
        for qid in ("text", "window"):
            self.assertEqual(cases[qid, oracle]["control_unavailable"], "missing_review_provenance")
            self.assertEqual(cases[qid, oracle]["qwen_calls_logged"], 0)
            for mode in (b, plus, oracle):
                row = cases[qid, mode]
                self.assertIsNone(row["known_eligible_supports"])
                self.assertIsNone(row["known_support_exhaustive"])
                self.assertEqual((row["verified_delivery"], row["support_cited"]), ("unknown", "unknown"))
                self.assertEqual(row["hit_at_k"], "not_applicable" if mode == oracle else "unknown")
            for table in ("evidence", "candidates"):
                rows = [r for r in report[table] if r["question_id"] == qid]
                self.assertEqual({r["known_support"] for r in rows}, {"unknown"})
        self.assertEqual(cases["window", plus]["search_needed"], "yes")
        self.assertEqual(cases["wrong", plus]["verified_delivery"], "yes")
        self.assertEqual(report["searches"], baseline["searches"])
        group, = report["summary"]["groups"]
        self.assertEqual(group["support"][plus]["hit_at_k_denominator"], 3)

    def test_public_scope_and_capture_precision(self):
        control = demo.runner.controls
        q = {"task": "earliest_evidence", "task_dates": ["2009", "2015"], "building_id": "b1",
             "knowledge_cutoff": "2026-11-15", "question": "Есть ли  фото не позднее  2001?"}
        old = {"record_type": "image", "observation_date": {
            "start": "2000", "end": "2000", "precision": "year"}, "publication_date": "2011"}
        policy = control.query_policy(q, 500)
        self.assertIsNone(policy["observation_window"])
        self.assertEqual(policy["query"], "Есть ли фото не позднее 2001? | b1")
        self.assertIsNone(control.policy_exclusion(old, policy))
        q.update(task="archival_qa", question="Публиковались ли данные за предыдущие годы?")
        self.assertIsNone(control.policy_exclusion(old, control.query_policy(q, 500)))
        q.update(task="temporal_change", task_dates=["2009-11-02", "2015-05-01"])
        policy = control.query_policy(q, 500)
        self.assertEqual(control.policy_exclusion(old, policy), "outside_observation_window")
        for start, end in (("2009", "2009"), ("2015-05", "2015-05"), ("2008", "2010")):
            photo = {**old, "observation_date": {"start": start, "end": end}}
            self.assertIsNone(control.policy_exclusion(photo, policy))
        with self.assertRaisesRegex(ValueError, "scope"):
            control.query_policy(q, 10)


class WWWToolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tools = importlib.import_module("facade_change.agentic.2026-12-21_www_tools")
        questions, self.package, self.config = demo.fixture(self.root / "source")
        self.q = demo.runner.public_questions(questions)["questions"][1]

    def test_registered_pixels_support_and_coordinates(self):
        import numpy as np
        from PIL import Image

        row = self.q["observations"][0]
        shape = tuple(self.q["frame"]["shape"])
        image, mask = self.root / "black.png", self.root / "support.png"
        Image.new("RGB", shape[::-1], 0).save(image)
        support = np.ones(shape, dtype=np.uint8)
        support[1, 2] = 0
        Image.fromarray(support).save(mask)
        row.update(rgb_path=str(image), rgb_sha256=sha256(image), support_path=str(mask),
                   support_sha256=sha256(mask))
        protocol = demo.runner.PROTOCOL
        prepared, local, common, _ = demo.runner._prepare(self.q, None, Fingerprints(), protocol)
        timeline = self.tools.get_timeline(self.q, prepared, protocol)
        self.assertEqual(timeline["required_dates"], self.q["task_dates"])
        self.assertEqual([r["precision"] for r in timeline["observations"]], ["year", "year"])
        key = row["observation_id"]
        action = {"type": "crop_image", "region_id": self.q["region_id"],
                  "coordinate_system": "region_crop_pixels", "observation_id": key,
                  "bbox_xyxy": [2, 1, 7, 4]}
        result, blocks = self.tools.region_result(self.q, local, action, self.root)
        self.assertEqual(result["crop_to_region"], [[1, 0, 2], [0, 1, 1], [0, 0, 1]])
        for block, expected, record in zip(blocks, (image, mask), result["files"]):
            self.assertEqual(sha256(block["path"]), record["sha256"])
            with Image.open(block["path"]) as got, Image.open(expected) as source:
                np.testing.assert_array_equal(np.asarray(got) != 0,
                                              np.asarray(source)[1:4, 2:7] != 0)
        self.assertEqual(result["common_pixels"], 14)
        for wrong in ({"bbox_xyxy": [0, 0, 11, 1]}, {"bbox_xyxy": [0, 1, 0, 2]},
                      {"bbox_xyxy": [False, 1, 2, 3]}, {"region_id": "other"},
                      {"coordinate_system": "observation_native"}, {"observation_id": "other"},
                      {"path": "/untrusted"}):
            with self.assertRaises(ValueError):
                self.tools.region_inputs(self.q, local, {**action, **wrong})
        del action["observation_id"]
        for kind in ("compare_regions", "check_visibility"):
            action.update(type=kind, observation_ids=prepared["compared_observations"])
            result, blocks = self.tools.region_result(self.q, local, action, self.root)
            self.assertEqual(result["occlusion"], "unknown")
            self.assertEqual(result["common_pixels"], int(common[1:4, 2:7].sum()))
            with Image.open(blocks[1]["path"]) as got, Image.open(
                    local[action["observation_ids"][1]]["image_path"]) as source:
                np.testing.assert_array_equal(np.asarray(got), np.asarray(source)[1:4, 2:7])
            with Image.open(blocks[-1]["path"]) as got:
                np.testing.assert_array_equal(np.asarray(got) > 0, common[1:4, 2:7])

    def test_open_only_returned_authorized_content(self):
        package = read_json(self.package)
        original, = package["records"]
        package["records"].append({**original, "evidence_id": "copy"})
        write_json(self.package, package)
        demo.archive.import_archive(self.package, self.root / "archive")
        demo.archive.index_archive(self.root / "archive/corpus.json", self.config,
                                   self.root / "index", synthetic=True,
                                   pool_factory=demo.SyntheticPool)
        search = demo.archive.ArchiveSearch(self.root / "index/index.json", self.config,
                                            Fingerprints(), synthetic=True)
        evidence = {}
        q = self.q
        worker = demo.SyntheticPool({})
        result = search.search(q, q["question"], None, worker, 2)
        filtered, metadata = self.tools.search_archive(search, q, result, 2)
        self.assertEqual(len(metadata["candidates"]), 2)
        self.assertNotIn("source_text", json.dumps(metadata))
        ids = [r["evidence_id"] for r in filtered["matches"]]
        returned = {k: (q["question_id"], digest(search.records[k])) for k in ids}

        def source(key, question=q):
            return self.tools.open_source(search, question, key, returned, evidence, 1,
                                          demo.runner._expose_archive)

        with self.assertRaises(ValueError):
            source("foreign")
        for change in ({"question_id": "other"}, {"view_id": "other"},
                       {"question": "Не ищи в архиве."}, {"question": "Без архивных фото."},
                       {"task": "temporal_change", "question": "Don’t use the archive."},
                       {"task": "earliest_evidence", "question": "Without using the archive."}):
            with self.assertRaises(ValueError):
                source(ids[0], {**q, **change})
        record = search.records[ids[0]]
        for change in ({"available_at": "2099"}, {"access_status": "blocked"},
                       {"rights": {"statement": "restricted"}},
                       {"rights": {"statement": "Display not permitted"}},
                       {"rights": {"statement": None}}):
            with patch.dict(record, change):
                with patch.dict(returned, {ids[0]: (q["question_id"], digest(record))}):
                    with self.assertRaises(ValueError):
                        source(ids[0])
        selected, blocks = source(ids[0])
        self.assertEqual(selected["image_sha256"], sha256(blocks[-1]["path"]))
        omitted, blocks = source(ids[1])
        self.assertEqual((omitted["reason"], blocks), ("duplicate_display_file", []))
        self.assertEqual(list(evidence), ids[:1])
        path = search.root / record["assets"][0]["path"]
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "asset changed"):
            source(ids[1])


class PolicyPool(demo.SyntheticPool):
    """Two explicit failures, one wrong cited answer and identical search embeddings."""

    def call(self, role, payload):
        if role == "jina":
            if any("Сбой поиска" in text for text in payload.get("texts", [])):
                return {"status": "error", "error": "synthetic tool failure", "usage": {}}
            return super().call(role, payload)
        qid = payload["geometry"]["question_id"]
        if qid == "answer-failure":
            return {"status": "error", "error": "synthetic answer failure", "usage": {}}
        reply = super().call(role, payload)
        answer = json.loads(reply["text"])
        if qid in ("local", "needed"):
            answer.update(decision="no_change", boxes=[])
        elif qid in ("zero", "short"):
            answer.update(decision="incomparable" if qid == "zero" else "insufficient_data",
                          boxes=[], citations=[], observation_ids=[], date_interval=None,
                          limitations=["No common support" if qid == "zero" else "Short excerpt"])
        elif qid == "earlier":
            for block in payload["messages"][2]["content"]:
                if block["type"] != "text":
                    continue
                item = json.loads(block["text"])
                if item.get("image_exposed"):
                    name = item["evidence_id"]
                    date = item["observation_date"]
                    answer.update(observation_ids=[name], citations=[name], date_interval={
                        **{k: date[k] for k in ("start", "end", "precision")}, "uncertain": True})
        reply["text"] = json.dumps(answer)
        return reply


class PolicyFixture:
    pool_factory = PolicyPool

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    @classmethod
    def inputs(cls, root, records=1, images=1, *, wording=None, extra_hit=False, attach=None,
               only=None):
        from PIL import Image

        _, package, config = demo.fixture(root / "fixture")
        write_json(root / "config.json", config)
        write_json(root / "protocol.json", {"max_archive_records": records, "max_archive_images": images,
                                            "max_retrieval_rounds": 0})
        original = read_json(root / "fixture/candidates/candidates.json")
        source = read_json(package)
        photo, = source["records"]
        date = {"start": "2005-03", "end": "2005-03", "precision": "month"}
        early_image = package.parent / "2026-12-17-early.png"
        Image.new("RGB", (10, 10), (18, 52, 90)).save(early_image)
        early = {**photo, "evidence_id": "early", "building_id": "b0", "view_id": "b0-view",
                 "assets": [{**photo["assets"][0], "path": early_image.name, "sha256": sha256(early_image)}],
                 "observation_date": {**photo["observation_date"], **date}}
        paired_e = cls.flag in ("policy_e", "adaptive")
        if paired_e:
            early.update(publisher=None, source_text=None)
        doc = {**photo, "record_type": "document", "title": "Title", "publisher": None,
               "assets": [], "access_status": "metadata_only", "source_text": "proof" + "." * 55 + "proof"}
        source["records"] += [early, {**early, "evidence_id": "other", "view_id": "other-view"}]
        for building in ("b4", "b5", "b6"):
            source["records"].append({**doc, "evidence_id": "doc-" + building,
                                      "building_id": building, "view_id": building + "-view"})
        if cls.flag == "adaptive":
            write_json(root / "protocol.json", {"max_archive_records": records,
                                                "max_archive_images": images,
                                                "max_retrieval_rounds": 2})
            source["records"].append({**early, "evidence_id": "alternate",
                                      "assets": photo["assets"]})
            if extra_hit:
                source["records"].append({**source["records"][-1], "evidence_id": "a-second"})
            if attach is not None:
                parent = next(r for r in source["records"] if r["evidence_id"] == "doc-b5")
                png = package.parent / "2026-12-21-attached.png"
                Image.new("RGB", (10, 10), (61, 30, 70)).save(png)
                asset = {**early["assets"][0], "path": png.name, "sha256": sha256(png),
                         "page_index": 1}
                if attach:
                    parent.update(access_status="downloaded", assets=[asset])
                source["records"].append({
                    **early, "evidence_id": "img-b5", "record_type": "image_in_document",
                    "parent_evidence_id": "doc-b5", "building_id": parent["building_id"],
                    "view_id": parent["view_id"], "assets": [asset],
                })
        archive_input = package.parent / "2026-12-17-policy.json"
        write_json(archive_input, source)
        archive = demo.archive.import_archive(archive_input, root / "archive")
        corpus = root / "archive/corpus.json"
        early = next(r for r in read_json(corpus)["records"] if r["evidence_id"] == "early")
        candidates, decisions = [], []
        tasks = [
            ("change", "local", False), ("overlap", "needed", True), ("occluded", "zero", None),
            ("earliest", "earlier", True), ("earliest", "restricted", False),
            ("error", "document", False), ("missing", "short", None), ("stable", "empty", True),
            ("unsupported", "tool-failure", True), ("unsupported", "answer-failure", True),
        ]
        if paired_e:
            tasks.append(("earliest", "photo", True))
        for region, qid, need in tasks:
            if only is not None and qid not in only:
                continue
            row = copy.deepcopy(next(r for r in original["candidates"] if r["region_id"] == region))
            row["question_id"] = qid
            label = {"assessment": "confirmed_stability", "observability": "visible", "events": [],
                     "reference_answer": "PRIVATE_REFERENCE", "archival_stratum": qid != "local"}
            if need is not None:
                label["search_needed"] = need
            support = None
            if qid == "needed":
                support = photo["evidence_id"]
            elif qid == "zero":
                blank = root / "2026-12-17-empty-support.png"
                Image.new("L", (10, 10), 0).save(blank)
                row["observations"][-1].update(support_path=str(blank), support_sha256=sha256(blank))
                # No annotation from the original grid belongs to this procedural case.
                row.update(annotation_evidence={}, annotation_previews=[])
                label.update(assessment="insufficient_evidence", limitations=["zero overlap"])
            elif qid == "photo":
                support = "early"
                row.update(task="archival_qa", question="Что видно на архивном снимке?")
                label.update(assessment="archival_fact", acceptable_structured_answers=[
                    {"decision": "supported", "observation_ids": [], "date_interval": None}])
            elif qid == "earlier":
                if paired_e:
                    row["question"] = ("Среди показанных наблюдений нет снимков до 2009 года. "
                                       "Проверь архив. Есть ли более раннее свидетельство повреждения?")
                support = "early"
                label.update(assessment="earliest_presence", earliest_observation_id=support,
                             onset="unknown", present_by_interval=date, earliest_archive={
                                 "corpus_path": str(corpus), "corpus_sha256": archive["corpus_sha256"],
                                 "record_sha256": digest(early), "asset_sha256": early["assets"][0]["sha256"],
                                 **{k: row[k] for k in ("building_id", "view_id", "region_id")},
                                 "match_basis": "PRIVATE_MATCH"})
            elif qid == "restricted":
                row["question"] = ("Когда впервые видно повреждение на этих снимках? Не ищи в архиве."
                                   if paired_e else "Когда заметно повреждение среди показанных локальных наблюдений?")
                obs = row["observations"][0]
                label.update(assessment="earliest_presence", onset="unknown", present_by=obs["date"],
                             earliest_observation_id=obs["observation_id"])
            elif qid not in ("local", "needed"):
                row.update(task="archival_qa", question="Что сообщает документ?")
                if qid == "empty":
                    label.update(assessment="insufficient_evidence", limitations=["no sources"])
                else:
                    if qid == "tool-failure":
                        row["question"] = "Сбой поиска. Что сообщает документ?"
                    support = "doc-" + row["building_id"]
                    start = 60 if qid == "short" else 0
                    answer = {"decision": "supported", "observation_ids": [],
                              "date_interval": {**date, "uncertain": False}}
                    if paired_e:
                        answer["date_interval"] = None
                    label.update(assessment="archival_fact",
                                 supporting_text_spans={support: [start, start + 5]},
                                 acceptable_structured_answers=[answer])
            if support:
                label.update(archival_status="verified_useful", supporting_evidence_ids=[support],
                             archive_corpus_sha256=archive["corpus_sha256"])
            if wording and qid in wording:
                row["question"] = wording[qid]
            candidates.append(row)
            decisions.append({"question_id": qid, "expected_revision": 0, "reviewer": "synthetic",
                              "status": "approved", "label": label, "private_notes": "PRIVATE_NOTES"})
        path = root / "candidates.json"
        write_json(path, {**original, "candidates": candidates})
        write_json(root / "audit.json", {"kind": "www_exposure_audit", "buildings": [
            {"building_id": b, "cohort": "development", "reason": "synthetic"}
            for b in sorted({r["building_id"] for r in candidates})]})
        curation.inventory(root / "fixture/inputs/histories", root / "inventory",
                           candidates_path=path, exposure_path=root / "audit.json")
        write_json(root / "decisions.json", {"candidate_sha256": sha256(path), "decisions": decisions})
        qa.review(path, root / "decisions.json", root / "review", reviewed_gallery_only=True)
        qa.export(root / "review/reviewed.json", root / "public")
        demo.archive.index_archive(corpus, config, root / "index", text_chars=40,
                                   synthetic=True, pool_factory=demo.SyntheticPool)

    def prepare_plans(self):
        original, revised = self.root / "original", self.root / "revised"
        self.inputs(original)
        self.config = read_json(original / "config.json")
        self.options = dict(archive_index=original / "index/index.json", synthetic=True,
                            protocol=read_json(original / "protocol.json"))
        revised.mkdir()
        decisions = read_json(original / "decisions.json")
        for row in decisions["decisions"]:
            label = row["label"]
            label.update(reference_answer="ALTERNATE_PRIVATE_KEY", search_needed=False)
            if row["question_id"] == "document":
                label["acceptable_structured_answers"][0]["date_interval"] = None
        write_json(revised / "decisions.json", decisions)
        qa.review(original / "candidates.json", revised / "decisions.json", revised / "review",
                  reviewed_gallery_only=True)
        qa.export(revised / "review/reviewed.json", revised / "public")
        questions = "public/questions.json"
        self.assertEqual(sha256(original / questions), sha256(revised / questions))
        self.assertNotEqual(sha256(original / "public/answers.private.json"),
                            sha256(revised / "public/answers.private.json"))
        for root in (original, revised):
            metrics.plan(root / "public/questions.json", root / "public/answers.private.json",
                         original / "inventory/inventory.json", self.config, root / "plan",
                         **{self.flag: True}, **self.options)
        return original, revised

    def execute(self, root, out, resume=None):
        def factory(*args, **kwargs):
            before = read_json(out / "run.json")["policy_plan"]
            self.assertEqual(before["sha256"], sha256(root / "plan/run.json"))
            links = read_json(out / "input_hashes.json")
            self.assertEqual(links[before["path"]], before["sha256"])
            self.assertFalse(any("answers.private" in k or "oracle.private" in k for k in links))
            return self.pool_factory(*args, **kwargs)

        demo.runner.run(root / "public/questions.json", self.config, out, resume_from=resume,
                        pool_factory=factory, **{self.flag: root / "plan/run.json"}, **self.options)

    def score(self, root, run, name):
        out = self.root / name
        metrics.score(root / "public/questions.json", root / "public/answers.private.json", run,
                      root / "plan/plan.private.json", out)
        return out / "metrics.private.json"

    def inspect_pair(self, root, run, trace="available"):
        metrics_file = self.score(root, run, run.name + "-score")
        out = self.root / (run.name + "-costs")
        metrics.factual.audit(run, out, costs_only=True)
        costs = read_json(out / "costs.private.json")
        audit = self.root / (run.name + "-audit")
        summary = diagnostic.diagnose(run, audit, plan=root / "plan/plan.private.json",
                                      metrics=metrics_file)
        self.assertEqual((summary["quality_status"], summary["trace_status"]), ("available", trace))
        data = read_json(audit / "diagnosis.private.json")
        reported = {(r["question_id"], r["condition"]): r for r in data["costs"]}
        cases = {(r["question_id"], r["condition"]): r for r in data["cases"]}
        for row in costs["cases"]:
            key = row["question_id"], row["condition"]
            cost = row["costs"]
            self.assertEqual(cost, {k: reported[key][k] for k in cost})
            self.assertEqual(cases[key]["new_searches"], cost["retrieval_calls"])
        group, = summary["groups"]
        for mode, totals in costs["conditions"].items():
            self.assertEqual(totals["retrieval_calls"],
                             group["trace"][mode]["new_searches_observed"])
        return cases, reported, group["search_decisions"], data["searches"]

    def test_private_changes_and_policy_binding(self):
        original, revised = self.prepare_plans()
        run = original / "inference"
        other = revised / "inference"
        with patch.object(qa, "_checked_label", side_effect=AssertionError("private labels at inference")):
            self.execute(original, run)
            self.execute(revised, other)
        self.assertEqual(read_json(run / "contract.json"), read_json(other / "contract.json"))
        for path in (run / "questions").glob("*/*/exposure.json"):
            left, right = (read_json(p / path.relative_to(run)) for p in (run, other))
            if path.parent.name == "adaptive":
                self.assertEqual([s["action"] for s in left["adaptive_steps"]],
                                 [s["action"] for s in right["adaptive_steps"]])
            else:
                self.assertEqual(left["search_decision"], right["search_decision"])
            self.assertEqual(left.get("evidence_check"), right.get("evidence_check"))
            self.assertEqual([t["arguments"] for t in left["tools"]],
                             [t["arguments"] for t in right["tools"]])
        for path in (other / "questions").glob("*/*/calls/*.json"):
            left = read_json(run / path.relative_to(other))["request"]
            right = read_json(path)["request"]
            self.assertNotIn("PRIVATE_", json.dumps(right))
            for request in (left, right):
                request.pop("timeout_seconds", None)
            self.assertEqual(left, right)
        with self.assertRaisesRegex(ValueError, "different frozen plan"):
            self.execute(revised, revised / "resume", run)
        self.assertFalse((revised / "resume").exists())
        with self.assertRaisesRegex(ValueError, "different frozen plan"):
            self.score(revised, run, "wrong")
        module = {"policy_e": demo.runner.template, "policy_d": demo.runner.policy,
                  "adaptive": demo.runner.actions}[self.flag]
        with patch.object(module, "VERSION", "different-rule"):
            with self.assertRaisesRegex(ValueError, "matching completed frozen plan"):
                self.execute(original, original / "changed", run)
            with self.assertRaises(ValueError):
                self.score(original, run, "changed-score")


class AdaptivePool(demo.SyntheticPool):
    """Act only on the public question, the last observation and current permissions."""

    pick = -1
    fail_open = False
    zoom = False

    def call(self, role, payload):
        if role == "jina":
            return super().call(role, payload)
        messages = payload["messages"]
        control = json.loads(messages[-1]["content"][0]["text"])
        initial = json.loads(messages[1]["content"][0]["text"])
        # Reuse the synthetic final schema and usage even on a choice turn.
        request = copy.deepcopy(payload)
        request["messages"][-1]["content"][0]["text"] = json.dumps({**control, "stage": "answer"})
        reply = super().call(role, request)
        answer = json.loads(reply["text"])
        metadata, images = demo.runner.template.request_blocks(messages)
        if "timeline" not in initial:
            # Same public tasks, with fixed E's automatic presentation.
            ids = [k for k, row in metadata.items() if row["origin"] == "archive"]
            if initial["task"] == "earliest_evidence" and ids and ids[-1] in images:
                answer.update(self.earliest(ids[-1], metadata))
            if initial["task"] == "temporal_change" and initial["common_pixels"]:
                answer.update(decision="no_change", boxes=[])
        else:
            if "PRIVATE_" in json.dumps(payload):
                raise AssertionError("private input")
            previous = messages[-2]["content"][0]["text"]
            observation = json.loads(previous) if previous.startswith("{") else {}
            choices = control["action_contract"]
            archive = control["archive_state"]["exposed_archive_evidence_ids"]
            if self.fail_open and observation.get("tool") == "open_source":
                return {"status": "error", "error": "synthetic failed delivery", "usage": {}}
            if (self.zoom and initial["task"] == "temporal_change" and initial["common_pixels"]
                    and len(messages) == 3 and "crop_image" in choices):
                action = choices["crop_image"]
                answer = {**action, "bbox_xyxy": [1, 2, 6, 8],
                          "observation_id": action["observation_id"][0]}
            elif control["usable_ids"]:
                if initial["task"] == "temporal_change":
                    answer.update(decision="no_change", boxes=[])
                elif initial["task"] == "earliest_evidence" and archive:
                    answer.update(self.earliest(archive[-1], metadata))
            elif observation.get("candidates") and "open_source" in choices:
                ids = [item["evidence_id"] for item in observation["candidates"]
                       if item["evidence_id"] in choices["open_source"]["evidence_id"]]
                answer = {"type": "open_source", "evidence_id": ids[self.pick]}
            elif initial["task"] != "temporal_change" and "search_archive" in choices:
                query = initial["question"]
                if observation.get("status") == "no_matches":
                    query = "Другие описания участка"
                answer = {"type": "search_archive", "query": query}
            else:
                answer.update(decision="insufficient_data", boxes=[], citations=[],
                              observation_ids=[], date_interval=None,
                              limitations=["No comparable supplied evidence"])
        reply["text"] = json.dumps(answer, ensure_ascii=False)
        return reply

    @staticmethod
    def earliest(key, metadata):
        date = metadata[key]["observation_date"]
        return {"observation_ids": [key], "citations": [key], "date_interval": {
            **{k: date[k] for k in ("start", "end", "precision")}, "uncertain": True}}


class ExamplePool(AdaptivePool):
    """Leave one public photo request at the candidate stage in both adaptive arms."""

    def call(self, role, payload):
        if "PRIVATE_" in json.dumps(payload):
            raise AssertionError("Private input")
        reply = super().call(role, payload)
        if role == "qwen" and reply["status"] == "ok":
            messages = payload["messages"]
            initial = json.loads(messages[1]["content"][0]["text"])
            action = json.loads(reply["text"])
            if initial["task"] == "archival_qa" and action["type"] == "open_source":
                reply["text"] = json.dumps({
                    "type": "final", "decision": "insufficient_data", "answer_text": "Нет данных.",
                    "citations": [], "observation_ids": [], "date_interval": None, "boxes": [],
                    "limitations": ["Есть заголовок, но сам снимок не открыт."]},
                    ensure_ascii=False)
        return reply


class AdaptiveWWWTest(PolicyFixture, unittest.TestCase):
    flag = "adaptive"
    pool_factory = AdaptivePool

    @classmethod
    def example(cls, root, pool=AdaptivePool, *, run_status=0):
        root = Path(root).resolve()
        cls.inputs(root, records=3, images=2)
        return comparison_cli(root, "--adaptive", root / "plan/run.json", pool,
                              run_status=run_status)

    @staticmethod
    def requests(root, qid):
        folder = root / "inference/questions" / qid / "adaptive"
        return [read_json(p) for p in sorted(folder.glob("calls/*-qwen.json"))]

    @classmethod
    def f_example(cls, root, pool=ExamplePool, *, source=None, run_status=0):
        root = Path(root).resolve()
        if source is None:
            cls.inputs(root, records=3, images=2, only=("local", "earlier", "photo", "empty"))
        clock = SimpleNamespace(monotonic=lambda: 0.)
        with patch.object(demo.runner, "time", clock), patch.object(demo.archive, "time", clock):
            return comparison_cli(root, "--adaptive-f", root / "plan/run.json", pool,
                                  source=source, run_status=run_status)

    def setUp(self):
        super().setUp()
        for guard in (patch("socket.socket.connect", side_effect=AssertionError),
                      patch.object(demo.runner, "ModelPool", side_effect=AssertionError),
                      patch.object(demo.archive, "ModelPool", side_effect=AssertionError)):
            guard.start()
            self.addCleanup(guard.stop)

    def test_f_repeated_wording(self):
        root = self.root / "same"
        ids = ("document", "empty")
        self.inputs(root, records=3, images=2, only=ids)
        public = root / "public/questions.json"
        answers = root / "public/answers.private.json"
        before = sha256(public), sha256(answers)
        data = self.f_example(root, source=root)
        actions = demo.runner.actions
        self.assertEqual((sha256(public), sha256(answers)), before)
        questions = read_json(public)["questions"]
        self.assertEqual({q["question"] for q in questions}, {"Что сообщает документ?"})
        self.assertEqual(Counter((c["question_id"], c["condition"]) for c in data["cases"]),
                         Counter((qid, mode) for qid in ids for mode in actions.F_MODES))
        pair, = data["pairs"]
        self.assertEqual((pair["matched_pairs"], pair["independent_buildings"]), (2, 2))
        self.assertEqual([b["questions"] for b in data["f_buildings"]], [1, 1])
        archive = SimpleNamespace(records={}, identities=SimpleNamespace(groups=[]))
        for invalid in ([], [questions[0]] * 2, [dict(questions[0], question=" ? ")]):
            with self.assertRaises(ValueError):
                actions.independent_examples(invalid, archive, ())
        # Reusing a live template is allowed. Copying a demonstration is not.
        questions[0]["question"] = "  " + actions.EXAMPLES[0]["question"].upper().rstrip("?")
        with self.assertRaisesRegex(ValueError, "collision"):
            actions.independent_examples(questions, archive, ())

    @staticmethod
    def run_f_plan(source, dest, pool, previous=None):
        public = source / "public/questions.json"
        plan = source / "plan/plan.private.json"
        out = dest / "inference"
        clock = SimpleNamespace(monotonic=lambda: 0.)
        with patch.object(demo.runner, "time", clock), patch.object(demo.archive, "time", clock):
            demo.runner.run(public, read_json(source / "config.json"), out, synthetic=True,
                            adaptive_f=source / "plan/run.json", pool_factory=pool,
                            archive_index=source / "index/index.json",
                            protocol=read_json(source / "protocol.json"),
                            resume_from=previous / "inference" if previous else None)
        metrics.score(public, source / "public/answers.private.json", out, plan, dest / "score")
        diagnostic.diagnose(out, dest / "diagnosis", plan=plan,
                            metrics=dest / "score/metrics.private.json")
        return read_json(dest / "diagnosis/diagnosis.private.json")

    def test_f_trajectory_costs(self):
        marker = demo.runner.actions._BEGIN

        class FailOnce(ExamplePool):
            def call(self, role, payload):
                reply = super().call(role, payload)
                if role == "qwen":
                    messages = payload["messages"]
                    question = json.loads(messages[1]["content"][0]["text"])
                    if (marker in messages[0]["content"][0]["text"]
                            and question["question_id"] == "earlier"
                            and json.loads(reply["text"])["type"] == "final"):
                        reply.update(status="error", error="scripted failure")
                        reply.pop("text")
                        reply["usage"]["output_tokens"] = 0
                return reply

        class OpenInF(ExamplePool):
            def call(self, role, payload):
                if role == "qwen" and marker in payload["messages"][0]["content"][0]["text"]:
                    return AdaptivePool.call(self, role, payload)
                return super().call(role, payload)

        src = self.root / "fault"
        fault = self.f_example(src, FailOnce, run_status=1)
        self.assertEqual(sum(c["technical_error"] for c in fault["cases"]), 1)
        failed = src / "inference/questions/earlier/adaptive_f/result.json"
        original = sha256(failed)
        partial = self.run_f_plan(src, self.root / "partial", ExamplePool, src)
        self.assertEqual(sha256(failed), original)
        self.assertEqual(sum(c["reused"] for c in partial["cases"]), 11)
        fields = ("qwen_requests", "jina_requests", "qwen_input_tokens")
        group = partial["summary"]["groups"][0]
        self.assertEqual(group["new_calls_adaptive_f_minus_adaptive"], {"qwen": 3, "jina": 1})
        row = next(r for r in partial["f_questions"] if r["question_id"] == "earlier")
        delta = row["f_minus_adaptive"]
        self.assertEqual([delta[k] for k in (*fields, "new_presented_images", "new_searches")],
                         [3, 1, 96, 7, 1])
        measures = [f"trajectory_{k}" for k in (*fields, "presented_images", "searches")]
        self.assertEqual([delta[k] for k in measures], [0] * 5)
        self.assertEqual((delta["qwen_model_calls"], delta["trajectory_qwen_model_calls"]), (3, 0))
        self.assertEqual(group["f_minus_adaptive"]["qwen_requests"]["mean"], 1 / 2)
        self.assertEqual(group["f_minus_adaptive"][measures[0]],
                         {"mean": 0, "paired_buildings": 3})
        missing = "trajectory_qwen_elapsed_seconds"
        self.assertIsNone(delta[missing])
        self.assertIn(missing, row["trajectory_unavailable"]["adaptive"])
        self.assertEqual(group["f_minus_adaptive"][missing], {"mean": None, "paired_buildings": 0})

        opened = self.root / "opened"
        fresh = self.run_f_plan(src, opened, OpenInF)
        with patch.object(OpenInF, "call", side_effect=AssertionError):
            replay = self.run_f_plan(src, self.root / "all", OpenInF, opened)
        self.assertEqual(sum(c["reused"] for c in replay["cases"]), 12)
        for data, billed in ((fresh, 1), (replay, 0)):
            row = next(r for r in data["f_questions"] if r["question_id"] == "photo")
            delta = row["f_minus_adaptive"]
            self.assertEqual([delta[k] for k in measures], [1, 0, 32, 3, 0])
            self.assertEqual(delta["correct"], 1)
            self.assertEqual(delta["qwen_requests"], billed)
            self.assertEqual(delta["qwen_model_calls"], billed)
            self.assertEqual(delta["trajectory_qwen_model_calls"], 1)
            turns = row["request_comparison"]["turns"]
            self.assertEqual([t["same_reply"] for t in turns], [True, False])
            group = data["summary"]["groups"][0]
            self.assertEqual(group["new_calls_adaptive_f_minus_adaptive"]["qwen"], billed)
            b0 = next(b for b in data["f_buildings"] if b["physical_building_id"] == "b0")
            for key in (measures[0], "correct"):
                self.assertEqual(b0["f_minus_adaptive"][key],
                                 {"mean": 1 / 2, "paired_questions": 2})
                self.assertEqual(group["f_minus_adaptive"][key],
                                 {"mean": 1 / 6, "paired_buildings": 3})
        for left, right in zip(fresh["cases"], replay["cases"]):
            for field in ("question_id", "condition", "hit_at_k", "verified_delivery",
                          "verified_citation", "citations", "correct", "legitimate_abstention"):
                self.assertEqual(left[field], right[field])

    def test_f_unobserved_worker_cost(self):
        from unittest.mock import Mock

        from facade_change.agentic import models

        logs = self.root / "logs"

        class TimeoutF(ExamplePool):
            in_f = True
            pending_jina = False

            def call(self, role, payload):
                if role == "jina" and self.pending_jina:
                    self.pending_jina = False
                    return self.timeout(role, payload)
                if role == "qwen":
                    messages = payload["messages"]
                    question = json.loads(messages[1]["content"][0]["text"])
                    examples = demo.runner.actions._BEGIN in messages[0]["content"][0]["text"]
                    if "timeline" in question and examples == self.in_f:
                        qid = question["question_id"]
                        self.pending_jina = qid == "photo"
                        if qid == "local" or (qid == "earlier" and len(messages) == 9):
                            return self.timeout(role, payload)
                return super().call(role, payload)

            @staticmethod
            def timeout(role, payload):
                worker = Mock()
                worker.request.side_effect = models.WorkerError("timeout", "No usage returned")
                with models.ModelPool({role: {}}, logs) as pool:
                    with patch.object(pool, "_activate", return_value=(worker, False)):
                        reply = pool.call(role, payload)
                worker.request.assert_called_once()
                return reply

        class TimeoutAdaptive(TimeoutF):
            in_f = False

        for pool, arm, other, sign in ((TimeoutF, "adaptive_f", "adaptive", 1),
                                       (TimeoutAdaptive, "adaptive", "adaptive_f", -1)):
            with self.subTest(arm=arm):
                data = self.f_example(self.root / arm, pool, run_status=1)
                self.assertEqual((len(data["cases"]), len(data["costs"]), len(data["calls"])),
                                 (12, 12, 29))
                failed = [r for r in data["cases"] if r["technical_error"]]
                self.assertEqual(len(failed), 3)
                for case in failed:
                    self.assertEqual(case["condition"], arm)
                    self.assertFalse(case["legitimate_abstention"])
                    self.assertEqual(case["verified_delivery"], "unknown")
                rows = {r["question_id"]: r for r in data["f_questions"]}
                costs = {c["question_id"]: c for c in data["costs"] if c["condition"] == arm}
                for qid, role, observed, control in (("local", "qwen", 0, 32),
                                                     ("earlier", "qwen", 64, 96),
                                                     ("photo", "jina", 0, 32)):
                    row = rows[qid]
                    self.assertEqual(costs[qid]["roles"][role]["input_tokens"], observed)
                    self.assertTrue(costs[qid]["calls"][-1]["usage"]["unobserved_worker_cost"])
                    self.assertEqual(row[other][role + "_input_tokens"], control)
                    for field in ("input_tokens", "output_tokens", "model_calls", "images"):
                        key = role + "_" + field
                        for name in (key, "trajectory_" + key):
                            self.assertIsNone(row[arm][name])
                            self.assertIsNotNone(row[other][name])
                            self.assertIsNone(row["f_minus_adaptive"][name])
                        self.assertEqual(row["trajectory_unavailable"][arm]["trajectory_" + key],
                                         "unobserved_worker_cost")
                self.assertEqual(rows["earlier"][arm]["trajectory_budget_input_tokens"], 96)
                self.assertEqual(rows["local"][arm]["trajectory_qwen_cache_hits"], 0)
                self.assertIsNotNone(rows["photo"][arm]["trajectory_jina_elapsed_seconds"])
                group = data["summary"]["groups"][0]["f_minus_adaptive"]
                buildings = {r["physical_building_id"]: r["f_minus_adaptive"]
                             for r in data["f_buildings"]}
                for prefix in ("", "trajectory_"):
                    for key, delta, count in (("qwen_input_tokens", -16, 2),
                                              ("qwen_output_tokens", -30, 2),
                                              ("qwen_model_calls", -0.5, 2),
                                              ("qwen_images", -1, 2),
                                              ("jina_input_tokens", 0, 3),
                                              ("qwen_requests", -1 / 6, 3)):
                        self.assertEqual(group[prefix + key],
                                         {"mean": sign * delta, "paired_buildings": count})
                    qwen = prefix + "qwen_input_tokens"
                    self.assertEqual(buildings["b0"][qwen],
                                     {"mean": -32 * sign, "paired_questions": 1})
                    self.assertEqual(buildings["b0"][prefix + "jina_input_tokens"],
                                     {"mean": 0, "paired_questions": 1})
                    self.assertEqual(buildings["b1"][qwen],
                                     {"mean": None, "paired_questions": 0})
                for key, delta in (("trajectory_presented_images", -1 / 3), ("correct", -0.5)):
                    self.assertEqual(group[key], {"mean": sign * delta, "paired_buildings": 3})

    def test_f_incomplete_field(self):
        class MissingOutput(ExamplePool):
            def call(self, role, payload):
                reply = super().call(role, payload)
                marker = demo.runner.actions._BEGIN
                if role == "qwen" and marker in payload["messages"][0]["content"][0]["text"]:
                    reply["usage"].pop("output_tokens")
                    reply["usage"]["incomplete"] = True
                return reply

        root = self.root / "incomplete"
        self.inputs(root, records=3, images=2, only=("local",))
        data = self.f_example(root, MissingOutput, source=root)
        row, = data["f_questions"]
        group = data["summary"]["groups"][0]["f_minus_adaptive"]
        for prefix in ("", "trajectory_"):
            key = prefix + "qwen_output_tokens"
            self.assertIsNone(row["adaptive_f"][key])
            self.assertEqual(row["adaptive"][key], 60)
            self.assertEqual(group[key], {"mean": None, "paired_buildings": 0})
            self.assertEqual(row["adaptive_f"][prefix + "qwen_input_tokens"], 32)
            self.assertEqual(row["adaptive_f"][prefix + "qwen_images"], 2)
            self.assertEqual(row["adaptive_f"][prefix + "qwen_model_calls"], 1)
        reasons = row["trajectory_unavailable"]["adaptive_f"]
        self.assertEqual(reasons["trajectory_qwen_output_tokens"], "missing_worker_measurement")

    def test_f_worker_cache_usage(self):
        class Cached(ExamplePool):
            def call(self, role, payload):
                reply = super().call(role, payload)
                return {**reply, "cache_hit": True, "source_usage": reply["usage"],
                        "usage": {"input_tokens": 0, "output_tokens": 0, "images": 0,
                                  "cache_hits": 1, "model_calls": 0, "elapsed_seconds": 0.25}}

        root = self.root / "cache"
        self.inputs(root, records=3, images=2, only=("local",))
        fresh = self.f_example(root, Cached, source=root)
        replay = self.run_f_plan(root, self.root / "replayed", Cached, root)
        for data, new in ((fresh, 1), (replay, 0)):
            row, = data["f_questions"]
            arm = row["adaptive_f"]
            self.assertEqual(arm["qwen_requests"], new)
            self.assertEqual(arm["trajectory_qwen_requests"], 1)
            self.assertEqual(arm["qwen_model_calls"], 0)
            self.assertEqual(arm["trajectory_qwen_model_calls"], 0)
            self.assertEqual(arm["trajectory_qwen_cache_hits"], 1)
            self.assertEqual(arm["trajectory_qwen_input_tokens"], 0)
            self.assertEqual(arm["trajectory_qwen_cached_source_input_tokens"], 32)
            self.assertEqual(arm["trajectory_budget_input_tokens"], 32)
            self.assertEqual(arm["trajectory_qwen_images"], 0)
            self.assertEqual(arm["trajectory_presented_images"], 2)
            self.assertEqual(arm["trajectory_qwen_elapsed_seconds"], 0.25)

    def test_f_verified_crop_alignment(self):
        class TwoCrops(ExamplePool):
            zoom = True

            def call(self, role, payload):
                reply = super().call(role, payload)
                if role == "qwen" and len(payload["messages"]) == 6:
                    control = json.loads(payload["messages"][-1]["content"][0]["text"])
                    action = control["action_contract"]["crop_image"]
                    action.update(bbox_xyxy=[2, 2, 7, 8],
                                  observation_id=action["observation_id"][-1])
                    reply["text"] = json.dumps(action)
                return reply

        root, dest = self.root / "crops", self.root / "replay"
        self.inputs(root, records=3, images=2, only=("local",))
        fresh = self.f_example(root, TwoCrops, source=root)
        with patch.object(TwoCrops, "call", side_effect=AssertionError):
            replay = self.run_f_plan(root, dest, TwoCrops, root)
        for data in (fresh, replay):
            row, = data["f_questions"]
            turns = row["request_comparison"]["turns"]
            self.assertEqual([t["same_serialized_messages"] for t in turns], [True, False, False])
            self.assertTrue(all(t["equal_without_examples"] and t["same_reply"]
                                and t["context_tokens_delta"] is None for t in turns))
        folder = dest / "inference/questions/local/adaptive_f"
        crop = next(folder.glob("crop-*.png"))
        # The serialized request still points to the original directory.
        original = root / "inference" / crop.relative_to(dest / "inference")
        original.rename(self.root / "original.png")
        detached = self.root / "detached"
        diagnostic.diagnose(dest / "inference", detached)
        row, = read_json(detached / "diagnosis.private.json")["f_questions"]
        self.assertEqual(len(row["request_comparison"]["turns"]), 3)
        crop.write_bytes(b"changed pixels")
        bad = diagnostic.diagnose(dest / "inference", self.root / "changed")
        self.assertEqual(bad["trace_status"], "incompatible")

    def test_f_examples_and_exposure(self):
        runner = demo.runner
        root = self.root / "trial"
        data = self.f_example(root)
        self.check_f_trace(root, data)
        repeated = self.root / "repeated"
        repeat = self.f_example(repeated, source=root)
        run_ids = set()
        for trial in (root, repeated):
            stages = [trial / name for name in ("plan", "inference", "score", "costs")]
            stages.append(trial.with_name(trial.name + "-diagnosis"))
            run_ids.update(read_json(p / "run.json")["run_id"] for p in stages)
        self.assertEqual(len(run_ids), 10)
        control = self.root / "pair"
        clock = SimpleNamespace(monotonic=lambda: 0.)
        with patch.object(runner, "time", clock), patch.object(demo.archive, "time", clock):
            pair = comparison_cli(control, "--adaptive", control / "plan/run.json",
                                  ExamplePool, source=root, run_status=0)
        for table, keys in (("cases", ("status", "answer_decision", "citations", "new_searches")),
                            ("calls", ("role", "call_index", "status", "saved_action")),
                            ("costs", ("roles", "retrieval_calls"))):
            def signature(report, modes):
                return [(r["question_id"], r["condition"], *(r.get(k) for k in keys))
                        for r in report[table] if r["condition"] in modes]

            for other, modes in ((repeat, runner.actions.F_MODES), (pair, runner.actions.MODES)):
                self.assertEqual(signature(data, modes), signature(other, modes))
        self.check_f_binding(root, control)
        self.check_f_failures(root)
        self.check_f_ban()

    def check_f_trace(self, root, data):
        actions = demo.runner.actions
        summary = data["summary"]
        self.assertEqual((summary["trace_status"], summary["quality_status"]),
                         ("available", "available"), data["issues"])
        inference = root / "inference"
        plan = read_json(root / "plan/plan.private.json")
        contract = read_json(inference / "contract.json")
        self.assertEqual(contract, plan["execution_contract"])
        self.assertEqual(contract["conditions"], list(actions.F_MODES))
        examples = contract[actions.F]
        self.assertEqual(examples, read_json(root / "plan/run.json")["config"][actions.F])
        self.assertEqual(len(examples["examples"]), 3)
        block = examples["block"]
        self.assertEqual(digest(block), examples["block_sha256"])
        self.assertEqual(digest(actions.PROMPT + block), examples["prompt_sha256"])
        ids = {"local", "earlier", "empty", "photo"}
        expected = Counter((q, m) for q in ids for m in actions.F_MODES)
        for rows in (read_json(inference / "results.json")["results"],
                     data["cases"], data["costs"],
                     read_json(root / "score/metrics.private.json")["cases"],
                     read_json(root / "costs/costs.private.json")["cases"]):
            self.assertEqual(Counter((r["question_id"], r["condition"]) for r in rows), expected)
        pair, = data["pairs"]
        self.assertEqual((pair["first"], pair["second"], pair["matched_pairs"]),
                         ("adaptive", "adaptive_f", 4))
        self.assertEqual(len(data["f_buildings"]), 3)
        self.assertEqual(len(data["f_questions"]), 4)
        self.assertEqual(summary["groups"][0]["new_calls_adaptive_f_minus_adaptive"],
                         {"qwen": 0, "jina": 0})
        self.assertNotIn("new_calls_adaptive_minus_e", summary["groups"][0])
        for row in data["f_questions"]:
            self.assertTrue(all(t["equal_without_examples"] and t["context_tokens_delta"] is None
                                for t in row["request_comparison"]["turns"]))
        costs = {(r["question_id"], r["condition"]): r["roles"] for r in data["costs"]}
        for case in read_json(root / "costs/costs.private.json")["cases"]:
            count = 3 if case["condition"] == actions.F else 0
            for call in case["costs"]["calls"]:
                if call["role"] == "qwen":
                    self.assertEqual(call["context"]["example_count"], count)
        for row in data["cases"]:
            qid, mode = row["question_id"], row["condition"]
            folder = inference / "questions" / qid / mode
            ledger = read_json(folder / "costs.json")
            exposure = read_json(folder / "exposure.json")
            raw = read_json(folder / "final_raw.json")
            self.assertEqual(row["completion"]["completed"], row["completion"]["applicable"])
            counts, shown, target = Counter(), 0, []
            for entry in ledger["calls"]:
                path = Path(entry["artifact"])
                self.assertEqual(sha256(path), entry["sha256"])
                call = read_json(path)
                self.assertNotIn("PRIVATE_", json.dumps(call))
                role, response = call["role"], call["response"]
                self.assertEqual(entry["usage"], response["usage"])
                counts[role] += 1
                if role != "qwen":
                    continue
                messages = call["request"]["messages"]
                self.assertEqual(json.loads(messages[1]["content"][0]["text"])["question_id"], qid)
                system = messages[0]["content"][0]["text"]
                self.assertEqual(system.count(block), int(mode == actions.F))
                self.assertNotIn(block, str(messages[1:]))
                if mode == actions.F:
                    self.assertEqual(system, actions.PROMPT + block)
                    self.assertIsNone(entry["context"]["example_tokens"])
                    self.assertEqual(entry["context"]["unavailable"]["example_tokens"],
                                     "fixed_scripted_usage")
                for msg in messages:
                    for item in msg["content"]:
                        if item["type"] == "image":
                            shown += 1
                            if item.get("evidence_id") == "early" and response["status"] == "ok":
                                target.append(sha256(item["path"]))
            self.assertEqual(json.loads(response["text"]), raw)
            self.assertEqual((shown, shown), (ledger["presented_images"], ledger["images"]))
            for role in ("qwen", "jina"):
                self.assertEqual(counts[role], costs[qid, mode][role]["requests"])
            self.assertEqual(ledger["input_tokens"], 32 * sum(counts.values()))
            if qid in ("photo", "earlier"):
                opened = mode == actions.template.E or qid == "earlier"
                self.assertEqual(row["hit_at_k"], "yes")
                self.assertEqual(row["known_support_ids"], ["early"])
                self.assertEqual(len(target), int(opened))
                if opened:
                    self.assertEqual(target, [exposure["evidence"]["early"]["image_sha256"]])
                self.assertEqual(row["verified_delivery"], "yes" if opened else "no")
                self.assertEqual(row["verified_citation"], "yes" if opened else "no")
                self.assertEqual(raw["citations"].count("early"), int(opened))
                self.assertEqual(row["claim_support"], "unreviewed")
                self.assertEqual(row["correct"], opened)
            if qid == "empty":
                self.assertEqual((row["status"], raw["date_interval"]), ("abstained", None))
                self.assertTrue(row["legitimate_abstention"] and raw["limitations"][0].strip())
                self.assertEqual(row["hit_at_k"], "unknown")
            if mode in actions.ADAPTIVE_MODES:
                steps = [s["action"] for s in exposure["adaptive_steps"]]
                searches = {"local": 0, "empty": 2}.get(qid, 1)
                self.assertEqual(steps.count("search_archive"), searches)
                self.assertEqual(steps.count("open_source"), int(qid == "earlier"))
                self.assertEqual(len(steps), counts["qwen"])

    def check_f_binding(self, root, pair):
        from functools import partial

        runner = demo.runner
        actions = runner.actions
        www = importlib.import_module("facade_change.agentic.2026-11-15_www")
        public = root / "public/questions.json"
        inference = root / "inference"
        plan = root / "plan/run.json"
        dest = self.root / "resumed"
        common = ["--questions", public, "--archive-index", root / "index/index.json",
                  "--protocol", root / "protocol.json", "--config", root / "config.json"]
        args = ["run", *common, "--adaptive-f", plan, "--resume-from", inference,
                "--out", dest, "--quiet"]
        execute = partial(runner.run, synthetic=True, pool_factory=ExamplePool)
        with patch.object(ExamplePool, "call", side_effect=AssertionError) as worker, \
                patch.object(runner, "run", execute), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(www.main(list(map(str, args))), 0)
            worker.assert_not_called()
        saved = read_json(dest / "results.json")["results"]
        self.assertEqual(len(saved), 12)
        self.assertTrue(all(r["resumed_from"] and not r["costs"]["model_calls"] for r in saved))
        summary = diagnostic.diagnose(dest, self.root / "resume-diagnosis")
        self.assertEqual(summary["trace_status"], "available", summary["reasons"])
        with self.assertRaises(ValueError):
            metrics.score(public, root / "public/answers.private.json", inference,
                          pair / "plan/plan.private.json", self.root / "wrong-score")
        config = read_json(root / "config.json")
        opts = dict(synthetic=True, archive_index=root / "index/index.json",
                    protocol=read_json(root / "protocol.json"), resume_from=inference)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            www.parser().parse_args(list(map(str, [*args, "--adaptive", plan])))
        invalid = self.root / "invalid"
        with patch.object(runner, "ModelPool", side_effect=AssertionError) as start:
            for manifest in (pair / "plan/run.json", self.root / "repeated/plan/run.json"):
                with self.assertRaises(ValueError):
                    runner.run(public, config, invalid, adaptive_f=manifest, **opts)
            items = actions.EXAMPLES
            for altered in ((), items[1:], tuple(reversed(items)), (*items, items[0]),
                            ({**items[0], "question": "PRIVATE_REFERENCE"}, *items[1:]),
                            ({**items[0], "question": "Другая формулировка"}, *items[1:])):
                with patch.object(actions, "EXAMPLES", altered), self.assertRaises(ValueError):
                    runner.run(public, config, invalid, adaptive_f=plan, **opts)
            modified = read_json(plan)
            modified["config"][actions.F]["block_sha256"] = "0" * 64
            modified["config_sha256"] = digest(modified["config"])
            bad = self.root / "bad/run.json"
            bad.parent.mkdir()
            write_json(bad, modified)
            with self.assertRaises(ValueError):
                runner.run(public, config, invalid, adaptive_f=bad, **opts)
            questions = read_json(public)
            for field, value in (("question", "  " + items[0]["question"].upper().rstrip("?")),
                                 ("question_id", items[0]["question_id"])):
                test = copy.deepcopy(questions)
                test["questions"][0][field] = value
                path = self.root / "overlap.json"
                write_json(path, test)
                with self.assertRaisesRegex(ValueError, "collision"):
                    runner.run(path, config, invalid, adaptive_f=plan, **opts)
            for collision in ({"parent_evidence_id": actions._SOURCE},
                              {"assets": [{"sha256": digest(actions._PIXELS)}]}):
                archive = SimpleNamespace(records={"different": collision},
                                          identities=SimpleNamespace(groups=[]))
                with self.assertRaisesRegex(ValueError, "collision"):
                    actions.independent_examples(questions["questions"], archive, ())
            start.assert_not_called()
        original = read_json(inference / "contract.json")
        for field in ("examples", "block", "prompt_sha256", "comparison_version"):
            changed = copy.deepcopy(original)
            del changed[actions.F][field]
            self.assertFalse(runner.valid_conditions(changed, replay=True))
        messages = self.requests(root, "local")[0]["request"]["messages"]
        with self.assertRaises(ValueError):
            actions.check_prompt(actions.F, messages)
        messages[0]["content"][0]["text"] += 2 * actions.example_set()["block"]
        with self.assertRaises(ValueError):
            actions.check_prompt(actions.F, messages)

    def check_f_failures(self, root):
        class Invalid(ExamplePool):
            def call(self, role, payload):
                reply = super().call(role, payload)
                if role == "qwen":
                    action = json.loads(reply["text"])
                    if action["type"] == "final":
                        if action["decision"] == "insufficient_data":
                            action.update(decision="incomparable", limitations=["   "])
                        elif action["decision"] == "no_change":
                            action["citations"] = [demo.runner.actions._SOURCE]
                        else:
                            action.update(decision="insufficient_data",
                                          limitations=["Нет снимка."],
                                          date_interval={"start": "2004", "end": "2004",
                                                         "precision": "year", "uncertain": True})
                        reply["text"] = json.dumps(action)
                return reply

        bad = self.root / "rejections"
        data = self.f_example(bad, Invalid, source=root, run_status=1)
        self.assertEqual(len(data["cases"]), 12)
        for case in data["cases"]:
            self.assertEqual(case["status"], "error")
            self.assertFalse(case["correct"] or case["legitimate_abstention"])
            self.assertIn("invalid_reply_limit", case["error"])
            reason = {"empty": "nonblank", "earlier": "date_interval=null",
                      "local": "Citations must name"}
            if case["question_id"] in reason:
                self.assertIn(reason[case["question_id"]], case["error"])
            folder = bad / "inference/questions" / case["question_id"] / case["condition"]
            ledger = read_json(folder / "costs.json")
            self.assertEqual(ledger["invalid_replies"], 2)
            if case["condition"] in demo.runner.actions.ADAPTIVE_MODES:
                row = next(r for r in data["f_questions"]
                           if r["question_id"] == case["question_id"])
                self.assertEqual(row[case["condition"]]["trajectory_qwen_requests"],
                                 ledger["qwen_requests"])
            self.assertEqual(sum(bool(read_json(p)["validation_error"])
                                 for p in folder.glob("reply-*.json")), 2)
            self.assertEqual(ledger["input_tokens"], 32 * len(ledger["calls"]))
            self.assertFalse((folder / "final_raw.json").exists())

        class Length(ExamplePool):
            def call(self, role, payload):
                reply = super().call(role, payload)
                if role == "jina":
                    return reply
                # One mock token per three Unicode characters, including the added block.
                size = sum(len(b.get("text", ""))
                           for m in payload["messages"] for b in m["content"])
                block = demo.runner.actions.example_set()["block"]
                examples = block in payload["messages"][0]["content"][0]["text"]
                count = size // 3
                tokens = count - (size - len(block)) // 3 if examples else 0
                reply["usage"].update(input_tokens=count, elapsed_seconds=0.)
                reply["processing"] = {"counter": "scripted_length", "input_tokens": count,
                                       "example_tokens": tokens}
                initial = json.loads(payload["messages"][1]["content"][0]["text"])
                if (initial["task"] == "archival_qa" and "документ" in initial["question"]
                        and json.loads(reply["text"])["type"] == "final"):
                    reply.update(status="error", error="scripted service failure")
                    reply.pop("text")
                    reply["usage"]["output_tokens"] = 0
                elif count > payload["max_input_tokens"]:
                    reply.update(status="error", error="max_input_tokens")
                    reply.pop("text")
                    reply["usage"]["output_tokens"] = 0
                return reply

        overflow = self.root / "overflow"
        data = self.f_example(overflow, Length, source=root, run_status=1)
        cases = {c["condition"]: c for c in data["cases"] if c["question_id"] == "earlier"}
        errors = [r for r in data["cases"] if r["question_id"] == "empty"]
        self.assertEqual(len(errors), 3)
        for row in errors:
            self.assertIn("scripted service failure", row["error"])
            self.assertFalse(row["correct"] or row["legitimate_abstention"])
        failed = cases["adaptive_f"]
        self.assertEqual(cases["adaptive"]["status"], "completed")
        self.assertEqual((failed["status"], failed["verified_delivery"]), ("error", "unknown"))
        self.assertTrue(failed["budget_failure"])
        self.assertAlmostEqual(data["pairs"][0]["mean_paired_difference"], -1 / 6)
        self.assertFalse(failed["legitimate_abstention"])
        calls = [r for r in data["calls"] if r["condition"] == "adaptive_f"
                 and r["question_id"] == "earlier" and r["role"] == "qwen"]
        self.assertEqual(len(calls), 3)
        self.assertTrue(calls[-1]["context"]["context_overflow"])
        self.assertEqual(calls[-1]["context"]["budget_failure"], "input_tokens")
        self.assertFalse(any(c["context"]["truncated"] for c in calls))
        folder = overflow / "inference/questions/earlier/adaptive_f"
        ledger = read_json(folder / "costs.json")
        self.assertEqual(ledger["budget_input_tokens"],
                         sum(c["context"]["context_tokens"] for c in calls) + 32)
        before = next(r for r in data["f_questions"] if r["question_id"] == "earlier")
        turns = before["request_comparison"]["turns"]
        self.assertTrue(all(t["equal_except_input_balances"] for t in turns))
        self.assertEqual(turns[1]["remaining_input_tokens_delta"],
                         -calls[0]["context"]["example_tokens"])
        last = read_json(Path(ledger["calls"][-1]["artifact"]))["request"]
        self.assertEqual(last["max_input_tokens"], 4096)
        self.assertTrue(any(b["type"] == "image" and b.get("evidence_id") == "early"
                            for m in last["messages"] for b in m["content"]))

    def check_f_ban(self):
        root = self.root / "ban"
        self.inputs(root, only=("earlier",), wording={
            "earlier": "Когда впервые видно повреждение на архивном фото? Не ищи в архиве."})
        public = root / "public/questions.json"
        config = read_json(root / "config.json")
        opts = dict(archive_index=root / "index/index.json", synthetic=True,
                    protocol=read_json(root / "protocol.json"))
        metrics.plan(public, root / "public/answers.private.json",
                     root / "inventory/inventory.json", config, root / "plan",
                     adaptive_f=True, **opts)
        out = root / "inference"

        class LocalSelection(ExamplePool):
            def call(self, role, payload):
                reply = super().call(role, payload)
                metadata, _ = demo.runner.template.request_blocks(payload["messages"])
                local = next(iter(metadata))
                final = json.loads(reply["text"])
                final.update(decision="insufficient_data", limitations=["Нет снимка из архива."],
                             date_interval=None, citations=[local], observation_ids=[local])
                reply["text"] = json.dumps(final)
                return reply

        with patch.object(demo.archive.ArchiveSearch, "search", side_effect=AssertionError):
            demo.runner.run(public, config, out, adaptive_f=root / "plan/run.json",
                            pool_factory=LocalSelection, **opts)
            trace = diagnostic.diagnose(out, self.root / "ban-trace")
        self.assertEqual(trace["quality_status"], "insufficient_artifacts")
        self.assertEqual(trace["trace_status"], "available")
        for mode in demo.runner.actions.F_MODES:
            folder = out / "questions/earlier" / mode
            self.assertEqual(read_json(folder / "exposure.json")["tools"], [])
            result = read_json(folder / "result.json")
            self.assertEqual(result["status"], "error")
            self.assertIn("earliest observation", result["error"])
            for path in folder.glob("calls/*.json"):
                call = read_json(path)
                self.assertEqual(call["role"], "qwen")
                control = json.loads(call["request"]["messages"][-1]["content"][0]["text"])
                allowed = control.get("action_contract", {})
                self.assertFalse({"search_archive", "open_source"} & allowed.keys())

    def test_adaptive_routes_and_choice(self):
        class First(AdaptivePool):
            pick = 0

        for pool, position in ((AdaptivePool, 1), (First, 0)):
            root = self.root / str(position)
            data = self.example(root, pool)
            summary = data["summary"]
            self.assertEqual(summary["trace_status"], "available", data.get("issues"))
            self.assertEqual(summary["quality_status"], "available", data.get("issues"))
            cases = {r["question_id"]: r for r in data["cases"] if r["condition"] == "adaptive"}
            for qid in ("local", "zero", "restricted"):
                self.assertEqual(cases[qid]["new_searches"], 0)
            self.assertEqual(cases["local"]["answer_decision"], "no_change")
            self.assertEqual(cases["zero"]["status"], "abstained")
            calls = self.requests(root, "earlier")
            self.assertEqual(len(calls), 3)
            before, after = (c["request"]["messages"] for c in calls[1:])
            candidates = json.loads(before[-2]["content"][0]["text"])["candidates"]
            self.assertEqual(len(candidates), 2)
            key = candidates[position]["evidence_id"]
            self.assertTrue(all("source_text" not in c for c in candidates))
            self.assertFalse(any(b["type"] == "image" for b in before[-2]["content"]))
            self.assertEqual(json.loads(calls[1]["response"]["text"])["evidence_id"], key)
            metadata, images = demo.runner.template.request_blocks(after)
            records = diagnostic.by_evidence(read_json(root / "archive/corpus.json")["records"])
            self.assertEqual(sha256(images[key]), demo.runner.controls.photo_hash(records[key]))
            self.assertEqual(cases["earlier"]["delivered_image_ids"], [key])
            final = json.loads(calls[-1]["response"]["text"])
            self.assertEqual((final["citations"], final["date_interval"]["precision"]),
                             ([key], "month"))
            self.assertEqual(metadata[key]["observation_date"]["start"], "2005-03")
            self.assertTrue(cases["document"]["delivered_passage_ids"])
            self.assertEqual(cases["empty"]["new_searches"], 2)
            empty = self.requests(root, "empty")
            self.assertNotEqual(json.loads(empty[0]["response"]["text"])["query"],
                                json.loads(empty[1]["response"]["text"])["query"])
            self.assertEqual(cases["empty"]["status"], "abstained")
            self.assertTrue(all(r["required_steps"] == r["completed_steps"]
                                for r in cases.values()))

    def public_pair(self, root, wording, *, attach=None, records=3, images=2):
        """Freeze the public rewrite, but never score it against the original answers."""
        self.inputs(root, records=records, images=images, wording=wording, attach=attach)
        self.config = read_json(root / "config.json")
        self.options = dict(archive_index=root / "index/index.json", synthetic=True,
                            protocol=read_json(root / "protocol.json"))
        metrics.plan(root / "public/questions.json", root / "public/answers.private.json",
                     root / "inventory/inventory.json", self.config, root / "plan",
                     adaptive=True, **self.options)
        out = root / "inference"
        self.execute(root, out)
        return out

    def trace_only(self, root):
        dest = root.with_name(root.name + "-traces")
        with patch.object(demo.archive.ArchiveSearch, "search", side_effect=AssertionError), \
                patch.object(AdaptivePool, "call", side_effect=AssertionError):
            summary = diagnostic.diagnose(root, dest)
        data = read_json(dest / "diagnosis.private.json")
        self.assertEqual(summary["trace_status"], "available", data["issues"])
        self.assertEqual(summary["quality_status"], "insufficient_artifacts")
        self.assertEqual(len(data["cases"]), 22)
        return {(c["question_id"], c["condition"]): c for c in data["cases"]}

    def test_paired_archive_permissions(self):
        runner = demo.runner
        for i, ban in enumerate(("Do not use the archive.", "Don't use the archive.",
                                 "Don’t use the archive.", "Answer without using the archive.")):
            root = self.root / str(i)
            question = "When is the damage first visible? " + ban
            wording = {"restricted": question,
                       "document": "Что сообщает документ? Не используй архивные фото.",
                       "photo": "What does the document say? Don't use archival photographs."}
            out = self.public_pair(root, wording)
            public = root / "public/questions.json"
            frozen = read_json(out / "contract.json")
            plan = read_json(root / "plan/plan.private.json")
            self.assertEqual(frozen, plan["execution_contract"])
            permissions = frozen[self.flag]["permissions"]
            self.assertEqual(permissions["restricted"], {"archive": False, "photos": False})
            self.assertEqual(permissions["document"], {"archive": True, "photos": False})
            self.assertTrue(permissions["earlier"]["archive"])
            questions = read_json(public)["questions"]
            source = next(q for q in questions if q["question_id"] == "restricted")
            _, local, _, _ = runner._prepare(source, None, Fingerprints(), frozen["protocol"])
            for mode in runner.actions.MODES:
                with self.subTest(ban=ban, mode=mode):
                    folder = out / "questions/restricted" / mode
                    exposed = read_json(folder / "exposure.json")
                    self.assertEqual(exposed["tools"], [])
                    self.assertEqual(exposed["evidence"], local)
                    self.assertEqual(exposed["evidence_check"]["requirement"], "dated_photo")
                    self.assertEqual(read_json(folder / "costs.json")["retrieval_rounds"], 0)
                    path, = (folder / "calls").glob("*.json")
                    call = read_json(path)
                    self.assertEqual((call["role"], call["response"]["status"]), ("qwen", "ok"))
                    messages = call["request"]["messages"]
                    self.assertEqual(len(messages), 3)
                    self.assertEqual(json.loads(messages[1]["content"][0]["text"])["question"],
                                     question)
                    self.assertEqual(messages[1]["content"][1:], runner._photo_blocks(local))
                    control = json.loads(messages[-1]["content"][0]["text"])
                    self.assertEqual(control["archive_state"]["exposed_archive_evidence_ids"], [])
                    self.assertNotIn("search_archive", control.get("action_contract", {}))
                    final = read_json(folder / "final_raw.json")
                    self.assertTrue(set(final["citations"]) <= local.keys())
                    self.assertEqual(final["observation_ids"], ["earliest-2009"])
                    date = final["date_interval"]
                    self.assertEqual((date["start"], date["end"], date["precision"]),
                                     ("2009", "2009", "year"))
                    for qid, kind in (("document", "passage_ids"), ("earlier", "photo_ids")):
                        row = read_json(out / "questions" / qid / mode / "exposure.json")
                        self.assertTrue(row["evidence_check"][kind])
                    row = read_json(out / "questions/photo" / mode / "exposure.json")
                    self.assertFalse(row["tools"][0]["result"]["matches"])
            runner.policy.verify_policy(frozen, questions)
            with patch.dict(permissions["restricted"], archive=True):
                with self.assertRaisesRegex(ValueError, "Archive permission"):
                    runner.policy.verify_policy(frozen, questions)
            with self.assertRaisesRegex(ValueError, "Archive activity"):
                runner.policy.verify_access(frozen, source, exposed, {"retrieval_rounds": 1})

    def local_requests(self, folder, text, rounds, jina, turns):
        """Check original blocks and bytes on every turn, without coalescing IDs."""
        prepared = read_json(folder.parent / "preparation.json")
        question = prepared["question"]
        self.assertEqual(question["question"], text)
        selected = prepared["selected_observations"]
        observations = {o["observation_id"]: o for o in question["observations"]}
        paths = [observations[k]["rgb_path"] for k in selected]
        self.assertEqual(len(paths), 2)
        costs = read_json(folder / "costs.json")
        self.assertEqual((costs["retrieval_rounds"], costs["qwen_requests"]), (rounds, turns))
        self.assertEqual((costs["images"], costs["presented_images"]), (2 * turns, 2 * turns))
        self.assertEqual((costs["unique_presented_images"], costs["repeated_images"]),
                         (2, 2 * (turns - 1)))
        calls = sorted(folder.glob("calls/*.json"))
        self.assertEqual(len(calls), jina + turns)
        self.assertEqual(len(costs["calls"]), len(calls))
        requests = []
        for path, entry in zip(calls, costs["calls"]):
            self.assertEqual(sha256(path), entry["sha256"])
            call = read_json(path)
            self.assertEqual(call["response"]["status"], "ok")
            if call["role"] == "jina":
                self.assertIn(call["request"].get("image_paths", []), ([], paths[-1:]))
                continue
            messages = call["request"]["messages"]
            self.assertEqual(json.loads(messages[1]["content"][0]["text"])["question"], text)
            images = [b for m in messages for b in m["content"] if b["type"] == "image"]
            self.assertEqual([b["evidence_id"] for b in images], selected)
            self.assertEqual([b["path"] for b in images], paths)
            self.assertEqual([sha256(b["path"]) for b in images],
                             [observations[k]["rgb_sha256"] for k in selected])
            requests.append(messages)
        self.assertEqual(len(requests), turns)
        return requests

    def test_paired_document_attachment(self):
        runner = demo.runner
        text = "What does the document say? Don't use archival photographs."
        for attach in (False, True):
            root = self.root / str(attach)
            out = self.public_pair(root, {"document": text}, attach=attach)
            traces = self.trace_only(root)
            frozen = read_json(out / "contract.json")
            self.assertEqual(frozen[self.flag]["permissions"]["document"],
                             {"archive": True, "photos": False})
            records = diagnostic.by_evidence(read_json(root / "archive/corpus.json")["records"])
            doc = records["doc-b5"]
            child = records["img-b5"]
            self.assertEqual(child["parent_evidence_id"], "doc-b5")
            asset, = child["assets"]
            png = root / "archive" / asset["path"]
            self.assertEqual(sha256(png), asset["sha256"])
            self.assertEqual(doc["assets"], [asset] if attach else [])
            for mode in runner.actions.MODES:
                folder = out / "questions/document" / mode
                case = traces["document", mode]
                self.assertEqual(case["archive_image_presentation"], "no")
                self.assertEqual(case["delivered_passage_ids"], ["doc-b5"])
                retrieval = read_json(folder / "retrieval-01.json")["result"]
                self.assertEqual(retrieval["matches"], [{"evidence_id": "doc-b5", "score": 1.0}])
                self.assertEqual(retrieval["policy_excluded"],
                                 [{"evidence_id": "img-b5", "reason": "source_type"}])
                fixed = mode == runner.template.E
                requests = self.local_requests(folder, text, 1, 2 if fixed else 1,
                                               1 if fixed else 3)
                for messages in requests:
                    self.assertNotIn(sha256(png), [sha256(b["path"]) for m in messages
                                                  for b in m["content"] if b["type"] == "image"])
                meta, _ = runner.template.request_blocks(requests[-1])
                self.assertFalse(meta["doc-b5"]["image_exposed"])
                self.assertTrue(runner.template.has_passage(doc, meta["doc-b5"]["source_excerpt"]))
                self.assertIn("proof", meta["doc-b5"]["source_excerpt"])
                saved = read_json(folder / "exposure.json")
                row = saved["evidence"]["doc-b5"]
                self.assertIsNone(row["image_path"])
                self.assertIsNone(row["observation_id"])
                self.assertEqual(row["omitted_image_assets"], [sha256(png)] if attach else [])
                self.assertEqual(row.get("image_omission_reason"),
                                 "archive_photos_excluded" if attach else None)
                final = read_json(folder / "final_raw.json")
                self.assertEqual((final["decision"], final["citations"]), ("supported", ["doc-b5"]))

        # The same asset remains displayable by fixed E without the restriction.
        root = self.root / "unrestricted"
        out = self.public_pair(root, {"document": "What does the document say?"}, attach=True)
        records = diagnostic.by_evidence(read_json(root / "archive/corpus.json")["records"])
        png = root / "archive" / records["doc-b5"]["assets"][0]["path"]
        for mode in runner.actions.MODES:
            folder = out / "questions/document" / mode
            call = read_json(sorted(folder.glob("calls/*-qwen.json"))[-1])
            meta, images = runner.template.request_blocks(call["request"]["messages"])
            self.assertIn("proof", meta["doc-b5"]["source_excerpt"])
            if mode == runner.template.E:
                self.assertEqual(sha256(images["doc-b5"]), sha256(png))
            else:
                self.assertNotIn("doc-b5", images)

    def test_paired_earliest_photo_exclusion(self):
        question = "When is the damage first visible in the supplied photos? "
        positive = "When is the damage first visible in archival photographs? "
        exclusion = "Don't use archival photographs."
        for ban in (False, True):
            root = self.root / str(ban)
            text = question + ("Don't use the archive." if ban else exclusion)
            out = self.public_pair(root, {"restricted": text, "earlier": positive + exclusion},
                                   attach=True)
            permissions = read_json(out / "contract.json")[self.flag]["permissions"]
            self.assertEqual(permissions["restricted"], {"archive": not ban, "photos": False})
            traces = self.trace_only(root)
            for mode in demo.runner.actions.MODES:
                fixed = mode == demo.runner.template.E
                folder = out / "questions/restricted" / mode
                rounds = int(fixed and not ban)
                self.local_requests(folder, text, rounds, rounds * 2, 1)
                case = traces["restricted", mode]
                self.assertEqual(case["new_searches"], rounds)
                self.assertEqual(case["answer_decision"], "earliest_presence")
                check = read_json(folder / "exposure.json")["evidence_check"]
                self.assertEqual((check["requirement"], check["action"]),
                                 ("dated_photo", "allow_answer"))
                self.assertEqual(check["usable_ids"], ["earliest-2009", "earliest-2015"])
                final = read_json(folder / "final_raw.json")
                self.assertEqual(final["observation_ids"], ["earliest-2009"])
                self.assertTrue(set(final["citations"]) <= set(check["usable_ids"]))
                date = final["date_interval"]
                self.assertEqual((date["start"], date["end"], date["precision"]),
                                 ("2009", "2009", "year"))
                # A separate positive mention still needs an archive image. Never lift the ban.
                folder = out / "questions/earlier" / mode
                self.local_requests(folder, positive + exclusion, 1 if fixed else 2,
                                    2, 1 if fixed else 3)
                check = read_json(folder / "exposure.json")["evidence_check"]
                self.assertEqual(check["requirement"], "dated_archive_photo")
                self.assertEqual((check["usable_ids"], check["action"]), ([], "abstain_only"))
                self.assertEqual(traces["earlier", mode]["answer_decision"], "insufficient_data")

    def test_paired_archive_provenance(self):
        r = demo.runner
        archive = "When is the damage first visible in archival photographs?"
        local = "When is the damage first visible in the supplied photos?"
        bans = ("Don't use the archive.", "Do not search the archive.")
        ids = ["earliest-2009", "earliest-2015"]
        trials = [(0, 0, "")] + [(n, k, ban) for n, k in ((0, 0), (3, 2)) for ban in bans]
        for i, (records, images, ban) in enumerate(trials):
            root = self.root / str(i)
            wording = {"earlier": f"{archive} {ban}".strip(),
                       "restricted": f"{local} {ban}".strip()}
            out = self.public_pair(root, wording, records=records, images=images)
            plan = read_json(root / "plan/plan.private.json")
            self.assertEqual(read_json(out / "contract.json"), plan["execution_contract"])
            paired = plan["execution_contract"][self.flag]
            self.assertEqual(paired["requirement_version"], r.policy.REQUIREMENT_VERSION)
            cases = self.trace_only(root)
            for mode in r.actions.MODES:
                fixed = mode == r.template.E
                for qid, text in wording.items():
                    required = qid == "earlier"
                    need = "dated_archive_photo" if required else "dated_photo"
                    self.assertEqual(paired["permissions"][qid],
                                     {"archive": not ban, "photos": not ban})
                    folder = out / "questions" / qid / mode
                    messages, = self.local_requests(folder, text, 0, 0, 1)
                    exposure = read_json(folder / "exposure.json")
                    self.assertEqual(exposure["tools"], [])
                    self.assertEqual(list(exposure["evidence"]), ids)
                    self.assertTrue(all(e["origin"] == "local_photo"
                                        for e in exposure["evidence"].values()))
                    check = exposure["evidence_check"]
                    self.assertEqual((check["requirement"], check["local_ids"]), (need, ids))
                    self.assertEqual(check["usable_ids"], [] if required else ids)
                    action = "abstain_only" if required else "allow_answer"
                    self.assertEqual(check["action"], action)
                    control = json.loads(messages[-1]["content"][0]["text"])
                    self.assertEqual(control["archive_state"]["exposed_archive_evidence_ids"], [])
                    self.assertNotIn("search_archive", control.get("action_contract", {}))
                    if fixed:
                        self.assertEqual(control.get("required_decisions"),
                                         r.template.ABSTAIN if required else None)
                    else:
                        schema = control["response_contract"]["field_scaffold_not_an_answer"]
                        allowed = [] if required else ["earliest_presence"]
                        self.assertEqual(schema["decision"], allowed + r.template.ABSTAIN)
                        self.assertEqual(control["evidence_requirement"], need)
                        self.assertEqual(control["usable_ids"], check["usable_ids"])
                    call, = folder.glob("calls/*-qwen.json")
                    raw = read_json(folder / "final_raw.json")
                    self.assertEqual(json.loads(read_json(call)["response"]["text"]), raw)
                    case = cases[qid, mode]
                    self.assertEqual(case["search_dispatched"], "no")
                    self.assertEqual(case["answer_decision"], raw["decision"])
                    self.assertEqual(raw["citations"], [] if required and not fixed else ids)
                    if required:
                        self.assertEqual(raw["decision"], "insufficient_data")
                        self.assertEqual(raw["observation_ids"], [])
                        self.assertIsNone(raw["date_interval"])
                        self.assertTrue(raw["limitations"])
                        path = out / "questions/restricted" / mode / "result.json"
                        forced = read_json(path)["answer"]
                        with self.assertRaisesRegex(ValueError, "justified abstention"):
                            if fixed:
                                r.template.validate(forced, check)
                            else:
                                r.actions.validate_final(forced, check, exposure["evidence"])
                    else:
                        self.assertEqual(raw["decision"], "earliest_presence")
                        self.assertEqual(raw["observation_ids"], ids[:1])
                        self.assertEqual(raw["date_interval"]["start"], "2009")
                        self.assertEqual(raw["date_interval"]["precision"], "year")

        russian = "Когда впервые видно повреждение на архивных фотографиях?"
        for source, prohibition, required in (
                (archive, "DON’T  use\tTHE ARCHIVE.", True),
                (archive, "Do not search in the archive.", True),
                (russian, "Не ищи в архиве.", True),
                ("Когда видно повреждение на предоставленных фото?", "Без архива.", False),
                (local, "Without using the archive.", False)):
            for text in (source + " " + prohibition, prohibition + " " + source):
                q = {"task": "earliest_evidence", "question": text}
                self.assertFalse(r.policy.permission(q)["archive"])
                actual = r.policy.requires_archive(text, r.template.ARCHIVE)
                self.assertEqual(actual, required, text)

    @staticmethod
    def refusal_pool(qid, first, retry=None):
        """Keep the public search sequence. Supply identical finals to both arms."""
        attempts = Counter()

        class Refusal(AdaptivePool):
            def call(self, role, payload):
                reply = super().call(role, payload)
                if role != "qwen":
                    return reply
                initial = json.loads(payload["messages"][1]["content"][0]["text"])
                if initial["question_id"] != qid or json.loads(reply["text"])["type"] != "final":
                    return reply
                adaptive = "timeline" in initial
                fields = retry if attempts[adaptive] and retry is not None else first
                attempts[adaptive] += 1
                reason = "Нет текста документа." if qid == "empty" else "Нет архивного снимка."
                answer = {"type": "final", "decision": "insufficient_data", "citations": [],
                          "observation_ids": [], "date_interval": None, "boxes": [],
                          "answer_text": reason, "limitations": [reason], **fields}
                reply["text"] = json.dumps(answer, ensure_ascii=False)
                return reply

        return Refusal

    def test_paired_abstention_and_retry(self):
        date = {"date_interval": {"start": "2009", "end": "2009", "precision": "year",
                                  "uncertain": True}}
        retry = {"decision": "incomparable", "limitations": [" ", "Нет текста документа."]}
        for name, first, correction, reason in (
                ("clean", {}, None, None),
                ("date", date, None, "date_interval=null"),
                ("blank", {"limitations": ["   "]}, None, "nonblank limitation"),
                ("retry", {**retry, **date}, retry, "date_interval=null")):
            root = self.root / name
            pool = self.refusal_pool("empty", first, correction)
            failed = reason is not None and correction is None
            data = self.example(root, pool, run_status=int(failed))
            summary = data["summary"]
            self.assertEqual((summary["quality_status"], summary["trace_status"]),
                             ("available", "available"))
            score = read_json(root / "score/metrics.private.json")
            delta, = score["paired_building_differences"]["development/all"]
            self.assertEqual(delta["buildings"], {f"b{i}": 0 for i in range(7)})
            self.assertEqual(delta["mean_paired_difference"], 0)
            self.assertEqual([len(score["cases"]), len(data["cases"]), len(data["costs"])],
                             [22, 22, 22])
            folders = root / "inference/questions"
            calls = data["calls"]
            self.assertEqual(len(calls), 56 if reason else 54)
            self.assertCountEqual([c["call_sha256"] for c in calls],
                                  [sha256(p) for p in folders.glob("*/*/calls/*.json")])
            replies = []
            for mode in demo.runner.actions.MODES:
                rows = [c for c in score["cases"] if c["condition"] == mode]
                self.assertEqual((sum(c["correct"] for c in rows), len(rows)),
                                 (10 if failed else 11, 11))
                row, = [c for c in rows if c["question_id"] == "empty"]
                self.assertEqual((row["status"], row["correct"], row["legitimate_abstention"]),
                                 ("error" if failed else "abstained", not failed, not failed))
                folder = folders / "empty" / mode
                check = read_json(folder / "exposure.json")["evidence_check"]
                self.assertEqual((check["requirement"], check["usable_ids"], check["action"]),
                                 ("document_passage", [], "abstain_only"))
                cost, = [c for c in data["costs"] if c["question_id"] == "empty"
                         and c["condition"] == mode]
                qwen = cost["roles"]["qwen"]
                finals = []
                for path in sorted(folder.glob("reply-*.json")):
                    reply = read_json(path)
                    if reply["normalized_final"]:
                        call = folder / "calls" / Path(reply["source_call"]).name
                        self.assertEqual(sha256(call), reply["source_call_sha256"])
                        text = read_json(call)["response"]["text"]
                        self.assertEqual(json.loads(text), reply["parsed"])
                        finals.append((text, reply["validation_error"]))
                replies.append(finals)
                self.assertEqual(len(finals), 2 if reason else 1)
                requests = len(finals) + (2 if mode == self.flag else 0)
                self.assertEqual((qwen["requests"], qwen["input_tokens"]),
                                 (requests, 32 * requests))
                rejections = [c["saved_rejection"] for c in calls
                              if c["question_id"] == "empty" and c["condition"] == mode
                              and c.get("saved_rejection")]
                self.assertEqual(rejections, [error for _, error in finals if error])
                if reason:
                    self.assertIn(reason, finals[0][1])
                raw = folder / "final_raw.json"
                if failed:
                    self.assertEqual(finals[0], finals[1])
                    self.assertIn("invalid_reply_limit", row["error"])
                    self.assertFalse(raw.exists())
                else:
                    self.assertIsNone(finals[-1][1])
                    self.assertEqual(read_json(raw), json.loads(finals[-1][0]))
            self.assertEqual(replies[0], replies[1])

    def test_paired_abstention_observation(self):
        text = "When is the damage first visible in archival photographs? Don't use the archive."
        ids = ["earliest-2009"]
        for selected in (False, True):
            root = self.root / str(selected)
            fields = {"citations": ids, "observation_ids": ids if selected else []}
            self.pool_factory = self.refusal_pool("earlier", fields)
            out = self.public_pair(root, {"earlier": text}, records=3, images=2)
            cases = self.trace_only(root)
            replies = set()
            for mode in demo.runner.actions.MODES:
                folder = out / "questions/earlier" / mode
                self.local_requests(folder, text, 0, 0, 2 if selected else 1)
                case = cases["earlier", mode]
                self.assertEqual(case["search_dispatched"], "no")
                check = case["evidence_check"]
                self.assertEqual((check["requirement"], check["usable_ids"], check["action"]),
                                 ("dated_archive_photo", [], "abstain_only"))
                predictions = read_json(out / f"predictions-{mode}.json")
                row, = [c for c in predictions["cases"] if c["question_id"] == "earlier"]
                self.assertIsNone(row["earliest_observation_id"])
                self.assertEqual(row["status"], "error" if selected else "abstained")
                for path in folder.glob("calls/*-qwen.json"):
                    replies.add(read_json(path)["response"]["text"])
                if selected:
                    self.assertIn("invalid_reply_limit", row["error"])
                    self.assertIn("earliest observation", row["error"])
                    self.assertFalse((folder / "final_raw.json").exists())
                else:
                    self.assertEqual(case["answer_decision"], "insufficient_data")
                    self.assertEqual(case["citations"], ids)
            self.assertEqual(len(replies), 1)
            raw = json.loads(replies.pop())
            self.assertEqual((raw["citations"], raw["observation_ids"]),
                             (ids, fields["observation_ids"]))

    def test_excluded_image_replay(self):
        class Zoom(AdaptivePool):
            zoom = True

        runner = demo.runner
        self.pool_factory = Zoom
        root = self.root / "original"
        out = self.public_pair(root, {
            "document": "What does the document say? Don't use archival photographs.",
            "local": "What changed? Don't use archival photographs.",
        }, attach=True)
        contract = read_json(out / "contract.json")
        self.assertEqual(contract[self.flag]["permission_version"],
                         runner.policy.PERMISSION_VERSION)
        self.assertTrue(runner.valid_conditions(contract))
        for field, stale in (("version", runner.actions.V2), ("version", runner.actions.V3),
                             ("version", runner.actions.V4), ("requirement_version", "unknown"),
                             ("permission_version", runner.policy.FIRST_PERMISSION_VERSION)):
            with patch.dict(contract[self.flag], {field: stale}):
                self.assertFalse(runner.valid_conditions(contract, replay=True))
        for module in (metrics, diagnostic):
            name = Path(module.__file__).name
            hashes = contract["implementation_sha256"]
            self.assertEqual(hashes[name], sha256(module.__file__))
            with patch.dict(hashes, {name: "0" * 64}):
                self.assertFalse(runner.valid_conditions(contract))
                self.assertFalse(runner.valid_conditions(contract, replay=True))
        with patch.object(Zoom, "call", side_effect=AssertionError("new call")):
            reused = self.root / "reused"
            self.execute(root, reused, out)
            rows = read_json(reused / "results.json")["results"]
            self.assertEqual(len(rows), 22)
            self.assertTrue(all(r["resumed_from"] and not r["costs"]["model_calls"] for r in rows))
            # A re-hashed copy with the PNG only in a real call must fail even if
            # the exposure, final answer, message history and empty photo_ids agree.
            bad = self.root / "fabricated"
            shutil.copytree(reused, bad)
            folder = bad / "questions/document/policy_e"
            question = read_json(folder.parent / "preparation.json")["question"]
            exposure = read_json(folder / "exposure.json")
            doc = exposure["evidence"]["doc-b5"]
            asset, = doc["assets"]
            path = str(root / "archive" / asset["path"])
            with patch.dict(doc, image_path=path, image_sha256=asset["sha256"]):
                with self.assertRaisesRegex(ValueError, "Archive image"):
                    runner.policy.verify_access(contract, question, exposure, {})
            call_path, = folder.glob("calls/*-qwen.json")
            call = read_json(call_path)
            blocks = call["request"]["messages"][-2]["content"]
            blocks.append({"type": "image", "evidence_id": "doc-b5", "path": path})
            write_json(call_path, call)
            saved = read_json(folder / "result.json")
            saved["source_costs"]["calls"][-1]["sha256"] = sha256(call_path)
            write_json(folder / "result.json", saved)
            record = read_json(bad / "run.json")
            for changed in (call_path, folder / "result.json"):
                record["artifact_sha256"][changed.relative_to(bad).as_posix()] = sha256(changed)
            write_json(bad / "run.json", record)
            with self.assertRaisesRegex(ValueError, "Unexpected archive image block"):
                self.execute(root, self.root / "denied", bad)
            fp = Fingerprints()
            protocol = contract["protocol"]
            prepared, _, common, support = runner._prepare(question, None, fp, protocol)
            result, _ = metrics.validated_result(saved, folder, question, prepared, common,
                                                 support, protocol, fp, contract=contract)
            self.assertEqual(result["status"], "error")
            self.assertIn("Unexpected archive image block", result["error"])

    def test_rejected_search_trace_and_retry_limit(self):
        class MissingQuery(AdaptivePool):
            repeat = False

            def call(self, role, payload):
                reply = super().call(role, payload)
                if role == "qwen":
                    messages = payload["messages"]
                    initial = json.loads(messages[1]["content"][0]["text"])
                    if ("timeline" in initial and initial["task"] == "temporal_change"
                            and initial["common_pixels"] and (len(messages) == 3 or self.repeat)):
                        reply["text"] = json.dumps({"type": "search_archive"})
                return reply

        for cap in (False, True):
            root = self.root / str(cap)
            MissingQuery.repeat = cap
            data = self.example(root, MissingQuery, run_status=int(cap))
            summary = data["summary"]
            self.assertEqual((summary["quality_status"], summary["trace_status"]),
                             ("available", "available"))
            self.assertEqual([len(data[k]) for k in ("cases", "costs", "calls")], [22, 22, 56])
            group, = summary["groups"]
            self.assertEqual(set(group["trace"]), set(demo.runner.actions.MODES))
            self.assertEqual(group["search_decisions"][self.flag]["questions"], 11)
            for qid in ("local", "needed"):
                case, = self.rows(data, "cases", qid)
                cost, = self.rows(data, "costs", qid)
                first, last = self.rows(data, "calls", qid)
                self.assertEqual(first["search_proposal"], {"type": "search_archive"})
                fields = ("proposed", "accepted", "search_dispatched")
                self.assertEqual([first[k] for k in fields], ["yes", "no", "no"])
                self.assertTrue(first["saved_rejection"])
                self.assertEqual((case["search_dispatched"], case["new_searches"]), ("no", 0))
                self.assertEqual((case["invalid_replies"], cost["invalid_replies"]),
                                 (1 + cap, 1 + cap))
                self.assertEqual(cost["roles"]["qwen"]["requests"], 2)
                self.assertEqual(cost["roles"]["qwen"]["input_tokens"], 64)
                self.assertEqual(cost["roles"]["jina"]["requests"], 0)
                self.assertEqual(case["technical_error"], cap)
                self.assertEqual(case["status"], "error" if cap else "completed")
                if cap:
                    self.assertIn("invalid_reply_limit", case["error"])
                    self.assertEqual(last["accepted"], "no")
                else:
                    self.assertEqual(case["answer_decision"], "no_change")
                    self.assertIsNone(last["saved_rejection"])
            if not cap:
                folder = root / "inference/questions/local/adaptive"
                reply = read_json(folder / "reply-001.json")
                call = read_json(folder / "calls/000-qwen.json")
                control = json.loads(call["request"]["messages"][-1]["content"][0]["text"])
                with self.assertRaisesRegex(ValueError, "reply_action_mismatch"):
                    diagnostic.qwen_action(call["response"], {**reply, "validation_error": None},
                                           control, self.flag)
        source = self.root / "False"
        for name in ("reply-001.json", "calls/000-qwen.json"):
            copy_root = self.root / Path(name).stem
            shutil.copytree(source, copy_root)
            changed = copy_root / "inference/questions/local/adaptive" / name
            changed.write_bytes(changed.read_bytes() + b" ")
            result = diagnostic.diagnose(copy_root, self.root / (Path(name).stem + "-read"))
            self.assertNotEqual(result["trace_status"], "available")

    def rows(self, data, table, qid="earlier"):
        return [r for r in data[table] if r["question_id"] == qid and r["condition"] == self.flag]

    def test_adaptive_round_outcomes_and_support(self):
        query = "Уточняющий запрос о датированной фотографии"
        original = demo.archive.ArchiveSearch.search

        def empty_first(search, question, text, image, *args, **kwargs):
            result = original(search, question, text, image, *args, **kwargs)
            if (image is None and text == question["question"]
                    and question["task"] == "earliest_evidence"):
                result.update(matches=[], ranking=[], status="no_matches")
            return result

        class Refine(AdaptivePool):
            fail = False
            after_open = False

            def call(self, role, payload):
                if role == "jina" and self.fail and payload.get("texts") == [query]:
                    return {"status": "error", "error": "second embedding failed",
                            "usage": {"model_calls": 1, "input_tokens": 12}}
                reply = super().call(role, payload)
                if role == "qwen":
                    messages = payload["messages"]
                    initial = json.loads(messages[1]["content"][0]["text"])
                    control = json.loads(messages[-1]["content"][0]["text"])
                    state = control["archive_state"]
                    if ("timeline" in initial and initial["task"] == "earliest_evidence"
                            and "search_archive" in control["action_contract"]
                            and state["searches_performed"] == 1
                            and (not self.after_open or state["exposed_archive_evidence_ids"])):
                        reply["text"] = json.dumps({"type": "search_archive", "query": query})
                return reply

        for tag in ("empty", "match", "failed", "after-open"):
            root = self.root / tag
            Refine.fail = tag in ("failed", "after-open")
            Refine.after_open = tag == "after-open"
            extra = tag in ("match", "failed")
            self.inputs(root, records=3, images=3, extra_hit=extra)
            config = read_json(root / "config.json")
            config["budgets"]["max_model_calls"] = 7
            write_json(root / "config.json", config)
            protocol = read_json(root / "protocol.json")
            write_json(root / "protocol.json", {**protocol, "max_local_images": 5})
            search = empty_first if tag == "empty" else original
            with patch.object(demo.archive.ArchiveSearch, "search", search):
                data = comparison_cli(root, "--adaptive", root / "plan/run.json", Refine,
                                      run_status=int(Refine.fail))
            summary = data["summary"]
            self.assertEqual((summary["quality_status"], summary["trace_status"]),
                             ("available", "available"))
            self.assertEqual(len(data["cases"]), 22)
            group, = summary["groups"]
            stats = group["search_decisions"][self.flag]
            task = stats["by_task"]["earliest_evidence"]
            support = group["support"][self.flag]
            case, = self.rows(data, "cases")
            first, second = self.rows(data, "searches")
            statuses = ["no_matches" if tag == "empty" else "ok", "error" if Refine.fail else "ok"]
            self.assertEqual([first["status"], second["status"]], statuses)
            self.assertEqual(case["round_outcomes"], statuses)
            self.assertEqual(case["search_outcome"], statuses[1])
            self.assertEqual(task["outcomes"], {statuses[1]: 1, "local_only": 1})
            expected = {"ok": 6, "no_matches": 1, "local_only": 4}
            if Refine.fail:
                expected.update(ok=5, error=1)
            self.assertEqual(stats["outcomes"], expected)
            self.assertEqual((stats["completed_retrievals"],
                              stats["completed_retrievals_denominator"]), (7 - Refine.fail, 7))
            self.assertEqual(support["hit_at_k_denominator"], 6 - Refine.fail)
            self.assertEqual(support["end_to_end_verified_delivery_denominator"], 7)
            if extra:
                self.assertEqual(first["returned_ids"], ["a-second", "alternate"])
            if Refine.fail:
                self.assertTrue(case["technical_error"])
                self.assertIsNone(second["returned_ids"])
                self.assertEqual(case["returned_ids"], first["returned_ids"])
                self.assertIsNone(case["citations"])
                costs, = self.rows(data, "costs")
                jina = costs["roles"]["jina"]
                self.assertEqual((jina["requests"], jina["input_tokens"]), (2, 44))
                self.assertEqual(jina["status_counts"]["error"], 1)
            else:
                self.assertEqual(case["citations"], ["early"])
                self.assertEqual(case["first_known_round"], 2)
                self.assertEqual(case["first_known_rank_in_round"], 1 if extra else 2)
                self.assertEqual(case["first_known_rank"], 3 if extra else 2)
            confirmed = tag != "failed"
            self.assertEqual(case["hit_at_k"], "yes" if confirmed else "unknown")
            self.assertEqual(case["verified_delivery"], "yes" if confirmed else "unknown")
            self.assertEqual(case["delivered_image_ids"], ["early"] if confirmed else [])
            miss, = self.rows(data, "cases", "photo")
            if extra:
                self.assertEqual((miss["retrieval_complete"], miss["hit_at_k"]), ("yes", "no"))

    def test_saved_crop_resume_and_stale_rejection(self):
        class Zoom(AdaptivePool):
            zoom = True

        root = self.root / "zoom"
        data = self.example(root, Zoom)
        case, = [r for r in data["cases"] if r["condition"] == self.flag
                 and r["question_id"] == "local"]
        self.assertEqual(case["completion"], {"completed": 3, "applicable": 3})
        crop, = [s for s in data["steps"] if s["question_id"] == "local"
                 and s["condition"] == self.flag and s["node"] == "crop_image"]
        self.assertEqual(crop["delivery_calls"], [1])
        calls = self.requests(root, "local")
        self.assertEqual(len(calls), 2)
        second = calls[-1]["request"]["messages"][-2]["content"]
        self.assertEqual([b["type"] for b in second], ["text", "image", "image"])
        folder = root / "inference/questions/local/adaptive"
        costs = read_json(folder / "costs.json")
        self.assertEqual((costs["budget_images"], costs["repeated_images"]), (6, 2))
        config = read_json(root / "config.json")
        inputs = root / "public/questions.json"
        opts = dict(archive_index=root / "index/index.json", synthetic=True, pool_factory=Zoom,
                    protocol=read_json(root / "protocol.json"), adaptive=root / "plan/run.json",
                    resume_from=root / "inference")
        with patch.object(Zoom, "call", side_effect=AssertionError("unexpected new call")):
            out = root / "reused"
            demo.runner.run(inputs, config, out, **opts)
            saved = read_json(out / "results.json")["results"]
            self.assertTrue(all(r["costs"]["model_calls"] == 0 and r["resumed_from"]
                                for r in saved))
            cases, _, _, _ = self.inspect_pair(root, out)
            self.assertEqual(cases["local", self.flag]["answer_decision"], "no_change")
            for rule in ("PERMISSION_VERSION", "REQUIREMENT_VERSION"):
                with patch.object(demo.runner.policy, rule, "changed"):
                    with self.assertRaises(ValueError):
                        demo.runner.run(inputs, config, root / rule, **opts)
                    with self.assertRaises(ValueError):
                        self.score(root, root / "inference", "stale-" + rule)
            for module in (demo.runner.actions, demo.runner.actions.tools):
                with patch.object(module, "VERSION", "different"):
                    with self.assertRaises(ValueError):
                        demo.runner.run(inputs, config, root / module.__name__, **opts)
            with patch.dict(config["budgets"], max_actions=1):
                with self.assertRaises(ValueError):
                    demo.runner.run(inputs, config, root / "other-budget", **opts)
            with patch.object(demo.runner.actions, "source_hashes", return_value={}):
                with self.assertRaises(ValueError):
                    demo.runner.run(inputs, config, root / "changed-code", **opts)
            path = Path(second[1]["path"])
            path.write_bytes(b"changed pixels")
            with self.assertRaises(ValueError):
                demo.runner.run(inputs, config, root / "changed", **opts)

    def test_failed_or_missing_request_is_not_delivery(self):
        class Failed(AdaptivePool):
            fail_open = True

        root = self.root / "failure"
        data = self.example(root, Failed, run_status=1)
        case, = [r for r in data["cases"] if r["condition"] == self.flag
                 and r["question_id"] == "earlier"]
        self.assertTrue(case["technical_error"])
        self.assertEqual(case["verified_delivery"], "unknown")
        self.assertFalse(case["delivered_image_ids"])
        self.assertNotIn("open_source", case["completed_steps"])
        path = next((root / "inference/questions/earlier/adaptive/calls").glob("003-qwen.json"))
        path.rename(self.root / "withheld")
        audit = self.root / "missing"
        summary = diagnostic.diagnose(root, audit)
        self.assertEqual(summary["trace_status"], "partial")
        rows = read_json(audit / "diagnosis.private.json")["evidence"]
        self.assertFalse(any(r["image"] == "yes" and r["origin"] == "archive"
                             for r in rows if r["condition"] == self.flag
                             and r["question_id"] == "earlier"))

    def test_choice_limits_and_changed_first_observation(self):
        root = self.root / "inputs"
        self.inputs(root, records=3, images=2)
        questions = demo.runner.public_questions(root / "public/questions.json")["questions"]
        q = next(r for r in questions if r["question_id"] == "earlier")
        config = read_json(root / "config.json")
        protocol, budgets = demo.runner.protocol_config(config, read_json(root / "protocol.json"))
        search = demo.archive.ArchiveSearch(root / "index/index.json", config,
                                            Fingerprints(), synthetic=True)
        journal = SimpleNamespace(event=lambda *args, **kwargs: None)
        scripted = []

        class Script(AdaptivePool):
            def call(self, role, payload):
                if role == "qwen" and scripted:
                    result = demo.SyntheticPool.call(self, role, payload)
                    result["text"] = json.dumps(scripted.pop(0))
                    return result
                return super().call(role, payload)

        def run(name, *actions, question=q, **limits):
            scripted[:] = actions
            out = self.root / name
            prepared = demo.runner._prepare(question, None, Fingerprints(), protocol)
            result = demo.runner._condition(
                question, self.flag, *prepared, search, Script({}), config, protocol,
                {**budgets, "max_invalid_replies": 0, **limits}, out, "test", journal,
                paired_e=True)
            return result, read_json(out / "exposure.json")["adaptive_steps"]

        ask = {"type": "search_archive", "query": q["question"]}
        for name, sequence, dispatched, limits in (
                ("foreign", [ask, {"type": "open_source", "evidence_id": "other"}], 1, {}),
                ("repeat", [ask, ask], 1, {}),
                ("url", [{**ask, "query": "https://example.invalid"}], 0, {}),
                ("cap", [ask], 0, {"max_actions": 0}),
                ("requests", [ask], 0, {"max_model_calls": 1}),
                ("images", [ask], 0, {"max_total_images": 2}),
                ("reserve", [ask], 0, {"max_total_input_tokens": 8192}),
                ("invalid", [{"type": "crop_image", "bbox_xyxy": [-1, 0, 2, 3]}], 0, {})):
            with self.subTest(name=name):
                result, steps = run(name, *sequence, **limits)
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["costs"]["actions"], dispatched)
                self.assertFalse(steps[-1]["dispatched"])
                self.assertEqual(steps[-1]["validation"], "rejected")
        result, _ = run("tokens", ask, max_total_output_tokens=12)
        self.assertEqual((result["status"], result["costs"]["actions"]), ("error", 0))
        result, _ = run("expired", max_seconds=1e-10)
        self.assertEqual((result["status"], result["costs"]["qwen_requests"]), ("error", 0))
        crop = {"type": "crop_image", "coordinate_system": "region_crop_pixels",
                "region_id": q["region_id"], "bbox_xyxy": [0, 0, 5, 5],
                "observation_id": q["observations"][0]["observation_id"]}
        result, steps = run("repeated-crop", crop, crop)
        self.assertEqual((result["costs"]["actions"], result["status"]), (1, "error"))
        self.assertEqual(steps[-1]["error"], "Repeated action limit")

        original = search.search

        def empty_first(*args, **kwargs):
            result = original(*args, **kwargs)
            if args[1] == q["question"]:
                result.update(status="no_matches", matches=[], ranking=[])
            return result

        _, normal = run("usable")
        opens = [{"type": "open_source", "evidence_id": row["evidence_id"]}
                 for row in normal[0]["result"]["candidates"]]
        result, steps = run("both", ask, *opens)
        self.assertEqual((result["status"], result["costs"]["model_calls"]), ("completed", 5))
        hashes = [s["result"]["image_sha256"] for s in steps[1:3]]
        self.assertTrue(all(hashes))
        self.assertNotEqual(*hashes)
        self.assertEqual(steps[-1]["allowed"], ["final"])
        self.assertEqual(result["answer"]["citations"], [opens[-1]["evidence_id"]])
        result, steps = run("retry", ask, ask, opens[1], max_invalid_replies=1)
        self.assertEqual((result["status"], result["costs"]["invalid_replies"]), ("completed", 1))
        self.assertFalse(steps[1]["dispatched"])
        self.assertEqual(result["costs"]["budget_requests"], 5)
        with patch.object(search, "search", empty_first):
            _, changed = run("empty-first")
        self.assertEqual(normal[0]["arguments"], changed[0]["arguments"])
        self.assertEqual((normal[1]["action"], changed[1]["action"]),
                         ("open_source", "search_archive"))
        self.assertNotEqual(changed[0]["arguments"], changed[1]["arguments"])
        document = next(r for r in questions if r["question_id"] == "document")
        doc_only = {**document, "question": "Что в документе? Не используй архивные фото."}
        result, steps = run("doc-only", question=doc_only)
        self.assertEqual(result["decision"], "supported")
        self.assertIsNone(steps[1]["result"]["image_sha256"])
        self.assertEqual(result["costs"]["budget_images"], 6)
        for task in ("temporal_change", "earliest_evidence"):
            source = next(r for r in questions if r["task"] == task)
            for ban in ("Don't use the archive.", "Не ищи в архиве."):
                restricted = {**source, "question": ban}
                self.assertFalse(demo.runner.actions.tools.archive_allowed(restricted))
                result, steps = run(task + str(len(ban)), ask, question=restricted)
                self.assertNotIn("search_archive", steps[0]["allowed"])
                self.assertFalse(steps[0]["dispatched"])
                self.assertEqual(result["costs"]["retrieval_rounds"], 0)
                self.assertEqual([c["role"] for c in result["costs"]["calls"]], ["qwen"])


class PolicyDTest(PolicyFixture, unittest.TestCase):
    plus, rule = demo.runner.policy.MODES
    flag = "policy_d"

    @staticmethod
    def example(root, records=1, images=1):
        root = Path(root).resolve()
        PolicyDTest.inputs(root, records, images)
        return comparison_cli(root, "--policy-d", root / "plan/run.json", PolicyPool)

    def test_paired_actions_costs_and_denominators(self):
        root = self.root / "pair"
        with patch.object(demo.runner.controls, "selection", side_effect=AssertionError("Oracle used")):
            data = self.example(root)
        self.assertFalse((root / "plan" / demo.runner.controls.BINDING).exists())
        summary = data["summary"]
        self.assertEqual((summary["quality_status"], summary["trace_status"]), ("available", "available"))
        self.assertEqual(len(data["cases"]), 20)
        group, = summary["groups"]
        self.assertEqual(group["new_calls_d_minus_plus"], {"jina": -6, "qwen": 0})
        costs = read_json(root / "costs/costs.private.json")["conditions"]
        self.assertEqual(set(costs), {self.plus, self.rule})
        for mode, rounds, embeddings, missed, extra in ((self.plus, 10, 15, 0, 3), (self.rule, 6, 9, 1, 1)):
            measures = group["search_decisions"][mode]
            self.assertEqual((measures["questions"], measures["labelled"], measures["need_unknown"]),
                             (10, 8, 2))
            self.assertEqual(measures["missed_required_search"], missed)
            self.assertEqual(measures["missed_required_search_denominator"], 5)
            self.assertEqual((measures["avoidable_search"], measures["avoidable_search_denominator"]),
                             (extra, 3))
            self.assertEqual(measures["dispatched"], rounds)
            self.assertEqual(measures["structured_correct"], 6)
            self.assertEqual({k: v["questions"] for k, v in measures["by_task"].items()},
                             {"temporal_change": 3, "earliest_evidence": 2, "archival_qa": 5})
            self.assertEqual(costs[mode]["retrieval_calls"], rounds)
            self.assertEqual(costs[mode]["roles"]["jina"]["requests"], embeddings)
            self.assertEqual(costs[mode]["roles"]["qwen"]["requests"], 9)
        pair, = data["pairs"]
        self.assertEqual((pair["first"], pair["second"]), (self.plus, self.rule))
        self.assertEqual(pair["planned_questions"], 10)
        self.assertEqual((pair["independent_buildings"], pair["mean_paired_difference"]), (7, 0))
        cases = {r["question_id"]: r for r in data["cases"] if r["condition"] == self.rule}
        self.assertEqual(cases["needed"]["missed_required_search"], "yes")
        self.assertEqual(cases["needed"]["hit_at_k"], "not_applicable")
        self.assertEqual(cases["document"]["avoidable_search"], "yes")
        self.assertEqual(cases["short"]["avoidable_search"], "unknown")
        self.assertEqual(cases["zero"]["missed_required_search"], "unknown")
        for qid, reason in (("local", "temporal_pair"), ("needed", "temporal_pair"),
                            ("zero", "no_common_support"), ("restricted", "explicit_local_only")):
            decision = cases[qid]["search_decision"]
            self.assertEqual((decision["initiator"], decision["reason"]), ("code", reason))
            self.assertEqual(decision["version"], demo.runner.policy.VERSION)
            self.assertEqual(cases[qid]["search_dispatched"], "no")
            folder = root / "inference/questions" / qid / self.rule
            self.assertFalse(list(folder.glob("retrieval-*")))
            self.assertFalse(list((folder / "calls").glob("*-jina.json")))
        self.assertEqual(cases["zero"]["search_decision"]["inputs"]["common_pixels"], 0)
        self.assertEqual((cases["zero"]["answer_decision"], cases["zero"]["status"]),
                         ("incomparable", "abstained"))
        calls = root / "inference/questions/zero" / self.rule / "calls"
        request, = calls.glob("*-qwen.json")
        messages = read_json(request)["request"]["messages"]
        control = json.loads(messages[-1]["content"][0]["text"])
        self.assertEqual(control["required_decisions"], ["insufficient_data", "incomparable"])
        self.assertEqual(control["stage"], "answer")
        self.assertEqual(cases["local"]["search_decision"]["inputs"]["compared"],
                         cases["local"]["compared_observations"])

    def test_search_parity_delivery_and_failures(self):
        root = self.root / "pair"
        data = self.example(root)
        questions = root / "inference/questions"
        self.assertEqual(len(data["searches"]), 16)
        self.assertEqual(len({(r["question_id"], r["condition"]) for r in data["searches"]}), 16)
        self.assertTrue(all(r["initiator"] == "code" and r["round"] == 1 for r in data["searches"]))
        for qid in ("earlier", "document", "short", "empty", "tool-failure", "answer-failure"):
            folders = [questions / qid / mode for mode in (self.plus, self.rule)]
            logs = [read_json(p / "retrieval-01.json") for p in folders]
            self.assertEqual(logs[0]["arguments"], logs[1]["arguments"])
            for key in ("policy", "base_ranking", "policy_excluded", "ranking", "matches", "excluded"):
                self.assertEqual(*(log.get("result", {}).get(key) for log in logs))
            if qid == "tool-failure":
                continue
            requests = [read_json(next((p / "calls").glob("*-qwen.json")))["request"] for p in folders]
            for key in ("messages", "max_new_tokens", "max_input_tokens", "max_images"):
                self.assertEqual(requests[0][key], requests[1][key])
            if qid != "empty":
                images = [b for b in requests[1]["messages"][1]["content"] if b["type"] == "image"]
                image = read_json(folders[1] / "calls/001-jina.json")["request"]["image_paths"]
                self.assertEqual(image, [images[-1]["path"]])
        private = (sha256(root / "plan/run.json"), sha256(root / "public/answers.private.json"),
                   "PRIVATE_", "search_needed", "search_decision", "oracle", "supporting_evidence")
        for path in questions.glob("*/*/calls/*.json"):
            request = json.dumps(read_json(path)["request"])
            for value in private:
                self.assertNotIn(value, request)
        cases = {r["question_id"]: r for r in data["cases"] if r["condition"] == self.rule}
        date = read_json(questions / "earlier" / self.rule / "result.json")["answer"]["date_interval"]
        self.assertEqual((date["start"], date["end"], date["precision"]), ("2005-03", "2005-03", "month"))
        self.assertEqual(cases["earlier"]["archive_image_presentation"], "yes")
        self.assertEqual(cases["earlier"]["returned_ids"], ["early"])
        self.assertEqual(cases["restricted"]["citations"], cases["restricted"]["selected_observations"])
        wrong = cases["document"]
        self.assertEqual((wrong["archive_text_presentation"], wrong["verified_delivery"],
                          wrong["support_cited"], wrong["correct"]), ("yes", "yes", "yes", False))
        self.assertEqual(cases["short"]["truncated_ids"], ["doc-b4"])
        self.assertEqual(cases["short"]["verified_delivery"], "no")
        empty = cases["empty"]
        self.assertEqual((empty["search_outcome"], empty["returned_ids"], empty["status"]),
                         ("no_matches", [], "abstained"))
        self.assertEqual(empty["missed_required_search"], "no")
        self.assertEqual(empty["hit_at_k"], "unknown")
        for qid, outcome, count in (("tool-failure", "error", 0), ("answer-failure", "ok", 1)):
            case = cases[qid]
            self.assertTrue(case["technical_error"])
            self.assertEqual((case["search_outcome"], case["qwen_calls_logged"]), (outcome, count))
            self.assertEqual((case["search_dispatched"], case["verified_delivery"]), ("yes", "unknown"))

    def test_budget_block_and_withheld_pixels(self):
        data = self.example(self.root / "blocked", records=0)
        cases = {(r["question_id"], r["condition"]): r for r in data["cases"]}
        self.assertFalse(data["searches"])
        self.assertFalse(any(c["role"] == "jina" for c in data["calls"]))
        for qid in ("earlier", "document", "empty"):
            row = cases[qid, self.rule]
            self.assertEqual((row["search_dispatched"], row["search_outcome"]), ("no", "budget_blocked"))
            self.assertEqual((row["search_decision"]["intent"], row["search_decision"]["action"]),
                             ("search", "skip"))
            self.assertIn("cap exhausted", cases[qid, self.plus]["error"])
        self.assertEqual(cases["document", self.rule]["status"], "abstained")
        title = self.example(self.root / "titles", images=0)
        for row in title["cases"]:
            if row["question_id"] == "earlier":
                self.assertEqual((row["archive_title_presentation"], row["archive_image_presentation"]),
                                 ("yes", "no"))
                self.assertEqual((row["hit_at_k"], row["verified_delivery"]), ("yes", "no"))
                self.assertNotIn("early", row["citations"])

    def test_interrupted_embedding_preserves_dispatch_and_resume(self):
        root, _ = self.prepare_plans()
        original = demo.runner._condition
        for mode, missed, reused in ((self.plus, 0, 6), (self.rule, 1, 7)):
            run = self.root / ("interrupted-" + mode)
            folder = run / "questions/earlier" / mode

            def stop(role, request):
                self.assertEqual(role, "jina")
                ledger = read_json(folder / "costs.json")
                self.assertTrue(ledger["incomplete"])
                self.assertEqual(ledger["retrieval_rounds"], 1)
                self.assertEqual(ledger["calls"][0]["request"], request)
                self.assertEqual(ledger["pending_retrieval"]["query"], request["texts"][0])
                raise KeyboardInterrupt("first Jina call")

            def condition(question, which, *args, **kwargs):
                if which == mode and question["question_id"] == "earlier":
                    with patch.object(args[5], "call", side_effect=stop):
                        return original(question, which, *args, **kwargs)
                return original(question, which, *args, **kwargs)

            with patch.object(demo.runner, "_condition", side_effect=condition):
                with self.assertRaisesRegex(KeyboardInterrupt, "first Jina"):
                    self.execute(root, run)
            self.assertEqual(read_json(run / "run.json")["status"], "interrupted")
            cases, costs, stats, searches = self.inspect_pair(root, run, trace="partial")
            key = "earlier", mode
            row = cases[key]
            self.assertEqual(row["search_decision"]["intent"], "search")
            self.assertEqual((row["search_dispatched"], row["new_searches"]), ("yes", 1))
            self.assertEqual(row["missed_required_search"], "no")
            self.assertIsNone(row["returned_ids"])
            for field in ("search_outcome", "delivered", "archive_image_presentation",
                          "verified_delivery"):
                self.assertEqual(row[field], "unknown")
            search, = [s for s in searches if (s["question_id"], s["condition"]) == key]
            self.assertEqual((search["status"], search["delivered"]), ("unknown", "unknown"))
            self.assertIsNone(search["returned_ids"])
            self.assertEqual(costs[key]["retrieval_status_counts"], {"unknown": 1})
            self.assertTrue(costs[key]["incomplete"])
            jina = costs[key]["roles"]["jina"]
            self.assertEqual((jina["requests"], jina["incomplete_requests"]), (1, 1))
            self.assertEqual(stats[mode]["missed_required_search"], missed)
            self.assertEqual(stats[mode]["missed_required_search_denominator"], 2)
            if mode == self.plus:
                self.assertEqual(cases["earlier", self.rule]["search_dispatched"], "unknown")
            prior_hash = sha256(folder / "costs.json")
            resumed = self.root / ("resumed-" + mode)
            self.execute(root, resumed, run)
            cases, costs, stats, _ = self.inspect_pair(root, resumed)
            self.assertEqual(sha256(folder / "costs.json"), prior_hash)
            self.assertEqual(sum(c["reused"] for c in cases.values()), reused)
            self.assertEqual(cases[key]["new_searches"], 1)
            self.assertIsNone(cases[key]["original_searches"])
            self.assertEqual(cases[key]["verified_delivery"], "yes")
            self.assertEqual(costs[key]["roles"]["jina"]["requests"], 2)
            self.assertEqual(stats[self.rule]["missed_required_search"], 1)
            self.assertEqual(stats[self.rule]["missed_required_search_denominator"], 5)
            cached = "needed", self.plus
            self.assertEqual(cases[cached]["new_searches"], 0)
            self.assertEqual(cases[cached]["original_searches"], 1)
            self.assertEqual(costs[cached]["roles"]["jina"]["requests"], 0)
            self.assertEqual(costs[cached]["source_costs"],
                             read_json(run / "questions/needed" / self.plus / "costs.json"))

    def test_timeout_before_dispatch_and_empty_round(self):
        root, _ = self.prepare_plans()
        run = self.root / "timed"
        original = demo.runner._condition
        entered = {}

        def condition(question, mode, *args, **kwargs):
            if question["question_id"] != "earlier":
                return original(question, mode, *args, **kwargs)
            search = args[4]
            policy = run / "questions/earlier" / mode / "fixed_query_policy.json"
            expired = self.config["budgets"]["max_seconds"] + 1.
            clock = SimpleNamespace(monotonic=lambda: expired if policy.is_file() else 0.)
            with patch.object(demo.runner, "time", clock), patch.object(
                search, "search", wraps=search.search
            ) as called:
                result = original(question, mode, *args, **kwargs)
                entered[mode] = called.call_count
                return result

        with patch.object(demo.runner, "_condition", side_effect=condition):
            self.execute(root, run)
        self.assertEqual(entered, {self.plus: 0, self.rule: 0})
        cases, costs, stats, searches = self.inspect_pair(root, run)
        self.assertFalse(any(s["question_id"] == "earlier" for s in searches))
        for mode, missed in ((self.plus, 1), (self.rule, 2)):
            row = cases["earlier", mode]
            self.assertEqual(row["search_decision"]["action"], "search")
            self.assertEqual((row["status"], row["search_dispatched"]), ("error", "no"))
            self.assertEqual((row["search_outcome"], row["search_block_reason"]),
                             ("budget_blocked", "time_budget_exhausted"))
            self.assertIn("time budget exhausted", row["error"])
            self.assertEqual(row["missed_required_search"], "yes")
            self.assertEqual(stats[mode]["missed_required_search"], missed)
            self.assertEqual(stats[mode]["missed_required_search_denominator"], 5)
            self.assertEqual(costs["earlier", mode]["retrieval_calls"], 0)
            self.assertEqual(costs["earlier", mode]["retrieval_status_counts"], {})
            for role in ("jina", "qwen"):
                self.assertEqual(costs["earlier", mode]["roles"][role]["requests"], 0)
            empty = cases["empty", mode]
            self.assertEqual(empty["search_dispatched"], "yes")
            self.assertEqual(empty["search_outcome"], "no_matches")
            self.assertEqual(costs["empty", mode]["retrieval_calls"], 1)
            self.assertEqual(costs["empty", mode]["roles"]["jina"]["requests"], 0)

    def test_unconfirmed_dispatch_stays_unknown(self):
        root, _ = self.prepare_plans()
        run = self.root / "intent-only"
        original = demo.runner._condition

        def condition(question, mode, *args, **kwargs):
            if mode == self.rule and question["question_id"] == "earlier":
                with patch.object(demo.runner.controls, "query_policy",
                                  side_effect=KeyboardInterrupt):
                    return original(question, mode, *args, **kwargs)
            return original(question, mode, *args, **kwargs)

        with patch.object(demo.runner, "_condition", side_effect=condition):
            with self.assertRaises(KeyboardInterrupt):
                self.execute(root, run)
        cases, costs, stats, _ = self.inspect_pair(root, run, trace="partial")
        key = "earlier", self.rule
        self.assertEqual(cases[key]["search_decision"]["action"], "search")
        for field in ("search_dispatched", "search_outcome", "missed_required_search",
                      "verified_delivery"):
            self.assertEqual(cases[key][field], "unknown")
        self.assertTrue(costs[key]["incomplete"])
        self.assertIsNone(costs[key]["retrieval_calls"])
        self.assertEqual(stats[self.rule]["missed_required_search_denominator"], 1)
        # v1 saved this same zero while waiting for the first Jina reply.
        folder = run / "questions/earlier" / self.rule
        legacy = metrics.factual.costs.case_costs({"status": "missing"}, folder, read_json,
                                                  policy_version=demo.runner.policy.LEGACY_VERSION)
        self.assertIsNone(legacy["retrieval_calls"])

    def test_partial_plan_identity_and_resume_costs(self):
        original, revised = self.prepare_plans()
        run_condition = demo.runner._condition
        for error, status in ((KeyboardInterrupt, "interrupted"), (RuntimeError, "failed")):
            def stop(question, *args, **kwargs):
                if question["question_id"] == "short":
                    raise error("synthetic stop")
                return run_condition(question, *args, **kwargs)

            partial = self.root / status
            with patch.object(demo.runner, "_condition", side_effect=stop), self.assertRaises(error):
                self.execute(original, partial)
            self.assertEqual(read_json(partial / "run.json")["status"], status)
            scores = self.score(original, partial, status + "-score")
            self.assertEqual(len(read_json(scores)["cases"]), 20)
            with self.assertRaisesRegex(ValueError, "different frozen plan"):
                self.score(revised, partial, status + "-wrong-score")
            with self.assertRaisesRegex(ValueError, "different frozen plan"):
                self.execute(revised, revised / status, partial)
            for root, quality in ((original, "available"), (revised, "incompatible")):
                audit = root / (status + "-diagnosis")
                summary = diagnostic.diagnose(partial, audit, plan=root / "plan/plan.private.json",
                                              metrics=scores)
                self.assertEqual((summary["quality_status"], summary["trace_status"]), (quality, "partial"))
                decisions = summary["groups"][0]["search_decisions"][self.rule]
                self.assertEqual(decisions["dispatch_unknown"], 4)
                self.assertEqual(decisions["labelled"], 8 if root == original else 0)
                if root == revised:
                    for field in ("missed_required_search", "avoidable_search"):
                        self.assertEqual(decisions[field], "unknown")
                        self.assertEqual(decisions[field + "_denominator"], 0)
        continued = self.root / "continued"
        self.execute(original, continued, self.root / "interrupted")
        scores = self.score(original, continued, "after")
        audit = self.root / "continued-diagnosis"
        summary = diagnostic.diagnose(continued, audit, plan=original / "plan/plan.private.json",
                                      metrics=scores)
        self.assertEqual((summary["quality_status"], summary["trace_status"]), ("available", "available"))
        costs = read_json(audit / "diagnosis.private.json")["costs"]
        cached = [r for r in costs if r["reused_result"]]
        self.assertEqual(len(cached), 12)
        for row in cached:
            folder = self.root / "interrupted/questions" / row["question_id"] / row["condition"]
            self.assertEqual(row["source_costs"], read_json(folder / "result.json")["costs"])
            self.assertEqual((row["retrieval_calls"], row["result_cache_hits"]), (0, 1))
        manifest = read_json(continued / "run.json")
        del manifest["policy_plan"]
        write_json(continued / "run.json", manifest)
        with self.assertRaises(FileNotFoundError):
            self.execute(original, self.root / "unbound", continued)
        with self.assertRaises(FileNotFoundError):
            self.score(original, continued, "unbound-score")
        summary = diagnostic.diagnose(continued, self.root / "unbound-audit",
                                      plan=original / "plan/plan.private.json", metrics=scores)
        self.assertEqual((summary["quality_status"], summary["trace_status"]),
                         ("insufficient_artifacts", "available"))

    def test_public_archive_request_and_prohibition(self):
        src = self.root / "inputs"
        self.inputs(src)
        changes = {
            "restricted": "Когда впервые видно повреждение на этих снимках? Не ищи в архиве.",
            "earlier": "Среди показанных наблюдений нет снимков до 2009 года. Проверь архив. "
                       "Есть ли более раннее свидетельство повреждения?",
        }
        decisions = read_json(src / "decisions.json")
        for entry in decisions["decisions"]:
            if entry["question_id"] in changes:
                entry["reviewed_question"] = changes[entry["question_id"]]
        root = self.root / "reworded"
        root.mkdir()
        write_json(root / "decisions.json", decisions)
        qa.review(src / "candidates.json", root / "decisions.json", root / "review",
                  reviewed_gallery_only=True)
        qa.export(root / "review/reviewed.json", root / "public")
        self.config = read_json(src / "config.json")
        self.options = dict(archive_index=src / "index/index.json", synthetic=True,
                            protocol=read_json(src / "protocol.json"))
        metrics.plan(root / "public/questions.json", root / "public/answers.private.json",
                     src / "inventory/inventory.json", self.config, root / "plan",
                     policy_d=True, **self.options)
        run = root / "inference"
        self.execute(root, run)
        cases, costs, stats, _ = self.inspect_pair(root, run)
        restricted = cases["restricted", self.rule]
        self.assertEqual(restricted["search_decision"]["reason"], "explicit_local_only")
        self.assertEqual(restricted["search_dispatched"], "no")
        self.assertEqual(restricted["archive_presentation"], "no")
        self.assertEqual(costs["restricted", self.rule]["roles"]["jina"]["requests"], 0)
        self.assertEqual(cases["restricted", self.plus]["archive_image_presentation"], "yes")
        self.assertEqual(costs["restricted", self.plus]["roles"]["jina"]["requests"], 2)
        folder = run / "questions/restricted" / self.rule
        self.assertFalse(list(folder.glob("retrieval-*.json")))
        self.assertTrue(all(r["origin"] == "local_photo"
                            for r in read_json(folder / "exposure.json")["evidence"].values()))
        messages = read_json(folder / "calls/000-qwen.json")["request"]["messages"]
        self.assertEqual(len(messages), 3)  # System, local photos, answer contract.
        self.assertNotIn('"early"', json.dumps(messages))
        self.assertEqual(stats[self.rule]["missed_required_search"], 1)
        requests, logs = [], []
        for mode in (self.plus, self.rule):
            key = "earlier", mode
            self.assertEqual(cases[key]["new_searches"], 1)
            self.assertEqual(cases[key]["returned_ids"], ["early"])
            self.assertEqual(cases[key]["archive_image_presentation"], "yes")
            self.assertEqual(costs[key]["roles"]["jina"]["requests"], 2)
            folder = run / "questions/earlier" / mode
            requests.append(read_json(folder / "calls/002-qwen.json")["request"]["messages"])
            logs.append(read_json(folder / "retrieval-01.json"))
        self.assertEqual(requests[0], requests[1])
        self.assertEqual(logs[0]["arguments"], logs[1]["arguments"])
        for field in ("policy", "base_ranking", "excluded", "policy_excluded",
                      "ranking", "matches"):
            self.assertEqual(logs[0]["result"][field], logs[1]["result"][field])
        policy = demo.runner.policy
        for text, answer in (("Ответь только по двум предоставленным снимкам", True),
                             ("Do not search in the archive", True),
                             ("Не только по двум предоставленным снимкам. Проверь архив.", False),
                             ("Among the supplied photos none is older. Check the archive.", False)):
            self.assertEqual(policy.local_scope(text, policy.VERSION), answer)
        self.assertFalse(policy.local_scope(changes["restricted"], policy.LEGACY_VERSION))
        self.assertTrue(policy.local_scope(changes["earlier"], policy.LEGACY_VERSION))
        contract = read_json(run / "contract.json")
        self.assertEqual(contract[self.rule]["version"], "2026-12-18-v4")
        contract[self.rule]["version"] = policy.LEGACY_VERSION
        questions = read_json(root / "public/questions.json")["questions"]
        with self.assertRaisesRegex(ValueError, r"Different B\+/D implementation"):
            policy.verify_policy(contract, questions)

    def test_archive_access_depends_on_the_excluded_source(self):
        policy = demo.runner.policy
        modifier = "Что сообщает документ? Не используй архивные фотографии."
        self.assertFalse(policy.local_scope(modifier, policy.VERSION))
        self.assertFalse(policy.local_scope(modifier, policy.V3))
        self.assertTrue(policy.local_scope(modifier, policy.V2))
        self.assertTrue(policy.local_scope(modifier, policy.LEGACY_VERSION))
        self.assertFalse(policy.local_scope("Ответьте без использования архивных снимков.", policy.VERSION))
        for ban in ("Don't use the archive.", "Don’t use the archive.", "Answer without using the archive."):
            for version in (policy.LEGACY_VERSION, policy.V2, policy.V3):
                self.assertFalse(policy.local_scope(ban, version))
            for task in ("temporal_change", "earliest_evidence"):
                self.assertFalse(policy.local_scope(ban, policy.VERSION, task=task))
        for task in ("temporal_change", "earliest_evidence"):
            self.assertTrue(policy.local_scope(modifier, policy.VERSION, task=task))
        for text in ("Не используй архив.", "Не ищи в архиве.", "Do not use the archive.",
                     "Не используй архив. " + modifier, modifier + " Не ищи в архиве.",
                     "Не используй архив. Фотографии приложены.",
                     "Do not use the archive. Do not use archival photographs.",
                     "Don't use the archive.", "Don’t use the archive.",
                     "DON’T   USE\tthe\nARCHIVE.", "Answer without using the archive.",
                     "Don't use archival photographs. Don't use the archive.",
                     "Don't use the archive. Don't use archival photographs."):
            with self.subTest(text=text):
                self.assertTrue(policy.local_scope(text, policy.VERSION))
        for text in ("Don't use archival photographs.", "Answer without using archival photographs.",
                     "Don’t use the photograph. Check the archive.",
                     "Answer without using captions. What does the archive say?"):
            with self.subTest(text=text):
                self.assertFalse(policy.local_scope(text, policy.VERSION))

    def test_public_scope_invalid_inputs_and_stale_review(self):
        root = self.root / "original"
        self.inputs(root)
        questions = read_json(root / "public/questions.json")["questions"]
        q = next(r for r in questions if r["question_id"] == "earlier")
        config = read_json(root / "config.json")
        protocol, _ = demo.runner.protocol_config(config, read_json(root / "protocol.json"))
        prepared = demo.runner._prepare(q, None, Fingerprints(), protocol)[0]
        for text, action in (("Только по предоставленным снимкам", "local"),
                             ("Только на этих двух фото", "local"),
                             ("Без обращения к архиву", "local"),
                             ("Не только среди показанных наблюдений, проверь архив", "search"),
                             ("Among the supplied observations", "local"),
                             ("Only use the two provided images", "local"),
                             ("Есть ли снимки до 2009 года?", "search")):
            choice = demo.runner.policy.choice(self.rule, {**q, "question": text}, prepared, protocol)
            self.assertEqual(choice["action"], action)
        with self.assertRaisesRegex(ValueError, "required dates"):
            demo.runner._prepare({**q, "observations": q["observations"][:1]}, None, Fingerprints(), protocol)
        with self.assertRaisesRegex(ValueError, "independent boolean"):
            demo.runner.policy.check_review({"local": {"search_needed": 1}}, "corpus")
        # Exercise the ordinary document review independently of the earliest binding.
        review = read_json(root / "decisions.json")
        for row in review["decisions"]:
            if row["question_id"] == "earlier":
                row["label"] = {"assessment": "insufficient_evidence", "observability": "unknown",
                                "reference_answer": "unknown", "limitations": ["no match"],
                                "archival_stratum": True}
        decisions = root / "2026-12-17-doc-decisions.json"
        write_json(decisions, review)
        qa.review(root / "candidates.json", decisions, root / "doc-review", reviewed_gallery_only=True)
        qa.export(root / "doc-review/reviewed.json", root / "doc-export")
        path = root / "fixture/2026-12-17-policy.json"
        package = read_json(path)
        next(r for r in package["records"] if r["evidence_id"] == "doc-b5")["source_text"] = "noise"
        replacement = path.with_name("2026-12-17-replacement.json")
        write_json(replacement, package)
        demo.archive.import_archive(replacement, root / "changed-archive")
        demo.archive.index_archive(root / "changed-archive/corpus.json", config, root / "changed-index",
                                   text_chars=40, synthetic=True, pool_factory=demo.SyntheticPool)
        with self.assertRaisesRegex(ValueError, "Reviewed support .* corpus hashes differ"):
            metrics.plan(root / "doc-export/questions.json", root / "doc-export/answers.private.json",
                         root / "inventory/inventory.json", config, root / "bad-plan",
                         archive_index=root / "changed-index/index.json", policy_d=True, synthetic=True)


class PolicyETest(PolicyFixture, unittest.TestCase):
    rule, template = demo.runner.template.MODES
    flag = "policy_e"

    @classmethod
    def example(cls, root, records=1, images=0):
        root = Path(root).resolve()
        cls.inputs(root, records, images)
        return comparison_cli(root, "--policy-e", root / "plan/run.json", PolicyPool)

    @staticmethod
    def request(folder):
        path, = (folder / "calls").glob("*-qwen.json")
        request = read_json(path)["request"]
        request.pop("timeout_seconds")
        return request

    def test_pair(self):
        root = self.root / "pair"
        with patch.object(demo.runner.controls, "selection", side_effect=AssertionError("Oracle used")):
            data = self.example(root)
        self.assertEqual(data["summary"]["trace_status"], "available", data.get("issues"))
        self.assertEqual(data["summary"]["quality_status"], "available", data.get("issues"))
        contract = read_json(root / "inference/contract.json")
        self.assertEqual(contract, read_json(root / "plan/plan.private.json")["execution_contract"])
        self.assertEqual(contract[self.rule]["version"], "2026-12-18-v4")
        self.assertEqual(contract[self.template]["version"], "2026-12-18-v4")
        self.assertEqual(contract[self.template]["route"], contract[self.rule]["version"])
        self.assertEqual(contract[self.rule]["public_terms"], demo.runner.policy.public_terms())
        self.assertIn("archival_qa_ban", contract[self.rule]["public_terms"])
        self.assertEqual(contract[self.template]["public_terms"]["photo_exclusion"],
                         contract[self.rule]["public_terms"]["photo_exclusion"])
        self.assertEqual(contract[self.rule]["public_terms"]["photo_exclusion"],
                         demo.runner.policy.PHOTO_EXCLUSION.pattern)
        with patch.dict(contract[self.rule]["public_terms"], photo_exclusion="changed"):
            self.assertFalse(demo.runner.valid_conditions(contract))
        with patch.dict(contract[self.rule]["public_terms"], archival_qa_ban="changed"):
            self.assertFalse(demo.runner.valid_conditions(contract))
        for prior in (demo.runner.policy.V2, demo.runner.policy.V3):
            with patch.dict(contract[self.template], route=prior):
                self.assertFalse(demo.runner.valid_conditions(contract))
            with patch.dict(contract[self.template], version=prior):
                self.assertFalse(demo.runner.valid_conditions(contract, replay=True))
            with patch.dict(contract[self.rule], version=prior):
                self.assertFalse(demo.runner.valid_conditions(contract, replay=True))
        for module in (demo.runner.policy, demo.runner.template):
            path = Path(module.__file__)
            self.assertEqual(contract["implementation_sha256"][path.name], sha256(path))
            with patch.dict(contract["implementation_sha256"], {path.name: "0" * 64}):
                self.assertFalse(demo.runner.valid_conditions(contract))
        self.assertEqual(contract[self.template], demo.runner.template.specification())
        with patch.dict(contract[self.template], version="2026-12-17-v1"):
            self.assertFalse(demo.runner.valid_conditions(contract))
        with patch.dict(contract[self.template]["public_terms"], photo_exclusion="changed"):
            self.assertFalse(demo.runner.valid_conditions(contract))
        with patch.dict(demo.runner.template.NODES, check="changed predicate"):
            self.assertFalse(demo.runner.valid_conditions(contract))
        with patch.dict(contract["implementation_sha256"], {Path(demo.runner.__file__).name: "0" * 64}):
            self.assertFalse(demo.runner.valid_conditions(contract))
        self.assertEqual(contract["conditions"], [self.rule, self.template])
        self.assertFalse((root / "plan" / demo.runner.controls.BINDING).exists())
        pair, = data["pairs"]
        self.assertEqual((pair["first"], pair["second"]), (self.rule, self.template))
        self.assertEqual((pair["planned_questions"], pair["independent_buildings"]), (11, 7))
        group, = data["summary"]["groups"]
        self.assertEqual(group["new_calls_e_minus_d"], {"jina": 0, "qwen": 0})
        for mode in (self.rule, self.template):
            trace = group["trace"][mode]
            self.assertEqual((trace["new_searches_observed"], trace["technical_errors"]), (7, 2))
            self.assertEqual([trace["roles"][role]["requests"] for role in ("jina", "qwen")], [11, 10])
            self.assertEqual(group["quality"][mode]["questions"], 11)
        self.assertEqual(len(data["cases"]), 22)
        cases = {(r["question_id"], r["condition"]): r for r in data["cases"]}
        questions = root / "inference/questions"
        for qid in {r["question_id"] for r in data["cases"]}:
            d, e = (cases[qid, m] for m in (self.rule, self.template))
            for field in ("search_decision", "search_dispatched", "returned_ids", "planned_ids",
                          "attempted_ids", "executed_ids", "delivered_image_ids", "delivered_passage_ids"):
                self.assertEqual(d[field], e[field], (qid, field))
            folders = [questions / qid / m for m in (self.rule, self.template)]
            if d["search_dispatched"] == "yes":
                logs = [read_json(p / "retrieval-01.json") for p in folders]
                self.assertEqual(logs[0]["arguments"], logs[1]["arguments"])
                for key in ("policy", "base_ranking", "ranking", "matches", "excluded", "policy_excluded"):
                    self.assertEqual(*(log.get("result", {}).get(key) for log in logs))
            else:
                self.assertIn(qid, ("local", "needed", "zero", "restricted"))
            if qid == "tool-failure":
                self.assertEqual(e["required_steps"], ["route", "search"])
                self.assertEqual(e["completed_steps"], ["route"])
                self.assertIsNone(e["executed_ids"])
                continue
            left, right = map(self.request, folders)
            if qid in ("photo", "earlier", "empty"):
                self.assertEqual((d["final_action"], e["final_action"]), ("allow_answer", "abstain_only"))
                block = right["messages"][-1]["content"][0]
                control = json.loads(block["text"])
                self.assertEqual(control.pop("required_decisions"), ["insufficient_data", "incomparable"])
                self.assertTrue(control.pop("selected_abstention_reason"))
                block["text"] = json.dumps(control, ensure_ascii=False)
                self.assertEqual(e["status"], "abstained")
            self.assertEqual(left, right, qid)
            if qid == "answer-failure":
                self.assertTrue(e["attempted_ids"])
                self.assertEqual((e["matched"], e["delivered"]), ("yes", "unknown"))
                for field in ("executed_ids", "delivered_image_ids", "delivered_passage_ids", "cited_ids"):
                    self.assertIsNone(e[field])
                self.assertNotIn("delivery", e["completed_steps"])
            else:
                self.assertEqual(e["required_steps"], e["completed_steps"])
        photo = cases["photo", self.template]
        self.assertEqual((photo["matched"], photo["delivered"]), ("yes", "no"))
        self.assertEqual(photo["delivered_title_ids"], ["early"])
        self.assertNotIn("early", photo["delivered_image_ids"])
        self.assertIn("early", photo["executed_ids"])
        self.assertEqual(cases["photo", self.rule]["answer_decision"], "supported")
        self.assertEqual(photo["evidence_check"]["usable_ids"], [])
        self.assertEqual(cases["earlier", self.template]["evidence_check"]["requirement"], "dated_archive_photo")
        self.assertEqual(cases["restricted", self.template]["answer_decision"], "earliest_presence")
        self.assertEqual(cases["zero", self.template]["final_action"], "abstain_only")
        self.assertEqual(cases["local", self.template]["answer_decision"], "no_change")
        self.assertEqual(cases["empty", self.template]["returned_ids"], [])
        doc = cases["document", self.template]
        self.assertEqual((doc["matched"], doc["delivered"]), ("yes", "yes"))
        self.assertEqual(doc["delivered_passage_ids"], doc["cited_ids"])
        self.assertEqual((doc["answer_decision"], doc["correct"]), ("supported", True))
        self.assertEqual(cases["short", self.template]["verified_delivery"], "no")
        self.assertEqual(cases["short", self.template]["final_action"], "allow_answer")
        steps = [s for s in data["steps"] if s["question_id"] == "document" and s["condition"] == self.template]
        self.assertEqual([s["node"] for s in steps], list(demo.runner.template.NODES))
        self.assertEqual(steps[1]["call_indices"], [0, 1])
        self.assertEqual(steps[4]["call_indices"], [2])
        for s in steps:
            self.assertTrue(s["predicate"] and s["reason"] and s["input_ids"] and s["evidence_ids"])

    def _wording_run(self, name, question, pool=PolicyPool):
        """Freeze a new wording against the same index. The original keys do not grade it."""
        work = self.root / name
        work.mkdir()
        decisions = read_json(self.root / "decisions.json")
        for row in decisions["decisions"]:
            if row["question_id"] in ("document", "photo"):
                row["reviewed_question"] = question
        write_json(work / "decisions.json", decisions)
        qa.review(self.root / "candidates.json", work / "decisions.json", work / "review",
                  reviewed_gallery_only=True)
        qa.export(work / "review/reviewed.json", work / "public")
        public = work / "public/questions.json"
        config = read_json(self.root / "config.json")
        options = dict(archive_index=self.root / "index/index.json", synthetic=True,
                       protocol=read_json(self.root / "protocol.json"))
        metrics.plan(public, work / "public/answers.private.json", self.root / "inventory/inventory.json",
                     config, work / "plan", policy_e=True, **options)
        run = work / "inference"
        demo.runner.run(public, config, run, policy_e=work / "plan/run.json", pool_factory=pool, **options)
        summary = diagnostic.diagnose(run, work / "diagnosis")
        self.assertEqual(summary["trace_status"], "available")
        return run / "questions", read_json(work / "diagnosis/diagnosis.private.json")

    def test_document_with_photos_excluded(self):
        self.inputs(self.root, images=1)
        prior = {}

        def retrieval_state(folder):
            exposure = read_json(folder / "exposure.json")
            ranks = read_json(folder / "retrieval-01.json")["result"]["ranking"]
            return ranks, exposure["evidence"], exposure["search_decision"]

        for name, question in (
            ("control", "Что сообщает документ?"),
            ("restriction", "Что сообщает документ? Не используй фотографии."),
            ("english", "What does the document say? Do not use photographs."),
            ("archive_ru", "Что сообщает документ? Не используй архивные фотографии."),
            ("old_ru", "Что сообщает документ? Не используй старые фотографии."),
            ("archive_en", "What does the document say? Do not use archival photographs."),
            ("contracted", "What does the document say? Don't use archival photographs."),
            ("without", "What does the document say? Answer without using archival photographs."),
        ):
            questions, data = self._wording_run(name, question)
            for qid, source in (("document", "doc-b5"), ("photo", "early")):
                with self.subTest(wording=name, case=qid):
                    folder = questions / qid / self.template
                    for mode in (self.rule, self.template):
                        row, = [r for r in data["cases"] if (r["question_id"], r["condition"]) == (qid, mode)]
                        self.assertEqual(row["search_decision"]["reason"], "open_archive_task")
                        self.assertEqual((row["search_dispatched"], row["new_searches"]), ("yes", 1))
                        arm = questions / qid / mode
                        self.assertEqual(len(list((arm / "calls").glob("*-jina.json"))), 2)
                        if qid == "document":
                            self.assertEqual(row["delivered_passage_ids"], [source])
                            self.assertEqual((row["answer_decision"], row["citations"]), ("supported", [source]))
                        else:
                            self.assertIn(source, row["delivered_image_ids"])
                    state = retrieval_state(folder)
                    self.assertEqual(retrieval_state(questions / qid / self.rule), state)
                    self.assertEqual(prior.setdefault(qid, state), state)
                    passage = qid == "document"
                    usable = [source] if passage else []
                    action = "allow_answer" if passage else "abstain_only"
                    decision = "supported" if passage else "insufficient_data"
                    check = read_json(folder / "exposure.json")["evidence_check"]
                    self.assertEqual(check["requirement"], "document_passage")
                    self.assertEqual(check["photo_ids"], [] if passage else [source])
                    self.assertEqual(check["passage_ids"], usable)
                    self.assertEqual((check["action"], check["usable_ids"]), (action, usable))

                    messages = self.request(folder)["messages"]
                    self.assertEqual(json.loads(messages[1]["content"][0]["text"])["question"], question)
                    metadata, images = demo.runner.template.request_blocks(messages)
                    self.assertEqual(source in images, not passage)
                    if passage:
                        self.assertIn("proof", metadata[source]["source_excerpt"])
                    control = json.loads(messages[-1]["content"][0]["text"])
                    self.assertEqual(control.get("required_decisions"),
                                     None if passage else ["insufficient_data", "incomparable"])
                    reply = read_json(folder / "reply-001.json")
                    self.assertIsNone(reply["validation_error"])
                    raw = json.loads(read_json(reply["source_call"])["response"]["text"])
                    self.assertEqual(raw, reply["normalized_final"])
                    self.assertEqual(raw, read_json(folder / "final_raw.json"))
                    self.assertEqual((raw["decision"], raw["citations"]), (decision, [source]))
                    if not passage:
                        self.assertEqual(raw["limitations"], [control["selected_abstention_reason"]])
                    final = read_json(folder / "result.json")
                    self.assertEqual((final["decision"], final["answer"]["citations"]), (decision, [source]))

                    steps = {s["node"]: s for s in data["steps"]
                             if s["condition"] == self.template and s["question_id"] == qid}
                    self.assertEqual(steps["check"]["action"], "document_passage")
                    self.assertEqual(steps["check"]["result"], action)
                    self.assertEqual(steps["check"]["evidence_ids"], usable)
                    self.assertEqual(steps["generate"]["action"], action)
                    self.assertIn(source, steps["delivery"]["evidence_ids"])
                    self.assertEqual(steps["validate"]["result"], decision)
                    self.assertEqual(steps["validate"]["evidence_ids"], [source])
                    self.assertTrue(steps["validate"]["complete"])

    def test_full_archive_ban_keeps_both_arms_local(self):
        self.inputs(self.root, images=1)
        for name, text in (
            ("ban", "Что сообщает документ? Не используй архив."),
            ("search", "Что сообщает документ? Не ищи в архиве."),
            ("english", "What does the document say? Do not use the archive."),
            ("both", "Что сообщает документ? Не используй архивные фотографии. Не ищи в архиве."),
            ("contracted", "What does the document say? Don't use the archive."),
            ("curly", "What does the document say? Don’t use the archive."),
            ("without", "What does the document say? Answer without using the archive."),
            ("combined", "What does the document say? Don't use archival photographs. Don't use the archive."),
        ):
            questions, data = self._wording_run(name, text)
            public = read_json(questions.parent / "questions.json")["questions"]
            observations = {q["question_id"]: q["observations"] for q in public}
            frozen = read_json(questions.parent / "contract.json")[self.rule]
            cases = {(r["question_id"], r["condition"]): r for r in data["cases"]}
            for qid, mode in (("document", self.rule), ("document", self.template),
                              ("photo", self.rule), ("photo", self.template)):
                with self.subTest(wording=name, case=qid, mode=mode):
                    row = cases[qid, mode]
                    self.assertEqual(row["search_decision"]["reason"], "explicit_local_only")
                    self.assertEqual(digest(row["search_decision"]), frozen["decisions"][qid])
                    self.assertEqual((row["search_dispatched"], row["new_searches"]), ("no", 0))
                    folder = questions / qid / mode
                    self.assertFalse(list(folder.glob("retrieval-*.json")))
                    self.assertFalse(list((folder / "calls").glob("*-jina.json")))
                    costs = read_json(folder / "costs.json")
                    self.assertEqual(costs["retrieval_rounds"], 0)
                    self.assertEqual([call["role"] for call in costs["calls"]], ["qwen"])
                    messages = self.request(folder)["messages"]
                    self.assertEqual(len(messages), 3)  # System, local input, final control.
                    self.assertEqual(json.loads(messages[1]["content"][0]["text"])["question"], text)
                    control = json.loads(messages[-1]["content"][0]["text"])
                    self.assertEqual(control["archive_state"]["exposed_archive_evidence_ids"], [])
                    self.assertEqual(control["archive_state"]["search_status"], "not_searched")
                    local = {o["observation_id"]: o["rgb_sha256"] for o in observations[qid]}
                    metadata, images = demo.runner.template.request_blocks(messages)
                    self.assertEqual(len(local), 2)
                    self.assertEqual(set(metadata), set(local))
                    self.assertTrue(all(v["origin"] == "local_photo" for v in metadata.values()))
                    self.assertEqual({k: sha256(path) for k, path in images.items()}, local)
                    self.assertCountEqual(row["delivered_image_ids"], local)
                    self.assertEqual(row["delivered_passage_ids"], [])
                    saved = json.dumps(messages)
                    for token in ("doc-b5", "early", "source_excerpt", "source_page_url", "proof"):
                        self.assertNotIn(token, saved)
                    self.assertEqual((row["answer_decision"], row["citations"]), ("insufficient_data", []))
                    if mode == self.template:
                        self.assertEqual(row["evidence_check"]["requirement"], "document_passage")
                        self.assertEqual(row["final_action"], "abstain_only")

    def test_photo_exclusion_is_local_to_the_mention(self):
        for text in ("Что видно на фотографии из документа?",
                     "What does the photograph in the document show?",
                     "Do not use photographs. What does the map image in the document show?",
                     "Не используй старые фотографии. Что видно на новой фотографии документа?",
                     "Do not use archival photographs. What does the new photograph in the document show?",
                     "Не используй архив. Что видно на фотографии из документа?"):
            question = {"task": "archival_qa", "question": text}
            self.assertEqual(demo.runner.template.requirement(question, {}), "archive_photo")
        for text in ("Не используйте снимки. Что сообщает документ?", "Ответьте без фотографий.",
                     "Don't use any photos.", "What does the text say? Answer without using the images.",
                     "Что сообщает документ? НЕ ИСПОЛЬЗУЙТЕ   архивные снимки.",
                     "Что сообщает документ без старых фотографий?",
                     "Answer without using any old pictures.",
                     "What does the document say? Don't use the archival photographs."):
            question = {"task": "archival_qa", "question": text}
            self.assertEqual(demo.runner.template.requirement(question, {}), "document_passage")
        previous = {"version": demo.runner.policy.V2}
        for text, expected in (("Do not use photographs.", "document_passage"),
                               ("Do not use archival photographs.", "archive_photo"),
                               ("Не используй архивные фотографии.", "archive_photo")):
            question = {"task": "archival_qa", "question": text}
            self.assertEqual(demo.runner.template.requirement(question, previous), expected)

    def test_same_candidate_with_and_without_pixels(self):
        root, _ = self.prepare_plans()
        shown = self.root / "shown"
        self.execute(root, shown)
        cases, _, _, _ = self.inspect_pair(root, shown)
        hidden = self.root / "hidden"
        self.options["protocol"]["max_archive_images"] = 0
        masked = self.root / "masked"
        masked.mkdir()
        shutil.copytree(root / "public", masked / "public")
        metrics.plan(masked / "public/questions.json", masked / "public/answers.private.json",
                     root / "inventory/inventory.json", self.config, masked / "plan",
                     policy_e=True, **self.options)
        self.execute(masked, hidden)
        for qid in ("photo", "earlier"):
            folders = [run / "questions" / qid / self.template for run in (shown, hidden)]
            logs = [read_json(p / "retrieval-01.json") for p in folders]
            self.assertEqual(logs[0]["arguments"], logs[1]["arguments"])
            self.assertEqual(logs[0]["result"]["ranking"], logs[1]["result"]["ranking"])
            self.assertEqual(logs[1]["result"]["ranking"][0]["evidence_id"], "early")
            excluded = {r["evidence_id"]: r["reason"] for r in logs[1]["result"]["excluded"]}
            for name in ("fixture-archive-b1", "other"):
                self.assertEqual(excluded[name], "different_building_or_view")
            for folder, visible in zip(folders, (True, False)):
                messages = self.request(folder)["messages"]
                meta, images = demo.runner.template.request_blocks(messages)
                self.assertEqual("early" in images, visible)
                self.assertEqual(meta["early"]["source_excerpt"], "Explicit synthetic source")
                self.assertEqual(meta["early"]["image_exposed"], visible)
                control = json.loads(messages[-1]["content"][0]["text"])
                self.assertEqual("required_decisions" in control, not visible)
            row = cases[qid, self.template]
            self.assertIn("early", row["delivered_image_ids"])
            self.assertEqual(row["cited_ids"], ["early"])
            self.assertEqual(row["status"], "completed")
        earlier = shown / "questions/earlier" / self.template
        date = read_json(earlier / "result.json")["answer"]["date_interval"]
        self.assertEqual((date["start"], date["end"], date["precision"]), ("2005-03", "2005-03", "month"))
        exposure = read_json(earlier / "exposure.json")
        messages = self.request(earlier)["messages"]
        prepared = read_json(earlier.parent / "preparation.json")
        record = exposure["evidence"]["early"]
        record["observation_date"] = dict(start=None, end=None, precision="unknown", basis=None)
        block = messages[2]["content"][1]
        block["text"] = json.dumps({**json.loads(block["text"]), "observation_date": record["observation_date"]})
        check = demo.runner.template.check(prepared["question"], prepared, exposure["search_decision"],
                                           exposure["evidence"], messages)
        self.assertEqual((check["photo_ids"], check["action"]), (["early"], "abstain_only"))
        self.assertEqual(check["dated_photo_ids"], [])

    def test_passage_and_photo_claims_require_the_right_source(self):
        root = self.root / "requests"
        self.inputs(root)
        search = demo.archive.ArchiveSearch(root / "index/index.json", read_json(root / "config.json"),
                                            Fingerprints(), synthetic=True)
        doc, blocks = demo.runner._expose_archive(search, {"evidence_id": "doc-b5"}, 0)
        question = {"task": "archival_qa", "question": "What does the document say?"}
        prep = {"compared_observations": [], "common_pixels": 0}
        messages = [{"role": "user", "content": blocks}]
        evidence = {"doc-b5": doc}
        check = demo.runner.template.check(question, prep, {}, evidence, messages)
        self.assertEqual(check["usable_ids"], ["doc-b5"])
        with self.assertRaisesRegex(ValueError, "required content"):
            demo.runner.template.validate({"decision": "supported", "status": "completed",
                                           "citations": ["other"]}, check)
        photo = {**question, "question": "What is visible in the photograph?"}
        self.assertEqual(demo.runner.template.check(photo, prep, {}, evidence, messages)["action"],
                         "abstain_only")
        blocks[0]["text"] = json.dumps({**json.loads(blocks[0]["text"]), "source_excerpt": doc["title"]})
        check = demo.runner.template.check(question, prep, {}, evidence, messages)
        self.assertEqual((check["passage_ids"], check["action"]), ([], "abstain_only"))
        self.assertFalse(demo.runner.template.has_passage({**doc, "publisher": "Press"}, "Title\nPress"))

    def test_future_availability(self):
        self.inputs(self.root)
        search = demo.archive.ArchiveSearch(self.root / "index/index.json", read_json(self.root / "config.json"),
                                            Fingerprints(), synthetic=True)
        questions = read_json(self.root / "public/questions.json")["questions"]
        question = next(q for q in questions if q["question_id"] == "photo")
        search.records["early"]["available_at"] = "2030"
        with self.assertRaisesRegex(ValueError, "within the frozen corpus cutoff"):
            demo.archive.validate_package(search.corpus, search.root, Fingerprints())
        allowed, excluded = search.eligible(question)
        self.assertNotIn("early", allowed)
        self.assertIn({"evidence_id": "early", "reason": "after_knowledge_cutoff"}, excluded)

    def test_blocked_and_empty_search(self):
        root, _ = self.prepare_plans()
        run = self.root / "timed"
        original = demo.runner._condition

        def condition(q, mode, *args, **kwargs):
            if q["question_id"] == "earlier":
                path = run / "questions/earlier" / mode / "fixed_query_policy.json"
                clock = SimpleNamespace(monotonic=lambda: self.config["budgets"]["max_seconds"]
                                        if path.is_file() else 0.)
                with patch.object(demo.runner, "time", clock), patch.object(
                        args[4], "search", side_effect=AssertionError("dispatch after deadline")):
                    return original(q, mode, *args, **kwargs)
            return original(q, mode, *args, **kwargs)

        with patch.object(demo.runner, "_condition", side_effect=condition):
            self.execute(root, run)
        cases, costs, _, searches = self.inspect_pair(root, run)
        self.assertFalse(any(r["question_id"] == "earlier" for r in searches))
        for mode in (self.rule, self.template):
            row = cases["earlier", mode]
            self.assertEqual((row["search_block_reason"], row["new_searches"]), ("time_budget_exhausted", 0))
            self.assertEqual(row["required_steps"], ["route", "search"])
            self.assertEqual(costs["earlier", mode]["roles"]["jina"]["requests"], 0)
            self.assertEqual(costs["empty", mode]["retrieval_calls"], 1)
            self.assertEqual(cases["empty", mode]["search_outcome"], "no_matches")
        blocked = self.example(self.root / "blocked", records=0)
        self.assertFalse(blocked["searches"])
        for case in blocked["cases"]:
            self.assertEqual(case["new_searches"], 0)
            if case["condition"] == self.template and case["task"] == "archival_qa":
                self.assertEqual(case["final_action"], "abstain_only")
                self.assertEqual(case["search_block_reason"], "archive_record_limit")

    def test_interruption_and_resume(self):
        root, revised = self.prepare_plans()
        original = demo.runner._condition
        key = "earlier", self.template
        for interrupted in ("jina", "qwen"):
            run = self.root / ("pending-" + interrupted)
            ledger = run / "questions/earlier" / self.template / "costs.json"

            def condition(q, mode, *args, **kwargs):
                if (q["question_id"], mode) != key:
                    return original(q, mode, *args, **kwargs)
                call = args[5].call

                def stop(role, request):
                    if role != interrupted:
                        return call(role, request)
                    snapshot = read_json(ledger)
                    self.assertTrue(snapshot["incomplete"])
                    self.assertEqual(snapshot["calls"][-1]["request"], request)
                    raise KeyboardInterrupt

                with patch.object(args[5], "call", side_effect=stop):
                    return original(q, mode, *args, **kwargs)

            with patch.object(demo.runner, "_condition", side_effect=condition), self.assertRaises(KeyboardInterrupt):
                self.execute(root, run)
            self.assertEqual(read_json(run / "run.json")["status"], "interrupted")
            cases, costs, _, _ = self.inspect_pair(root, run, trace="partial")
            row = cases[key]
            self.assertEqual((row["search_dispatched"], row["new_searches"]), ("yes", 1))
            self.assertEqual(row["verified_delivery"], "unknown")
            self.assertIsNone(row["executed_ids"])
            self.assertIsNone(row["delivered_image_ids"])
            self.assertTrue(costs[key]["incomplete"])
            role = costs[key]["roles"][interrupted]
            self.assertEqual((role["requests"], role["incomplete_requests"]), (1, 1))
            if interrupted == "qwen":
                self.assertEqual(row["returned_ids"], ["early"])
                self.assertIn("early", row["attempted_ids"])
                self.assertNotIn("delivery", row["completed_steps"])
                continue
            self.assertIsNone(row["returned_ids"])
            self.assertEqual(row["search_outcome"], "unknown")
            self.assertEqual(row["completed_steps"], ["route"])
            self.assertEqual(costs[key]["retrieval_status_counts"], {"unknown": 1})
            with self.assertRaisesRegex(ValueError, "different frozen plan"):
                self.execute(revised, self.root / "wrong", run)
            with self.assertRaisesRegex(ValueError, "different frozen plan"):
                self.score(revised, run, "wrong-score")
            before = sha256(ledger)
            resumed = self.root / "resumed"
            self.execute(root, resumed, run)
            cases, costs, _, _ = self.inspect_pair(root, resumed)
            self.assertEqual(before, sha256(ledger))
            self.assertEqual(sum(c["reused"] for c in cases.values()), 7)
            self.assertEqual(cases[key]["new_searches"], 1)
            self.assertEqual(cases[key]["verified_delivery"], "yes")
            cached = "earlier", self.rule
            self.assertEqual((cases[cached]["original_searches"], cases[cached]["new_searches"]), (1, 0))
            self.assertEqual(costs[cached]["source_costs"],
                             read_json(run / "questions/earlier" / self.rule / "costs.json"))
            for name in ("qwen", "jina"):
                self.assertEqual(costs[cached]["roles"][name]["requests"], 0)

    class IgnoresConstraint(PolicyPool):
        def call(self, role, payload):
            response = super().call(role, payload)
            if role == "qwen" and payload["geometry"]["question_id"] == "photo":
                answer = json.loads(response["text"])
                answer.update(decision="supported", citations=["early"], limitations=[])
                response["text"] = json.dumps(answer)
            return response

    def test_disallowed_answer_retained(self):
        root = self.root / "noncompliant"
        self.inputs(root, images=0)
        data = comparison_cli(root, "--policy-e", root / "plan/run.json", self.IgnoresConstraint)
        key = "photo", self.template
        case, = [r for r in data["cases"] if (r["question_id"], r["condition"]) == key]
        self.assertEqual((case["status"], case["correct"]), ("error", False))
        self.assertIsNone(case["answer_decision"])
        self.assertIn("invalid_reply_limit", case["error"])
        self.assertIn("validate", case["required_steps"])
        self.assertNotIn("validate", case["completed_steps"])
        calls = [r for r in data["calls"] if (r["question_id"], r["condition"]) == key and r["role"] == "qwen"]
        self.assertEqual(len(calls), 2)
        self.assertTrue(all("selected abstention" in c["saved_rejection"] for c in calls))
        self.assertFalse((root / "inference/questions/photo" / self.template / "final_raw.json").exists())
        group, = data["summary"]["groups"]
        self.assertEqual(group["quality"][self.template]["outcome_counts"]["error"], 3)
        self.assertEqual(group["quality"][self.template]["questions"], 11)
        self.assertEqual(data["pairs"][0]["planned_questions"], 11)
        self.assertEqual(group["new_calls_e_minus_d"], {"jina": 0, "qwen": 1})

    def test_excluded_photo_remains_inadmissible_on_retry(self):
        self.inputs(self.root, images=1)
        questions, trace = self._wording_run(
            "excluded", "Что сообщает документ? Не используй архивные фотографии.", self.IgnoresConstraint)
        key = "photo", self.template
        folder = questions / "photo" / self.template
        case, = [r for r in trace["cases"] if (r["question_id"], r["condition"]) == key]
        self.assertIn("early", case["delivered_image_ids"])
        self.assertEqual((case["final_action"], case["status"]), ("abstain_only", "error"))
        self.assertIsNone(case["answer_decision"])
        self.assertNotIn("validate", case["completed_steps"])
        self.assertFalse((folder / "final_raw.json").exists())
        attempts = sorted((folder / "calls").glob("*-qwen.json"))
        self.assertEqual(len(attempts), 2)
        for number, path in enumerate(attempts, 1):
            messages = read_json(path)["request"]["messages"]
            control = json.loads(messages[-1]["content"][0]["text"])
            self.assertEqual(control["required_decisions"], ["insufficient_data", "incomparable"])
            reply = read_json(folder / f"reply-{number:03d}.json")
            self.assertEqual(reply["parsed"]["decision"], "supported")
            self.assertIn("selected abstention", reply["validation_error"])
        totals = trace["summary"]["groups"][0]["trace"][self.template]
        self.assertEqual((totals["questions"], totals["technical_errors"]), (11, 3))


class InterventionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.workflow = importlib.import_module("facade_change.agentic.2026-12-18_www_interventions")
        self.plan = self.workflow.plan
        self.fixture = importlib.import_module("facade_change.agentic.2026-12-18_www_intervention_fixture")
        self.review = importlib.import_module("facade_change.agentic.2026-12-21_www_abc_review")
        for guard in (patch("socket.socket.connect"), patch("socket.create_connection"),
                      patch.object(demo.runner, "ModelPool"), patch.object(demo.archive, "ModelPool")):
            blocked = guard.start()
            blocked.side_effect = AssertionError("unexpected live provider")
            self.addCleanup(guard.stop)
            self.addCleanup(blocked.assert_not_called)

    def cli(self, out, *args, status=0, action="interventions"):
        www = importlib.import_module("facade_change.agentic.2026-11-15_www")
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = www.main([action, "--quiet", "--out", str(out), *map(str, args)])
        self.assertEqual(code, status, stderr.getvalue() or stdout.getvalue())
        if not stdout.getvalue():
            self.assertTrue(stderr.getvalue().strip())
            return stderr.getvalue()
        return json.loads(stdout.getvalue())

    @staticmethod
    def inventory(*roots):
        return {p: sha256(p) for root in roots for p in root.rglob("*") if p.is_file()}

    def screen(self, root, audit, out, status=0, *, materials=False):
        before = self.inventory(out) if status and out.exists() else None
        log = io.StringIO()
        args = ["--run", str(root), "--diagnosis", str(audit), "--out", str(out)]
        if materials:
            args.append("--review-materials")
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            code = self.review.main(args)
        self.assertEqual(code, status)
        self.assertNotIn(str(self.root), log.getvalue())
        self.assertNotIn("PRIVATE_", log.getvalue())
        if materials:
            messages = ("Verify input fingerprints:",
                        "Cannot verify the saved audit or use this destination.")
            self.assertTrue(all(line.startswith(messages) for line in log.getvalue().splitlines()))
        if status:
            if before is None:
                self.assertFalse(out.exists())
            else:
                self.assertTrue(self.inventory(out) == before)
            return None
        self.assertEqual(out.stat().st_mode & 0o077, 0)
        return read_json(out / "review.private.json")

    def block_scripted_workers(self):
        for pool, method in ((demo.SyntheticPool, "__init__"), (demo.SyntheticPool, "call"),
                             (self.fixture.ScriptedPool, "call")):
            guard = patch.object(pool, method, side_effect=AssertionError("unexpected worker"))
            blocked = guard.start()
            self.addCleanup(guard.stop)
            self.addCleanup(blocked.assert_not_called)

    def test_saved_abc_review_and_preparation(self):
        root, audit = self.root / "source", self.root / "audit"
        modes = demo.runner.CONDITIONS

        def diagnose(source, out):
            # All setup calls must already be on disk. Guard the remaining phases.
            self.assertEqual(len(read_json(source / "index/calls.json")), 10)
            calls = list((source / "inference/questions").glob("*/*/calls/*.json"))
            self.assertEqual(len(calls), 10)
            self.block_scripted_workers()
            before = self.inventory(source)
            summary = self.cli(out, "--run", source, action="diagnose")
            self.assertEqual(self.inventory(source), before)
            self.assertFalse(summary["models_executed"])
            self.assertEqual((summary["quality_status"], summary["trace_status"]),
                             ("available", "available"))

        path = self.fixture.fixture(root, conditions=modes, diagnose=diagnose)
        before = self.inventory(root, audit)
        private = audit / "diagnosis.private.json"
        data = read_json(private)
        parent = read_json(root / "plan/plan.private.json")["execution_contract"]
        self.assertEqual(parent, read_json(root / "inference/contract.json"))
        self.assertEqual(tuple(parent["conditions"]), modes)
        self.assertEqual(data["source"]["execution_contract_sha256"], digest(parent))
        self.assertEqual(Counter(c["role"] for c in data["calls"]), {"qwen": 6, "jina": 4})
        hits = [c for c in data["candidates"] if c["returned"] == "yes"]
        shown = [e for e in data["evidence"]
                 if e["origin"] == "archive" and e["request_ok"] == "yes"]
        self.assertEqual(len(hits), 4)
        self.assertEqual([sum(e[k] == "yes" for e in shown)
                          for k in ("source_excerpt", "image", "cited")], [4, 2, 0])

        table = self.screen(root, private, self.root / "screen")
        self.assertEqual(table["access"], qa.PRIVATE)
        self.assertEqual(table["diagnosis_sha256"], sha256(private))
        group, = table["groups"]
        self.assertEqual((group["questions"], group["distinct_buildings"]), (2, 2))
        self.assertEqual(group["by_reason"], {"manual_review_required": 2})
        rows = table["rows"]
        self.assertTrue(all(r["manual_checks"] and r["disposition"] == "ready_for_review"
                            and not r["missing_conditions"] and not r["incomplete_calls"]
                            and r["group"] == group["group"] for r in rows))
        spec = read_json(path)
        ids = [c["question_id"] for c in spec["cases"]]
        self.assertCountEqual([r["question_id"] for r in rows], ids)
        self.assertCountEqual([(c["question_id"], c["condition"]) for c in data["cases"]],
                              [(q, m) for q in ids for m in modes])
        pairs = read_json(self.root / "screen/pairs.private.json")["pairs"]
        self.assertCountEqual([(p["first"], p["second"]) for p in pairs], metrics.PAIRED_CONTRASTS)
        for pair in pairs:
            self.assertEqual([pair["cells"][k] for k in diagnostic.CELLS], [2, 0, 0, 0])
            self.assertEqual((pair["matched_pairs"], pair["missing_pairs"]), (2, 0))
            self.assertFalse(pair["technical"])

        out = self.root / "plan"
        summary = self.cli(out, "--spec", path, "--plan-only")
        self.assertEqual((summary["status"], summary["phase"], summary["cells"]),
                         ("completed", "preparation", 12))
        self.assertEqual((summary["worker_calls"], summary["model_calls"]), (0, 0))
        self.assertFalse(summary["models_executed"])
        self.assertFalse({"quality", "correct", "metrics"} & summary.keys())
        link = self.plan.reference(out / "run.json")
        _, manifest = self.workflow.load_plan(link, Fingerprints())
        self.assertTrue(manifest["synthetic_fixture"])
        self.assertEqual((manifest["version"], manifest["scoring_revision"], manifest["policy"]),
                         ("2026-12-18-v1", "2026-12-18-v2", "2026-12-18-v4"))
        cells = manifest["cells"]
        variants = ("Original", "Relocated", "Removed", "Distractor", "Restored", "Oracle")
        self.assertEqual(len({c["key"] for c in cells}), 12)
        self.assertCountEqual([(c["question_id"], c["condition"]) for c in cells],
                              [(q, name) for q in ids for name in variants])
        for cell in cells:
            oracle = cell["condition"] == "Oracle"
            self.assertEqual(cell["mode"], diagnostic.ORACLE if oracle else diagnostic.D)
            self.assertEqual(cell["contract"]["budgets"], parent["budgets"])
            if cell["condition"] in ("Removed", "Distractor"):
                if cell["question_id"] == ids[0]:
                    self.assertEqual(cell["score_label"]["assessment"], "insufficient_evidence")
                else:
                    self.assertEqual(cell["score_label"]["present_by"], "2015")
        self.assertFalse((self.root / "execution").exists())
        self.assertFalse(list(out.rglob("predictions*.json")))
        forbidden = {"result.json", "results.json", "execution"}
        self.assertFalse(any(p.name in forbidden for p in out.rglob("*")))
        self.assertEqual(self.inventory(root, audit), before)

    def test_abc_review_materials_blind_and_bound(self):
        original_import = demo.archive.import_archive
        respond = self.fixture.ScriptedPool.respond

        def reversed_import(package, out):
            data = read_json(package)
            data["records"].reverse()
            write_json(package, data)
            return original_import(package, out)

        def abstain(pool, role, payload):
            result = respond(pool, role, payload)
            if role == "qwen":
                answer = json.loads(result["text"])
                answer.update(decision="insufficient_data", answer_text="PRIVATE_RESPONSE",
                              limitations=["No observation selected"], citations=[],
                              observation_ids=[], date_interval=None)
                result["text"] = json.dumps(answer)
            return result

        # Vary inputs only at creation time. All three runs have real, independent bindings.
        roots = [self.root / key / "source" for key in ("control", "reversed", "abstained")]
        modes = demo.runner.CONDITIONS
        self.fixture.fixture(roots[0], conditions=modes)
        with patch.object(demo.archive, "import_archive", reversed_import):
            self.fixture.fixture(roots[1], conditions=modes)
        with patch.object(self.fixture.ScriptedPool, "respond", abstain):
            self.fixture.fixture(roots[2], conditions=modes)
        self.block_scripted_workers()

        groups, scores, provenance = [], [], []
        filename = "2026-12-21-materials.private.json"
        for root in roots:
            base = root.parent
            audit = base / "audit/diagnosis.private.json"
            before = self.inventory(root, audit.parent)
            with contextlib.ExitStack() as restore:
                for name in ("cases.json", "cases.approval.json"):
                    saved = (root / name).rename(base / name)
                    restore.callback(saved.rename, root / name)
                plain, out = base / "plain", base / "with-materials"
                self.screen(root, audit, plain)
                self.screen(root, audit, out, materials=True)
                names = {"review.private.json", "pairs.private.json"}
                self.assertEqual({p.name for p in plain.iterdir()}, names)
                self.assertEqual({p.name for p in out.iterdir()}, names | {filename})
                for name in names:
                    self.assertEqual(sha256(plain / name), sha256(out / name))
                scores.append(read_json(plain / "pairs.private.json")["pairs"])
                self.assertEqual((out / filename).stat().st_mode & 0o077, 0)
                raw = (out / filename).read_text(encoding="utf-8")
                keys = set()
                data = json.loads(raw, object_hook=lambda obj: keys.update(obj) or obj)
                self.assertTrue(keys.isdisjoint({
                    "answer", "answer_text", "reference_answer", "private_notes", "correct",
                    "condition", "rank", "hits", "citations", "assessment", "decision", "pairs",
                    "earliest_observation_id", "archive_target", "local_target", "distractor",
                    "family", "detail", "task_dates", "rubrics", "claims", "approval", "path",
                }))
                self.assertFalse("PRIVATE_" in raw or str(self.root) in raw)
                self.assertEqual(data["access"], qa.PRIVATE)
                bindings = data["provenance"]
                for key, path in (("parent", root / "inference/run.json"), ("diagnosis", audit),
                                  ("archive_corpus", root / "archive/corpus.json"),
                                  ("archive_index", root / "index/index.json"),
                                  ("index_run", root / "index/run.json"),
                                  ("index_calls", root / "index/calls.json"),
                                  ("import_run", root / "archive/run.json"),
                                  ("record_hashes", root / "archive/record_hashes.json")):
                    self.assertEqual(bindings[key + "_sha256"], sha256(path))
                provenance.append(bindings)
                group, = data["groups"]
                groups.append(group)
                self.assertEqual(len(group["archive"]), 5)
                ledger = read_json(root / "archive/record_hashes.json")
                self.assertEqual({r["evidence_id"]: r["record_sha256"] for r in group["archive"]},
                                 ledger)
                with self.assertRaisesRegex(diagnostic.Conflict, "invalid_spec"):
                    self.plan.build(self.plan.reference(out / filename), base / "unused",
                                    create=False)
            self.assertTrue(self.inventory(root, audit.parent) == before)

        self.assertNotEqual(provenance[0]["archive_corpus_sha256"],
                            provenance[1]["archive_corpus_sha256"])
        self.assertNotEqual(scores[0], scores[2])
        self.assertTrue(groups[0] == groups[1] == groups[2])
        group = groups[0]
        self.assertEqual(len(group["rows"]), 2)
        self.assertEqual(len({r["physical_building_id"] for r in group["rows"]}), 2)
        self.assertEqual(len(group["byte_matches"]), 2)
        pool = diagnostic.by_evidence(group["archive"])
        for kind in ("archive_images", "archive_text"):
            self.assertTrue(group["manual_candidates"][kind] == sorted(pool))
        for row in group["rows"]:
            self.assertEqual(len(row["local"]), 2)
            eligible = set(row["eligible_archive_ids"])
            excluded = diagnostic.by_evidence(row["excluded_archive"])
            self.assertTrue(eligible.isdisjoint(excluded))
            self.assertTrue(eligible | excluded.keys() == pool.keys())
            self.assertTrue(all(e["reason"] for e in excluded.values()))
            qid = row["question_id"]
            match, = [m for m in group["byte_matches"]
                      if any(ref.get("question_id") == qid for ref in m["sources"])]
            local, mirror = match["sources"]
            self.assertTrue(mirror["evidence_id"] == "c" + qid)
            self.assertTrue(mirror["evidence_id"] in eligible)
            photo, = [p for p in row["local"] if p["observation_id"] == local["observation_id"]]
            self.assertEqual(photo["rgb_sha256"], match["sha256"])
            self.assertEqual(pool[mirror["evidence_id"]]["assets"][0]["sha256"], match["sha256"])
            self.assertEqual(match["date_status"], "consistent")

    def test_abc_review_materials_incomplete_sources(self):
        root, other = self.root / "source", self.root / "local-only/source"
        self.fixture.fixture(root, conditions=demo.runner.CONDITIONS)
        review = qa.review

        def local_only(candidates, decisions, *args, **kwargs):
            inputs = read_json(decisions)
            for item in inputs["decisions"]:
                item["label"]["question_scope"] = "supplied_observations"
            write_json(decisions, inputs)
            return review(candidates, decisions, *args, **kwargs)

        with patch.object(qa, "review", local_only):
            self.fixture.fixture(other, conditions=demo.runner.CONDITIONS)
        self.block_scripted_workers()
        audit = self.root / "audit/diagnosis.private.json"
        second = other.parent / "audit/diagnosis.private.json"
        before = self.inventory(root, audit.parent, other.parent)

        def check_empty(src, diagnosis, out, state):
            report = self.screen(src, diagnosis, out, materials=True)
            group, = read_json(out / self.review.MATERIALS)["groups"]
            self.assertFalse(group["archive"] or group["byte_matches"])
            self.assertEqual([r["disposition"] for r in group["rows"]], [state, state])
            self.assertTrue(all("local" not in r for r in group["rows"]))
            keys = ("question_id", "physical_building_id", "disposition", "reason")
            self.assertTrue(group["rows"] == [diagnostic.fields(r, *keys) for r in report["rows"]])

        check_empty(other, second, self.root / "empty", "ineligible")
        self.screen(root, second, self.root / "foreign", status=2, materials=True)
        self.screen(root, audit, root / "nested", status=2, materials=True)
        self.screen(root, audit, audit.parent / "nested", status=2, materials=True)
        call = next((root / "inference/questions").glob("*/photos_only/calls/*.json"))
        for name, path in (("trace", call), ("index", root / "index/run.json"),
                           ("journal", root / "index/calls.json")):
            with contextlib.ExitStack() as restore:
                saved = path.rename(self.root / ("withheld-" + name))
                restore.callback(saved.rename, path)
                source = audit
                if name == "trace":
                    source = self.root / "fresh/diagnosis.private.json"
                    self.cli(source.parent, "--run", root, action="diagnose")
                check_empty(root, source, self.root / name, "blocked")
            self.assertTrue(self.inventory(root, audit.parent, other.parent) == before)

    def test_abc_review_materials_reject_inconsistent_sources(self):
        root = self.root / "source"
        self.fixture.fixture(root, conditions=demo.runner.CONDITIONS)
        self.block_scripted_workers()
        audit = self.root / "audit/diagnosis.private.json"
        before = self.inventory(root, audit.parent)
        out = self.root / "materials"
        self.screen(root, audit, out, materials=True)
        self.screen(root, audit, out, status=2, materials=True)
        self.screen(root, audit, out / "nested", status=2, materials=True)
        repeat = self.root / "repeat"
        self.screen(root, audit, repeat, materials=True)
        filename = self.review.MATERIALS
        self.assertEqual(sha256(out / filename), sha256(repeat / filename))

        asset = next((root / "archive/assets").iterdir())
        for path in (asset, root / "archive/record_hashes.json"):
            original = path.read_bytes()
            try:
                path.write_bytes(original + b"\n")
                failed = self.root / ("reject-" + path.suffix)
                self.screen(root, audit, failed, status=2, materials=True)
                self.assertFalse(failed.exists())
            finally:
                path.write_bytes(original)

        # Even a self-consistent journal must describe the entries in this exact index.
        calls, manifest = root / "index/calls.json", root / "index/run.json"
        with contextlib.ExitStack() as restore:
            for path in (calls, manifest):
                restore.callback(path.write_bytes, path.read_bytes())
            write_json(calls, list(reversed(read_json(calls))))
            journal = read_json(manifest)
            journal["artifact_sha256"]["calls.json"] = sha256(calls)
            write_json(manifest, journal)
            self.screen(root, audit, self.root / "wrong-calls", status=2, materials=True)

        # Test inconsistent joins in memory, without rewriting the frozen inputs.
        _, run, _ = self.review.bound_audit(root, audit, Fingerprints())
        record = next(iter(run.archive.records.values()))
        with patch.dict(record, available_at="2099"):
            with self.assertRaisesRegex(ValueError, "frozen corpus cutoff"):
                self.review.archive_inventory(run, {})
        question = copy.deepcopy(next(iter(run.questions.values())))
        seen = {}
        self.review.local_inventory(run, question, seen)
        with patch.dict(question, view_id="another-view"):
            with self.assertRaisesRegex(diagnostic.Conflict, "different_observation_binding"):
                self.review.local_inventory(run, question, seen)
        question["observations"][0]["observation_id"] = record["evidence_id"]
        with self.assertRaisesRegex(diagnostic.Conflict, "ambiguous_local_archive_id"):
            self.review.local_inventory(run, question, {})
        group, = read_json(out / filename)["groups"]
        first = group["byte_matches"][0]
        mirror = first["sources"][1]["evidence_id"]
        archive = diagnostic.by_evidence(group["archive"])
        for date, status in (("2011", "conflicting"), (None, "ambiguous")):
            archive[mirror]["observation_date"].update(
                start=date, end=date, precision="year" if date else "unknown")
            matches = self.review.byte_matches(group["rows"], group["archive"])
            self.assertEqual(matches[0]["date_status"], status)
        self.assertTrue(self.inventory(root, audit.parent) == before)

    def test_abc_requires_bound_index_provenance(self):
        root, audit = self.root / "source", self.root / "audit"
        spec = self.fixture.fixture(root, conditions=demo.runner.CONDITIONS)
        self.block_scripted_workers()
        index = root / "index"
        before = self.inventory(root, audit)
        for name, absent in (("intact", ()), ("no-calls", ("calls.json",)),
                             ("neither", ("calls.json", "run.json")),
                             ("no-manifest", ("run.json",))):
            with self.subTest(name=name), contextlib.ExitStack() as restore:
                for filename in absent:
                    saved = (index / filename).rename(self.root / filename)
                    restore.callback(saved.rename, index / filename)
                current = self.inventory(root, audit)
                fresh = self.root / ("audit-" + name)
                self.cli(fresh, "--run", root, action="diagnose")
                for tag, folder in (("saved", audit), ("fresh", fresh)):
                    source = folder / "diagnosis.private.json"
                    summary = read_json(source)["summary"]
                    self.assertEqual((summary["quality_status"], summary["trace_status"]),
                                     ("available", "available"))
                    out = self.root / (tag + "-" + name)
                    table = self.screen(root, source, out)
                    rows = table["rows"]
                    self.assertEqual(len(rows), 2)
                    self.assertEqual(len({r["question_id"] for r in rows}), 2)
                    state = "blocked" if absent else "ready_for_review"
                    reason = "incomplete_index_provenance" if absent else "manual_review_required"
                    self.assertEqual([r["disposition"] for r in rows], [state, state])
                    self.assertEqual(table["groups"][0]["by_reason"], {reason: 2})
                    pairs = read_json(out / "pairs.private.json")["pairs"]
                    self.assertEqual([p["matched_pairs"] for p in pairs], [2, 2, 2])
                plan = self.root / ("plan-" + name)
                self.cli(plan, "--spec", spec, "--plan-only", status=2 if absent else 0)
                run = read_json(plan / "run.json")
                self.assertEqual(run["status"], "failed" if absent else "completed")
                self.assertEqual((plan / "plan.private.json").exists(), not absent)
                self.assertTrue(self.inventory(root, audit) == current)
            self.assertTrue(self.inventory(root, audit) == before)

        # File presence alone is insufficient. A conflicting digest is a hard error.
        manifest = index / "run.json"
        original = manifest.read_bytes()
        try:
            for variant in ("index.json", "calls.json", "failed"):
                record = json.loads(original)
                if variant == "failed":
                    record["status"] = "failed"
                else:
                    del record["artifact_sha256"][variant]
                write_json(manifest, record)
                out = self.root / ("unverified-" + variant)
                table = self.screen(root, audit / "diagnosis.private.json", out)
                self.assertEqual(table["groups"][0]["by_reason"],
                                 {"incomplete_index_provenance": 2})
            record = json.loads(original)
            record["artifact_sha256"]["calls.json"] = "0" * 64
            write_json(manifest, record)
            self.screen(root, audit / "diagnosis.private.json", self.root / "conflict", status=2)
        finally:
            manifest.write_bytes(original)
        self.assertTrue(self.inventory(root, audit) == before)

    def test_abc_incomplete_sources_and_wrong_binding(self):
        solo, partial = self.root / "solo/source", self.root / "partial/source"
        self.fixture.fixture(solo)
        single = solo.parent / "audit/diagnosis.private.json"
        before = self.inventory(solo.parent)

        def lost_call(source, out):
            calls = (source / "inference/questions").glob("*/photos_only/calls/*.json")
            next(calls).rename(self.root / "withheld.json")
            summary = self.cli(out, "--run", source, action="diagnose")
            self.assertEqual((summary["quality_status"], summary["trace_status"]),
                             ("available", "partial"))

        self.fixture.fixture(partial, conditions=demo.runner.CONDITIONS, diagnose=lost_call)
        audit = partial.parent / "audit/diagnosis.private.json"
        table = self.screen(partial, audit, self.root / "partial-table")
        self.assertEqual(table["groups"][0]["by_reason"],
                         {"incomplete_calls": 1, "incomplete_trace": 1})
        self.assertTrue(all(r["disposition"] == "blocked" for r in table["rows"]))
        self.screen(partial, single, self.root / "wrong", status=2)
        self.screen(solo, single, solo / "inside", status=2)
        with (partial / "inference/results.json").open("ab") as stream:
            stream.write(b"\n")
        self.screen(partial, audit, self.root / "changed", status=2)
        table = self.screen(solo, single, self.root / "solo-table")
        self.assertEqual(table["groups"][0]["by_reason"], {"missing_conditions": 2})
        for row in table["rows"]:
            self.assertEqual(row["missing_conditions"], [diagnostic.B, diagnostic.C])
            self.assertEqual(row["disposition"], "blocked")
        self.assertEqual(self.inventory(solo.parent), before)

    def test_abc_blind_projection_and_group_boundaries(self):
        root = self.root / "source"
        self.fixture.fixture(root, conditions=demo.runner.CONDITIONS)
        path = self.root / "audit/diagnosis.private.json"
        audit, run, frozen = self.review.bound_audit(root, path, Fingerprints())
        expected = self.review.project(audit, run, frozen)
        # Only change an in-memory projection, with no write to the audited run.
        projected = copy.deepcopy(audit)
        projected["cases"].reverse()
        projected["pairs"] = projected["candidates"] = projected["evidence"] = []
        for case in projected["cases"]:
            case.update(correct=not case["correct"], status="abstained",
                        legitimate_abstention=True, delivered="no", started="no")
        self.assertEqual(self.review.project(projected, run, frozen), expected)
        unavailable = dict(audit, summary=dict(audit["summary"], quality_status="unknown"))
        counts, _ = self.review.project(unavailable, run, None)
        self.assertEqual(counts[0]["by_reason"], {"quality_unavailable": 2})
        first, second = sorted(run.questions)
        for case in projected["cases"]:
            if case["question_id"] == first and case["condition"] == diagnostic.C:
                case["group"] = 2
            if case["question_id"] == second:
                case["identity_pending"] = True
        counts, rows = self.review.project(projected, run, frozen)
        self.assertEqual(counts[0]["by_reason"], {"mixed_group": 1, "unresolved_identity": 1})
        self.assertEqual(counts[0]["distinct_buildings_by_reason"]["unresolved_identity"], 0)
        self.assertEqual([r["disposition"] for r in rows], ["blocked", "blocked"])
        # Two coherent groups must retain separate denominators, even with no candidates.
        other = copy.deepcopy(audit)
        other["groups"][0]["questions"] = 1
        other["groups"].append(dict(other["groups"][0], group=2, cohort="other"))
        frozen.members[second]["cohort"] = "other"
        for case in other["cases"]:
            if case["question_id"] == second:
                case.update(group=2, technical_error=True)
        frozen.labels[first]["question_scope"] = "supplied_observations"
        counts, rows = self.review.project(other, run, frozen)
        self.assertEqual([c["by_reason"] for c in counts],
                         [{"task_or_archive_scope": 1}, {"technical_error": 1}])
        self.assertEqual([r["disposition"] for r in rows], ["ineligible", "blocked"])

        # A correct first-only response outside the intersection must not affect the delta.
        subset = copy.deepcopy(audit)
        pair = subset["pairs"][0]
        subset["pairs"] = [pair]
        for case in subset["cases"]:
            if case["question_id"] == first and case["condition"] == pair["second"]:
                case.update(status="missing", correct=False)
            if case["question_id"] == second and case["condition"] == pair["first"]:
                case.update(status="error", technical_error=True, correct=False)
        pair.update(matched_pairs=1, missing_pairs=1, status="incomplete_intersection")
        pair["cells"].update(both_correct=0, second_only=1)
        result, = self.review.reconcile(subset)
        self.assertEqual((result["first_correct"], result["second_correct"]), (0, 1))
        self.assertEqual(result["missing"], {pair["second"]: 1})
        self.assertEqual(result["technical"], {pair["first"]: 1})
        pair["cells"].update(second_only=0, first_only=1)
        with self.assertRaises(diagnostic.Conflict):
            self.review.reconcile(subset)

    def prepare(self):
        path = self.fixture.fixture(self.root / "source")
        self.workflow.prepare(path, self.root / "plan")
        return self.plan.reference(self.root / "plan/run.json")

    def spec_variant(self, source, name, spec):
        """Rebind only the synthetic spec. The reviewed archive projection stays identical."""
        path = self.root / (name + ".json")
        write_json(path, spec)
        approval = read_json(source.with_suffix(".approval.json"))
        write_json(path.with_suffix(".approval.json"), {**approval, "spec_sha256": sha256(path)})
        return path

    def compare(self, path, name, *, pool=None):
        root = self.root / name
        self.cli(root / "plan", "--spec", path)
        link = self.plan.reference(root / "plan/run.json")
        self.workflow.execute(link, root / "execution", fixture=pool or self.fixture.ScriptedPool)
        self.cli(root / "report", "--readback", root / "execution/run.json")
        report = read_json(root / "report/results.private.json")
        self.assertEqual(report["summary"]["eligible"], 12)
        return report, read_json(root / "plan/plan.private.json")

    def copy_fixture(self, reviewed):
        protocol = demo.runner.protocol_config

        def capacity(config, overrides=None):
            return protocol(config, {**(overrides or {}), "max_local_images": 3})

        def add_copy(path, data):
            data = copy.deepcopy(data)
            if path.name == "candidates.json":
                photos = data["candidates"][0]["observations"]
                target = next(o for o in photos if o["date"] == "2009")
                photos.append({**target, "observation_id": "copy-2009"})
            elif path.name == "decisions.json" and reviewed:
                data["decisions"][0]["label"]["equivalent_observation_ids"] = ["copy-2009"]
            elif path.name == "cases.json":
                case = data["cases"][0]
                case["sources"]["copy-2009"] = dict(case["sources"][case["local_target"]])
            write_json(path, data)

        with patch.object(self.fixture, "write_json", add_copy), \
                patch.object(demo.runner, "protocol_config", capacity):
            return self.fixture.fixture(self.root / "source")

    def test_reviewed_exact_copy_explicit_and_implicit(self):
        source = self.copy_fixture(reviewed=True)
        parent = read_json(source.parent / "score/metrics.private.json")
        self.assertTrue(parent["cases"][0]["correct"])
        spec = read_json(source)
        for name in ("Original", "Restored"):
            spec["cases"][0]["rubrics"][name]["claims"]["copy-2009"] = "2009"
        explicit = self.spec_variant(source, "expanded", spec)
        for path, folder in ((source, "implicit"), (explicit, "explicit")):
            with self.subTest(folder=folder):
                report, plan = self.compare(path, folder)
                cells = {c["condition"]: c for c in plan["cells"] if c["question_id"] == "q0"}
                rows = {r["condition"]: r for r in report["rows"] if r["question_id"] == "q0"}
                for name in ("Original", "Restored"):
                    label = cells[name]["score_label"]
                    self.assertEqual(label["earliest_observation_id"], "earliest-2009")
                    self.assertEqual(label["equivalent_observation_ids"], ["copy-2009"])
                    row = rows[name]
                    self.assertTrue(row["correct"])
                    self.assertFalse(row["unsupported"])
                    self.assertEqual(row["observation_ids"], ["copy-2009"])
                    self.assertEqual(row["cited_ids"], ["copy-2009"])
                    self.assertEqual((row["citations"], row["valid_citations"]), (1, 1))
                    self.assertEqual(row["target_id"], "earliest-2009")
                    self.assertEqual(row["target_cited"], "no")
                    final = row["calls"][-1]["call_index"]
                    sent = {d["evidence_id"]: d for d in row["delivery"]
                            if d["call_index"] == final}
                    for key in ("copy-2009", "earliest-2009"):
                        self.assertEqual(sent[key]["image"], "yes")
                        self.assertEqual(sent[key]["image_sha256"], row["asset_sha256"])
                    self.assertEqual(sent["copy-2009"]["cited"], "yes")
                    self.assertEqual(sent["earliest-2009"]["cited"], "no")
                for name in ("Relocated", "Removed", "Distractor", "Oracle"):
                    self.assertEqual(cells[name]["local"], ["earliest-2015"])
                    self.assertNotIn("copy-2009", json.dumps(cells[name]["score_label"]))
                    delivered = {d["evidence_id"] for d in rows[name]["delivery"]}
                    self.assertNotIn("copy-2009", delivered)
                for name in ("Relocated", "Oracle"):
                    self.assertEqual(rows[name]["cited_ids"], ["cq0"])
                    self.assertEqual(rows[name]["target_image"], "yes")
                rec = report["summary"]["recovery"]
                counts = rec["original_correct"], rec["changed"], rec["recovered"]
                self.assertEqual(counts, (2, 2, 2))
                self.assertEqual(rec["after_appropriate_refusal"], 1)
                self.assertTrue(rows["Removed"]["legitimate_abstention"])

    def test_family_alone_cannot_authorize_a_copy(self):
        source = self.copy_fixture(reviewed=False)
        spec = read_json(source)
        for name in ("Original", "Restored"):
            spec["cases"][0]["rubrics"][name]["claims"]["copy-2009"] = "2009"
        path = self.spec_variant(source, "unreviewed", spec)
        error = self.cli(self.root / "blocked", "--spec", path, status=2)
        self.assertIn("unsupported_claim_date_or_refusal", error)
        spec["cases"][0]["sources"]["copy-2009"]["family"] = "different"
        path = self.spec_variant(source, "misclassified", spec)
        error = self.cli(self.root / "wrong-family", "--spec", path, status=2)
        self.assertIn("ambiguous_duplicate_bytes", error)

    def tied_specs(self, date, precision):
        def add_tie(path, data):
            if path.name == "package.json":
                record = next(r for r in data["records"] if r["evidence_id"] == "bq1")
                record["observation_date"].update(start=date, end=date, precision=precision)
            elif path.name == "cases.json":
                case = data["cases"][1]
                case["sources"]["bq1"]["detail"] = case["detail"]
                case["alternatives"].append("bq1")
                for name, rubric in case["rubrics"].items():
                    if name in ("Removed", "Distractor"):
                        rubric["claims"].clear()
                    rubric["claims"]["bq1"] = date
            write_json(path, data)

        with patch.object(self.fixture, "write_json", add_tie):
            source = self.fixture.fixture(self.root / "source")
        reverse = read_json(source)
        for rubric in reverse["cases"][1]["rubrics"].values():
            rubric["claims"] = dict(reversed(list(rubric["claims"].items())))
        self.assertEqual(reverse, read_json(source))
        path = self.spec_variant(source, "reversed", reverse)
        self.assertNotEqual(sha256(path), sha256(source))
        return source, path

    def test_mixed_precision_earliest_tie_fails_before_execution(self):
        specs = self.tied_specs("2009-12-31", "day")
        reasons = []
        blocked = AssertionError("inference")
        with patch.object(self.fixture.ScriptedPool, "call", side_effect=blocked):
            for n, path in enumerate(specs):
                out = self.root / f"reject-{n}"
                message = self.cli(out, "--spec", path, "--plan-only", status=2)
                record = read_json(out / "run.json")
                self.assertEqual(record["status"], "failed")
                reasons.append(record["error"])
                self.assertIn("incompatible_earliest_intervals", message)
                self.assertIn("2009-12-31", message)
                self.assertFalse((out / "plan.private.json").exists())
                self.assertFalse(list(out.rglob("calls")))
        self.assertEqual(reasons[0], reasons[1])

    def test_same_precision_ties_preserve_each_permitted_id(self):
        results = []
        for n, path in enumerate(self.tied_specs("2009", "year")):
            report, plan = self.compare(path, f"tie-{n}")
            rows = {r["condition"]: r for r in report["rows"] if r["question_id"] == "q1"}
            for name in ("Original", "Relocated", "Restored", "Oracle"):
                row = rows[name]
                self.assertTrue(row["correct"])
                self.assertFalse(row["unsupported"])
                self.assertEqual(row["cited_ids"], ["cq1" if name == "Oracle" else "bq1"])
                self.assertEqual(row["date_interval"]["precision"], "year")
            self.assertEqual(rows["Relocated"]["target_image"], "no")
            labels = [c["score_label"] for c in plan["cells"]]
            results.append((labels, report["summary"], report["pairs"]))
        self.assertEqual(results[0], results[1])

    def test_same_date_does_not_ground_an_undelivered_citation(self):
        class ExtraCitation(self.fixture.ScriptedPool):
            def respond(self, role, payload):
                response = super().respond(role, payload)
                if role == "qwen":
                    metadata, images = demo.runner.template.request_blocks(payload["messages"])
                    if "cq1" in metadata and "cq1" not in images:
                        answer = json.loads(response["text"])
                        answer["citations"].append("cq1")
                        response["text"] = json.dumps(answer)
                return response

        path, _ = self.tied_specs("2009", "year")
        report, _ = self.compare(path, "extra", pool=ExtraCitation)
        row, = [r for r in report["rows"]
                if r["question_id"] == "q1" and r["condition"] == "Relocated"]
        self.assertEqual(row["observation_ids"], ["bq1"])
        self.assertEqual(row["cited_ids"], ["bq1", "cq1"])
        self.assertEqual((row["citations"], row["valid_citations"]), (2, 2))
        self.assertEqual((row["target_cited"], row["target_image"]), ("yes", "no"))
        self.assertFalse(row["correct"])
        self.assertTrue(row["unsupported"])

    def test_six_variants_twice_and_hand_counted_pairs(self):
        for n in range(2):
            root = self.root / str(n)
            result = self.cli(root, "--synthetic")
            self.assertEqual((result["status"], result["cells"], result["eligible"]), ("completed", 12, 12))
            self.assertEqual((result["questions"], result["buildings"]), (2, 2))
            self.assertEqual([result["conditions"][k]["correct"] for k in self.plan.VARIANTS],
                             [2, 1, 1, 1, 2, 2])
            self.assertEqual(result["agreement"], {"matched": 2, "same": 2})
            recovery = result["recovery"]
            self.assertEqual([recovery[k] for k in ("original_correct", "changed", "recovered",
                                                    "after_appropriate_refusal", "after_wrong_answer")],
                             [2, 2, 2, 1, 1])
            report = read_json(root / "report/results.private.json")
            rows = {(r["question_id"], r["condition"]): r for r in report["rows"]}
            self.assertEqual(len(rows), 12)
            self.assertEqual([(p["corrections"], p["regressions"]) for p in report["pairs"]],
                             [(0, 1), (0, 1), (1, 1), (1, 0), (0, 0), (1, 0)])
            for qid, rank, shown in (("q0", 1, "yes"), ("q1", 2, "no")):
                row = rows[qid, "Relocated"]
                self.assertEqual((row["target_hit"], row["target_rank"]), ("yes", rank))
                self.assertEqual((row["target_metadata"], row["target_image"]), ("yes", shown))
                self.assertIn("Plate", row["target_excerpt"])
                oracle = rows[qid, "Oracle"]
                self.assertEqual((oracle["target_image"], oracle["target_cited"]), ("yes", "yes"))
                self.assertFalse(oracle["searches"])
                self.assertEqual(oracle["asset_sha256"], rows[qid, "Original"]["asset_sha256"])
            self.assertTrue(rows["q0", "Removed"]["legitimate_abstention"])
            self.assertTrue(rows["q0", "Distractor"]["unsupported"])
            self.assertEqual(rows["q1", "Distractor"]["date_interval"]["start"], "2015")
            self.assertEqual(rows["q1", "Distractor"]["cited_ids"], ["change-2015"])
            self.assertTrue(rows["q1", "Distractor"]["correct"])
            self.assertFalse(rows["q1", "Distractor"]["unsupported"])
            self.assertEqual(sum(r["unsupported"] for r in rows.values()), 3)
            self.assertEqual(sum(r["refusal"] for r in rows.values()), 1)
            self.assertTrue(all(r["eligible"] and r["costs"]["cache_hits"] == 0 for r in rows.values()))
            self.assertEqual(sum(r["costs"]["qwen_requests"] for r in rows.values()), 12)
            self.assertEqual(len({digest(r["budgets"]) for r in rows.values()}), 1)
            self.assertEqual(len({digest(r["protocol"]) for r in rows.values()}), 1)
            manifest = read_json(root / "plan/plan.private.json")
            self.assertEqual(len({cell["key"] for cell in manifest["cells"]}), 12)
            for path, expected in manifest["input_sha256"].items():
                self.assertEqual(sha256(path), expected)
            self.assertEqual([[p["first"], p["second"]] for p in report["pairs"]], manifest["pairs"])

    def test_projected_bytes_search_and_private_boundary(self):
        # As in the home command, the spec and runs/ share a parent directory.
        source = self.fixture.fixture(self.root / "source")
        path = self.root / "reviewed.json"
        shutil.copyfile(source, path)
        shutil.copyfile(source.with_suffix(".approval.json"), path.with_suffix(".approval.json"))
        self.workflow.prepare(path, self.root / "plan")
        link = self.plan.reference(self.root / "plan/run.json")
        before = {p: sha256(p) for p in (self.root / "source").rglob("*") if p.is_file()}
        manifest = read_json(self.root / "plan/plan.private.json")
        cells = {(c["question_id"], c["condition"]): c for c in manifest["cells"]}
        self.workflow.execute(link, self.root / "exec", fixture=self.fixture.ScriptedPool)
        self.cli(self.root / "runs/report", "--readback", self.root / "exec/run.json")
        self.cli(self.root / "source/inference/not-allowed", "--spec", path, status=2)
        self.assertFalse((self.root / "source/inference/not-allowed").exists())
        for case in manifest["cases"]:
            qid = case["question_id"]
            local, mirror = case["local_target"], case["archive_target"]
            target_sha = case["sources"][local]["sha256"]
            original, restored = cells[qid, "Original"], cells[qid, "Restored"]
            for k in ("local", "archive", "corpus_sha256"):
                self.assertEqual(original[k], restored[k])
            self.assertEqual(cells[qid, "Distractor"]["archive"],
                             sorted(cells[qid, "Removed"]["archive"] + [case["distractor"]]))
            for name in self.plan.VARIANTS:
                cell = cells[qid, name]
                self.assertEqual(cell["mode"], diagnostic.ORACLE if name == "Oracle" else diagnostic.D)
                q, search = self.workflow.inputs(self.root / "plan", cell, Fingerprints())
                self.assertEqual(q["task_dates"], ["2015"])
                self.assertEqual(set(search.records), set(cell["archive"]))
                self.assertEqual({e["evidence_id"] for e in search.index["entries"]}, set(cell["archive"]))
                directory = self.root / "exec" / cell["key"]
                calls = list(directory.glob("questions/*/*/calls/*.json"))
                self.assertTrue(calls)
                requests = json.dumps([read_json(p)["request"] for p in calls], ensure_ascii=False)
                for secret in ("PRIVATE_CANARY", "PRIVATE_NOTES", "rubrics", "supporting_evidence_ids",
                               "score_label", "equivalent_observation_ids",
                               "reference_answer", "oracle_evidence_id", "earliest_observation_id"):
                    self.assertNotIn(secret, requests)
                if name in {"Removed", "Distractor"}:
                    for hidden in (target_sha, local, mirror, *case["aliases"]):
                        self.assertNotIn(hidden, requests)
                    self.assertFalse(any(target_sha in p.name for p in search.root.rglob("*")))
                    with self.assertRaises(KeyError):
                        demo.runner._expose_archive(search, {"evidence_id": mirror}, 1)
        self.assertEqual(before, {p: sha256(p) for p in (self.root / "source").rglob("*") if p.is_file()})

    def test_no_implicit_execution_and_stale_review(self):
        path = self.fixture.fixture(self.root / "source")
        out = self.root / "default"
        with patch.object(self.fixture.ScriptedPool, "call", side_effect=AssertionError("inference")):
            self.cli(out, "--spec", path)
            explicit = self.cli(self.root / "explicit", "--spec", path, "--plan-only")
            self.assertEqual((explicit["phase"], explicit["worker_calls"]), ("preparation", 0))
            record = read_json(out / "run.json")
            self.assertEqual((record["status"], record["summary"]["model_calls"]), ("completed", 0))
            self.assertFalse(list(out.rglob("result.json")))
            self.assertNotIn("correct", record["summary"])
            self.cli(self.root / "implicit", "--execute", out / "run.json", status=2)
            self.cli(self.root / "wrong", "--execute", out / "run.json",
                     "--approve-plan-sha256", "0" * 64, status=2)
            self.cli(self.root / "live", "--execute", out / "run.json",
                     "--approve-plan-sha256", sha256(out / "run.json"), status=2)
        with path.open("a") as stream:
            stream.write("\n")
        error = self.cli(self.root / "stale", "--spec", path, status=2)
        self.assertIn("stale", error)
        self.assertEqual(read_json(self.root / "stale/run.json")["status"], "failed")
        self.assertFalse((self.root / "stale/plan.private.json").exists())

    def test_wrong_oracle_budget_and_index(self):
        path = self.fixture.fixture(self.root / "source")
        approval_path = path.with_suffix(".approval.json")
        label = read_json(approval_path)
        for field in ("archive_corpus_sha256", "asset_sha256", "record_sha256", "oracle_evidence_id"):
            bad = copy.deepcopy(label)
            bad["bindings"]["q0"][field] = "0" * 64
            write_json(approval_path, bad)
            self.cli(self.root / field, "--spec", path, status=2)
        spec = read_json(path)
        for field in ("budgets", "protocol", "case", "review"):
            bad = copy.deepcopy(spec)
            if field == "case":
                bad["cases"][0]["budgets"] = spec["budgets"]
            elif field == "review":
                bad["review"]["sha256"] = "0" * 64
            else:
                bad[field][next(iter(bad[field]))] += 1
            write_json(path, bad)
            write_json(approval_path, {**label, "spec_sha256": sha256(path)})
            self.cli(self.root / field, "--spec", path, status=2)
        _, _, pool, raw, _ = self.plan.sources(spec, Fingerprints())
        calls = read_json(self.root / "source/index/calls.json")
        raw["entries"][0]["vector"] = [0, 1, 0]
        with self.assertRaisesRegex(ValueError, "embedding_mismatch"):
            self.plan.check_index(pool, raw, calls)
        raw = read_json(spec["pool"]["path"])
        calls[0]["request"]["texts"] = ["displaced caption"]
        with self.assertRaisesRegex(ValueError, "input_mismatch"):
            self.plan.check_index(pool, raw, calls)

    def test_oracle_image_budget_blocks_preparation(self):
        path = self.fixture.fixture(self.root / "source", images=0)
        out = self.root / "blocked"
        message = self.cli(out, "--spec", path, "--plan-only", status=2)
        self.assertIn("oracle_unavailable q0 archive_image_limit", message)
        record = read_json(out / "run.json")
        self.assertEqual(record["status"], "failed")
        self.assertIn("archive_image_limit", record["error"])
        self.assertFalse(list(out.rglob("calls")))

    def test_duplicate_thumbnail_caption_dates_and_bans(self):
        from PIL import Image

        spec = read_json(self.fixture.fixture(self.root / "source"))
        _, _, pool, _, questions = self.plan.sources(spec, Fingerprints())
        case, q = spec["cases"][0], questions["q0"]
        source = next(o for o in q["observations"] if o["observation_id"] == case["local_target"])
        copy_id = "other-id"
        q["observations"].append({**source, "observation_id": copy_id})
        case["sources"][copy_id] = dict(case["sources"][case["local_target"]])
        _, retained, _ = self.plan.check_family(case, q, pool, Fingerprints())
        self.assertNotIn(copy_id, retained)
        case["sources"][copy_id]["family"] = "wrong"
        with self.assertRaisesRegex(ValueError, "duplicate_bytes"):
            self.plan.check_family(case, q, pool, Fingerprints())
        del case["sources"][copy_id]
        with self.assertRaisesRegex(ValueError, "unclassified"):
            self.plan.check_family(case, q, pool, Fingerprints())
        q["observations"].pop()
        other = case["distractor"]
        for kind in ("reencoded", "thumbnail", "caption", "future", "group"):
            altered = copy.deepcopy(pool)
            record = altered.records[other]
            if kind in {"thumbnail", "reencoded"}:
                path = pool.root / (kind + ".png")
                with Image.open(source["rgb_path"]) as im:
                    size = (5, 5) if kind == "thumbnail" else im.size
                    im.resize(size).save(path, compress_level=0)
                record["assets"][0].update(path=path.name, sha256=sha256(path), width=size[0], height=size[1])
            elif kind == "caption":
                record["source_text"] = "x" * 800 + " COPPER%20marker%20q0"
            elif kind == "future":
                record["available_at"] = "2030"
            else:
                record["building_id"] = "b1"
            modified = copy.deepcopy(case)
            modified["sources"][other]["sha256"] = digest(record)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.plan.check_family(modified, q, altered, Fingerprints())
        for text in ("Don't use the archive", "Не используй архив", "Only supplied photos",
                     "Without using the archive", "Без архивных фотографий"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "prohibited"):
                self.plan.check_scope({**q, "question": text}, {})
        with self.assertRaisesRegex(ValueError, "prohibited"):
            self.plan.check_scope(q, {"question_scope": "supplied_observations"})
        for key, bad in (("date_status", "unknown"), ("available_at", "2030")):
            with patch.dict(source, {key: bad}), self.assertRaisesRegex(ValueError, "unverified_local"):
                self.plan.check_family(case, q, pool, Fingerprints())
        case["rubrics"]["Distractor"] = {"claims": {other: "2011"}, "refusals": []}
        with self.assertRaisesRegex(ValueError, "unsupported_claim"):
            list(self.plan.membership(case, q, pool, Fingerprints()))

    def test_lost_call_unpaired_then_changed_bytes(self):
        root = self.root / "trial"
        self.cli(root, "--synthetic")
        execution = root / "execution/run.json"
        manifest = read_json(root / "plan/plan.private.json")
        cell = next(c for c in manifest["cells"] if c["condition"] == "Relocated")
        folder = execution.parent / cell["key"]
        call, = folder.glob("questions/*/*/calls/*-qwen.json")
        saved = call.rename(self.root / "lost.json")
        out = self.root / "partial"
        summary = self.cli(out, "--readback", execution, status=2)
        self.assertEqual((summary["status"], summary["eligible"]), ("completed_with_errors", 11))
        report = read_json(out / "results.private.json")
        missing, = [r for r in report["rows"] if not r["eligible"]]
        self.assertEqual((missing["target_image"], missing["target_metadata"]), ("unknown", "unknown"))
        self.assertIsNone(missing["refusal"])
        self.assertIsNone(missing["correct"])
        self.assertEqual(report["pairs"][0]["missing_ids"], [cell["question_id"]])
        self.assertEqual(report["pairs"][0]["matched_pairs"], 1)
        saved.rename(call)
        with call.open("a") as stream:
            stream.write(" ")
        self.assertIn("mismatch", self.cli(self.root / "reject", "--readback", execution, status=2))

    def test_retries_and_service_error_never_scored_as_refusal(self):
        class RetryPool(self.fixture.ScriptedPool):
            def respond(self, role, payload):
                response = super().respond(role, payload)
                if role == "qwen":
                    if not getattr(self, "tried", False):
                        self.tried = True
                        response["text"] = "invalid"
                    elif json.loads(response["text"])["decision"] == "insufficient_data":
                        response.update(status="error", error="offline outage")
                    else:
                        response["usage"].update(retries=1, model_calls=2, input_tokens=64)
                return response

        link = self.prepare()
        result = self.workflow.execute(link, self.root / "exec", fixture=RetryPool)
        self.assertEqual(result["status"], "completed_with_errors")
        out = self.root / "report"
        summary = self.cli(out, "--readback", self.root / "exec/run.json", status=2)
        self.assertEqual(summary["eligible"], 11)
        rows = read_json(out / "results.private.json")["rows"]
        failed, = [r for r in rows if not r["eligible"]]
        self.assertIn("offline outage", failed["reason"])
        self.assertIsNone(failed["refusal"])
        self.assertEqual(summary["conditions"]["Removed"]["refusal"], 0)
        for row in rows:
            if row["eligible"]:
                self.assertEqual(row["costs"]["qwen_requests"], 2)
                role = row["consumption"]["roles"]["qwen"]
                self.assertEqual((role["model_calls"], role["retries"], role["input_tokens"]), (3, 1, 96))
        for path in (self.root / "exec").glob("*/questions/*/*/calls/*-qwen.json"):
            self.assertNotIn("PRIVATE_CANARY", path.read_text())

    def test_replay_and_tampered_projection_block_execution(self):
        class Cached(self.fixture.ScriptedPool):
            def call(self, role, payload):
                return {**super().call(role, payload), "cache_hit": True}

        class ContaminatedRetry(self.fixture.ScriptedPool):
            def call(self, role, payload):
                if "Copper marker q0" in json.dumps(payload):
                    raise AssertionError("contaminated retry reached worker")
                response = super().call(role, payload)
                if role == "qwen" and "insufficient_data" in response["text"]:
                    response["text"] = "Copper marker q0"
                return response

        link = self.prepare()
        with self.assertRaisesRegex(ValueError, "target_clue_in_request"):
            self.workflow.execute(link, self.root / "retry", fixture=ContaminatedRetry)
        with self.assertRaisesRegex(ValueError, "cache_replay"):
            self.workflow.execute(link, self.root / "cached", fixture=Cached)
        self.assertEqual(read_json(self.root / "cached/run.json")["status"], "failed")
        path = next((self.root / "plan/inputs").glob("*/index.json"))
        with path.open("a") as stream:
            stream.write("\n")
        with patch.object(Cached, "call", side_effect=AssertionError("late check")), self.assertRaises(ValueError):
            self.workflow.execute(link, self.root / "altered", fixture=Cached)


class DiagnosisQualityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def build(self, root, reverse=False):
        # Two overlapping crops of b1, then two independent physical buildings.
        _, package, config = demo.fixture(root / "fixture")
        candidates = read_json(root / "fixture/candidates/candidates.json")
        rows = [next(r for r in candidates["candidates"] if r["region_id"] == name)
                for name in ("change", "overlap", "stable", "occluded")]
        decisions = []
        for i, row in enumerate(rows):
            row["question_id"] = f"q{i}"
            decisions.append({"question_id": row["question_id"], "expected_revision": 0,
                              "reviewer": "synthetic", "status": "approved", "private_notes": "CPU fixture",
                              "label": {"assessment": "confirmed_stability", "observability": "visible",
                                        "reference_answer": "Synthetic stability", "events": [],
                                        "archival_stratum": False}})
        ids = [r["question_id"] for r in rows]
        if reverse:
            ids.reverse()
        source = root / "candidates.json"
        write_json(source, {**candidates, "candidates": rows})
        write_json(root / "decisions.json", {"candidate_sha256": sha256(source), "decisions": decisions})
        write_json(root / "audit.json", {"kind": "www_exposure_audit", "buildings": [
            {"building_id": b, "cohort": "development", "reason": "synthetic"}
            for b in sorted({r["building_id"] for r in rows})]})
        curation.inventory(root / "fixture/inputs/histories", root / "inventory",
                           candidates_path=source, exposure_path=root / "audit.json")
        qa.review(source, root / "decisions.json", root / "review", reviewed_gallery_only=True)
        qa.export(root / "review/reviewed.json", root / "public", question_ids=ids, preserve_selection_order=True)
        demo.archive.import_archive(package, root / "archive")
        demo.archive.index_archive(root / "archive/corpus.json", config, root / "archive-index",
                                   synthetic=True, pool_factory=demo.SyntheticPool)
        index = root / "archive-index/index.json"
        questions, answers = root / "public/questions.json", root / "public/answers.private.json"
        inventory = root / "inventory/inventory.json"
        (root / "inputs").mkdir()
        write_json(root / "inputs/2026-11-17-launch-inputs.private.json",
                   {str(p): sha256(p) for p in (questions, answers, inventory, root / "archive/corpus.json")})
        metrics.plan(questions, answers, inventory, config, root / "plan", archive_index=index, synthetic=True)

        class Matrix(demo.SyntheticPool):
            def call(self, role, payload):
                result = super().call(role, payload)
                if role != "qwen":
                    return result
                value = json.loads(result["text"])
                messages = payload["messages"]
                control = json.loads(messages[-1]["content"][0]["text"])
                if value["type"] == "final":
                    c = messages[0]["content"][0]["text"] == demo.runner.FINAL_SYSTEM
                    b = control["archive_state"]["searches_performed"]
                    correct = ("q1", "q3") if c else ("q0", "q2") if b else ("q0", "q1")
                    if payload["geometry"]["question_id"] in correct:
                        value.update(decision="no_change", boxes=[])
                        result["text"] = json.dumps(value)
                return result

        demo.runner.run(questions, config, root / "inference", archive_index=index,
                        pool_factory=Matrix, synthetic=True)
        metrics.score(questions, answers, root / "inference", root / "plan/plan.private.json", root / "score")

    def test_four_questions_and_fresh_shuffled_run(self):
        numeric = []
        for n in range(2):
            root, out = self.root / f"source-{n}", self.root / f"out-{n}"
            self.build(root, reverse=bool(n))
            args = ["--run", str(root)]
            if n:
                args = ["--run", str(root / "inference"), "--plan", str(root / "plan/plan.private.json"),
                        "--metrics", str(root / "score/metrics.private.json")]
            before = {p: sha256(p) for p in root.rglob("*") if p.is_file()}
            command = [sys.executable, "-s", "-B", "-m", "facade_change", "workflow", "agentic",
                       "www", "diagnose", *args, "--out", str(out), "--quiet"]
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout[:500])
            self.assertEqual(before, {p: sha256(p) for p in root.rglob("*") if p.is_file()})
            self.assertNotIn(str(root), result.stdout)
            self.assertNotIn('"q0"', result.stdout)
            summary = json.loads(result.stdout)
            self.assertEqual(summary["quality_status"], "available")
            group = summary["groups"][0]
            for total in group["quality"].values():
                self.assertEqual((total["structured_correct"], total["questions"]), (2, 4))
            private = read_json(out / "diagnosis.private.json")
            self.assertEqual(private["access"], qa.PRIVATE)
            self.assertEqual([r["physical_building_id"] for r in private["cases"]
                              if r["condition"] == diagnostic.A], ["b1", "b1", "b2", "b3"])
            ab, bc, ac = private["pairs"]
            for pair in (ab, ac):
                self.assertEqual(list(pair["cells"].values()), [1, 1, 1, 1])
            self.assertEqual(list(bc["cells"].values()), [0, 2, 2, 0])
            self.assertEqual(ab["cell_ids"]["second_only"], ["q2"])
            self.assertEqual(ab["cell_ids"]["first_only"], ["q1"])
            self.assertEqual((ab["ideal_correct"], ab["ideal_denominator"]), (3, 4))
            self.assertEqual(ab["full_question_difference"], 0)
            self.assertAlmostEqual(ab["mean_paired_difference"], 1 / 6)
            self.assertEqual(ab["paired_confidence_intervals"]["replicates"], 2000)
            self.assertEqual(ab["paired_confidence_intervals"]["seed"], metrics.AGGREGATION["seed"])
            numeric.append((group["quality"], private["pairs"],
                            [m["stages"] for m in group["trace"].values()]))
        self.assertEqual(*numeric)

    def test_absent_calls_keep_bound_quality(self):
        root = self.root / "approved"
        self.build(root)
        for i, path in enumerate(sorted((root / "inference/questions").glob("*/*/calls"))):
            path.rename(self.root / f"absent-{i}")
        out = self.root / "diagnosis"
        summary = diagnostic.diagnose(root, out)
        self.assertEqual(summary["quality_status"], "available")
        self.assertEqual(summary["groups"][0]["trace"][diagnostic.C]["stages"]["allowed"]["unknown"], 4)
        private = read_json(out / "diagnosis.private.json")
        self.assertTrue(all(r["presentation"] == "unknown" for r in private["cases"]))
        self.assertTrue(all(r["image"] == "unknown" for r in private["evidence"]))
        self.assertEqual(private["calls"], [])

    def test_conflicting_versions_duplicates_and_aggregate_only(self):
        root = self.root / "approved"
        self.build(root)
        plan = read_json(root / "plan/plan.private.json")
        report = read_json(root / "score/metrics.private.json")
        for label, doc, reason in (
                ("plan", {**plan, "archive_corpus_sha256": "0" * 64}, "different_corpus"),
                ("metrics", {**report, "cases": report["cases"] * 2}, "duplicate_score_case"),
                ("metrics", {**report, "cases": report["cases"][:-1]}, "missing_score_cases")):
            with self.subTest(reason=reason):
                path = self.root / "conflicts" / (reason + ".json")
                path.parent.mkdir(exist_ok=True)
                write_json(path, doc)
                out = self.root / (reason + "-out")
                summary = diagnostic.diagnose(root, out, **{label: path})
                self.assertIn(reason, summary["reasons"])
                self.assertNotIn("quality", summary["groups"][0])
                self.assertEqual(summary["trace_status"], "available")
                data = read_json(out / "diagnosis.private.json")
                cohort = plan["cases"][0]["cohort"] if label == "metrics" else "unknown"
                self.assertEqual(data["groups"][0]["cohort"], cohort)
        (self.root / "only").mkdir()
        write_json(self.root / "only/summary.json", report["summaries"])
        result = diagnostic.diagnose(self.root / "only", self.root / "none")
        self.assertEqual(result["status"], "insufficient_artifacts")
        self.assertNotIn("cases", read_json(self.root / "none/diagnosis.private.json"))
        with (root / "inference/results.json").open("ab") as stream:
            stream.write(b"\n")
        damaged = diagnostic.diagnose(root, self.root / "damaged")
        self.assertEqual(damaged["status"], "incompatible")
        self.assertIn("artifact_hash_mismatch", damaged["reasons"])
        self.assertNotIn("pairs", read_json(self.root / "damaged/diagnosis.private.json"))


if __name__ == "__main__":
    unittest.main()
