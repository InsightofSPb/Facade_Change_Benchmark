"""Transport/dispatch and C-only freeze checks; synthetic workers, never Qwen accuracy."""
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

from facade_change.history_features import digest
from facade_change.io import read_json, sha256, write_json
from tests import test_2026_11_15_www as runner_fixtures
from tests import test_2026_11_15_www_curation as review_fixtures

demo, runner, metrics = runner_fixtures.demo, runner_fixtures.runner, review_fixtures.metrics
diagnostic = review_fixtures.diagnostic
A, B, C = runner.CONDITIONS


class ActionDebugTests(unittest.TestCase):
    setUp = runner_fixtures.WWWRunnerTest.setUp
    run_fixture = runner_fixtures.WWWRunnerTest.run_fixture

    def diagnose(self, source="run", destination="diagnosis"):
        out = self.root / destination
        summary = diagnostic.diagnose(self.root / source, out)
        private = read_json(out / "diagnosis.private.json")
        self.assertEqual(private["summary"], summary)
        return private

    def test_rank_cutoff_and_citation_without_pixels_at_the_right_call(self):
        package = read_json(self.package)
        photo = package["records"][0]
        package["records"] = [
            {**photo, "evidence_id": "a-photo"},
            {**photo, "evidence_id": "b-doc", "record_type": "document",
             "assets": [], "access_status": "metadata_only"},
            {**photo, "evidence_id": "c-third"},
            {**photo, "evidence_id": "d-other", "view_id": "other-view"},
        ]
        extra = self.package.with_name("more.json")
        write_json(extra, package)
        demo.archive.import_archive(extra, self.root / "more")
        demo.archive.index_archive(self.root / "more/corpus.json", self.config, self.root / "more-index",
                                   synthetic=True, pool_factory=demo.SyntheticPool)
        self.index = self.root / "more-index/index.json"
        self.run_fixture(protocol={"max_archive_records": 2, "max_archive_images": 0})
        report = self.diagnose()
        self.assertEqual(report["summary"]["quality_status"], "insufficient_artifacts")
        self.assertEqual(report["summary"]["trace_status"], "available")
        self.assertFalse(any("answers.private.json" in p for p in report["input_sha256"]))

        def selected(table, **criteria):
            return [r for r in report[table] if r["question_id"] == "fixture-archival-question"
                    and all(r[k] == v for k, v in criteria.items())]

        first, final = selected("evidence", condition=C, evidence_id="a-photo")
        self.assertEqual((first["call_index"], first["record_sent"]), (0, "no"))
        self.assertEqual((final["image"], final["photo_title"], final["cited"]), ("no", "yes", "yes"))
        case, = selected("cases", condition=C)
        self.assertEqual((case["archive_presentation"], case["archive_image_presentation"]), ("yes", "no"))
        self.assertEqual(final["document_text"], "not_applicable")
        self.assertTrue(final["omitted_image_assets"])
        self.assertEqual(final["image_omission_reason"], "archive_image_limit")
        self.assertEqual(selected("evidence", condition=C, evidence_id="b-doc")[-1]["document_text"], "yes")
        third, = selected("candidates", condition=C, evidence_id="c-third")
        self.assertEqual((third["rank"], third["limit"], third["returned"]), (3, 2, "no"))
        self.assertEqual(third["reason"], "rank_beyond_limit")
        other, = selected("candidates", condition=C, evidence_id="d-other")
        self.assertEqual((other["eligible"], other["reason"]), ("no", "different_building_or_view"))
        action, answer = selected("calls", role="qwen", condition=C)
        self.assertEqual((answer["call_index"], answer["qwen_number"]), (3, 2))
        self.assertEqual(action["call_sha256"], action["source_call_sha256"])
        search, = selected("searches", condition=C)
        self.assertEqual((search["action_call_index"], search["jina_call_indices"]), (0, [1, 2]))
        self.assertEqual(selected("searches", condition=B)[0]["initiator"], "code")
        self.assertEqual(selected("cases", condition=A)[0]["allowed"], "not_applicable")
        self.assertEqual(selected("cases", condition=A)[0]["archive_presentation"], "not_applicable")
        self.assertNotIn("fixture-archival-question", json.dumps(report["summary"]))

    def test_fragment_recovers_only_linked_calls_without_terminal_status(self):
        self.run_fixture()
        fragment = self.root / "fragment"
        shutil.copytree(self.root / "run", fragment, ignore=shutil.ignore_patterns("run.json"))
        before = {p: sha256(p) for p in fragment.rglob("*") if p.is_file()}
        replay = self.root / "replay"
        script = Path(__file__).resolve().parents[1] / "scripts/2026-11-17-www-action-replay.py"
        subprocess.run([sys.executable, "-s", "-B", str(script), "--run", str(fragment),
                        "--out", str(replay)], check=True, stdout=subprocess.DEVNULL)
        report = self.diagnose("fragment")
        summary = report["summary"]
        self.assertEqual((summary["status"], summary["trace_status"]), ("completed", "partial"))
        self.assertIn("missing_run_manifest", summary["reasons"])
        self.assertEqual(summary["quality_status"], "insufficient_artifacts")
        self.assertTrue(report["source"]["fragment"])
        self.assertIsNone(report["source"]["run_id"])
        self.assertEqual(report["source"]["status"], "unknown")
        self.assertNotIn("pairs", report)
        qwen = [c for c in report["calls"] if c["role"] == "qwen"]
        self.assertEqual(len(qwen), read_json(replay / "summary.json")["calls"])
        self.assertEqual((len(qwen), len(report["calls"]) - len(qwen)), (15, 8))
        self.assertTrue(all(c["call_sha256"] == c["source_call_sha256"] for c in qwen))
        self.assertEqual({p: sha256(p) for p in fragment.rglob("*") if p.is_file()}, before)

        # A fragment can also omit results, ledgers and entire questions.
        tiny = self.root / "tiny"
        qid = "fixture-archival-question"
        folder = Path("questions") / qid / C
        (tiny / folder / "calls").mkdir(parents=True)
        for path in (Path("questions.json"), Path("contract.json"), folder / "calls/000-qwen.json",
                     folder / "reply-001.json", folder / "calls/003-qwen.json"):
            shutil.copyfile(fragment / path, tiny / path)
        partial = self.diagnose("tiny", "tiny-diagnosis")
        self.assertEqual(partial["summary"]["trace_status"], "partial")
        self.assertEqual(len(partial["cases"]), 9)
        self.assertEqual([c["call_index"] for c in partial["calls"]], [0])
        self.assertIn("unbound_fragment_call", partial["summary"]["reasons"])
        steps = partial["summary"]["groups"][0]["trace"][C]["stages"]
        self.assertEqual((steps["accepted"]["yes"], steps["accepted"]["unknown"]), (1, 2))
        self.assertEqual(steps["started"]["unknown"], 3)
        for reason in ("request_contract_mismatch", "reply_call_hash_mismatch"):
            copy = self.root / reason
            shutil.copytree(tiny, copy)
            path = copy / folder / "calls/000-qwen.json"
            call = read_json(path)
            reply = copy / folder / "reply-001.json"
            if reason == "request_contract_mismatch":
                call["request"]["geometry"]["www_contract_sha256"] = "0" * 64
                write_json(path, call)
                write_json(reply, {**read_json(reply), "source_call_sha256": sha256(path)})
            else:
                path.write_bytes(path.read_bytes() + b"\n")
            invalid = self.diagnose(reason, reason + "-out")
            self.assertEqual(invalid["summary"]["status"], "incompatible")
            self.assertIn(reason, invalid["summary"]["reasons"])
            self.assertNotIn("calls", invalid)

    def test_fragment_rejects_hash_conflicts_and_requires_linked_replies(self):
        self.run_fixture(conditions=(C,))
        source = self.root / "run"
        folder = Path("questions/fixture-archival-question") / C
        for reason, path, key in (
                ("reply_call_hash_mismatch", folder / "reply-001.json", "source_call_sha256"),
                ("results_contract_mismatch", Path("results.json"), "contract_sha256"),
                ("call_hash_mismatch", folder / "calls/000-qwen.json", None),
                ("questions_hash_mismatch", Path("questions.json"), "kind")):
            with self.subTest(reason=reason):
                copy = self.root / reason
                shutil.copytree(source, copy, ignore=shutil.ignore_patterns("run.json"))
                if key:
                    write_json(copy / path, {**read_json(copy / path), key: "0" * 64})
                else:
                    (copy / path).write_bytes((copy / path).read_bytes() + b"\n")
                report = self.diagnose(reason, reason + "-out")
                self.assertEqual(report["summary"]["status"], "incompatible")
                self.assertIn(reason, report["summary"]["reasons"])
                self.assertNotIn("calls", report)
        shutil.copytree(source, self.root / "no-replies",
                        ignore=shutil.ignore_patterns("run.json", "reply-*.json"))
        unlinked = self.diagnose("no-replies", "no-replies-out")
        self.assertEqual(unlinked["summary"]["trace_status"], "insufficient_artifacts")
        self.assertIn("no_bound_fragment_calls", unlinked["summary"]["reasons"])
        self.assertNotIn("calls", unlinked)

    def test_corrupt_or_active_manifest_cannot_enable_fragment_mode(self):
        self.run_fixture(conditions=(C,))
        for name, reason in (("broken", "invalid_saved_input"), ("active", "nonterminal_run"),
                             ("incomplete", "invalid_run_manifest")):
            with self.subTest(name=name):
                copy = self.root / name
                shutil.copytree(self.root / "run", copy)
                path = copy / "run.json"
                if name == "broken":
                    path.write_text("{", encoding="utf-8")
                elif name == "incomplete":
                    write_json(path, {"kind": "www_task_qa", "status": "completed"})
                else:
                    write_json(path, {**read_json(path), "status": "running"})
                report = self.diagnose(name, name + "-out")
                self.assertEqual(report["summary"]["status"], "incompatible")
                self.assertIn(reason, report["summary"]["reasons"])
                self.assertNotIn("missing_run_manifest", report["summary"]["reasons"])
                self.assertNotIn("calls", report)

    def test_failed_first_archive_request_leaves_archive_presentation_unknown(self):
        class FailAfterRetrieve(demo.SyntheticPool):
            def call(self, role, payload):
                if role == "qwen":
                    control = json.loads(payload["messages"][-1]["content"][0]["text"])
                    if control["archive_state"]["searches_performed"]:
                        return {"status": "error", "error": "synthetic failure", "usage": {}}
                return super().call(role, payload)

        self.run_fixture(conditions=(C,), pool_factory=FailAfterRetrieve)
        report = self.diagnose()
        qid = "fixture-archival-question"
        case, = (r for r in report["cases"] if r["question_id"] == qid)
        self.assertEqual(case["presentation"], "yes")
        self.assertEqual(case["archive_presentation"], "unknown")
        self.assertEqual(case["archive_image_presentation"], "unknown")
        self.assertEqual([(r["call_index"], r["record_sent"]) for r in report["evidence"]
                          if r["question_id"] == qid and r["origin"] == "archive"],
                         [(0, "no"), (3, "unknown")])

    def test_disabled_choice_is_not_a_negative_or_an_incomplete_trace(self):
        self.run_fixture(conditions=(C,), protocol={"max_retrieval_rounds": 0})
        report = self.diagnose()
        self.assertEqual(len(report["calls"]), 3)
        stages = report["summary"]["groups"][0]["trace"][C]["stages"]
        for step in ("allowed", "proposed", "accepted"):
            self.assertTrue(all(c[step] == "not_applicable" for c in report["calls"]))
            self.assertEqual(stages[step], {"yes": 0, "no": 0, "unknown": 0, "not_applicable": 3})
        self.assertEqual(stages["started"]["no"], 3)
        self.assertEqual(stages["delivered"]["no"], 3)
        shutil.copytree(self.root / "run", self.root / "missing", ignore=shutil.ignore_patterns("calls"))
        missing = self.diagnose("missing", "missing-out")
        self.assertEqual(missing["summary"]["groups"][0]["trace"][C]["stages"]["proposed"]["unknown"], 3)

    def test_rejected_proposal_is_not_a_search_or_an_accepted_action(self):
        class Invalid(demo.SyntheticPool):
            def call(self, role, payload):
                result = super().call(role, payload)
                if role == "qwen":
                    result["text"] = '{"type":"retrieve","query":null}'
                return result

        self.run_fixture(conditions=(C,), pool_factory=Invalid)
        report = self.diagnose()
        totals = report["summary"]["groups"][0]["trace"][C]
        steps = totals["stages"]
        self.assertEqual([steps[s]["yes"] for s in diagnostic.STEPS], [3, 3, 0, 0, 0])
        self.assertEqual(totals["new_searches_observed"], 0)
        self.assertGreater(len(report["calls"]), 3)
        self.assertTrue(all(c["saved_rejection"] for c in report["calls"]))
        self.assertEqual(report["searches"], [])

    def test_resume_keeps_verified_history_without_charging_copied_calls(self):
        self.run_fixture()
        self.run_fixture("copy", resume_from=self.root / "run")
        report = self.diagnose("copy")
        stats = report["summary"]["groups"][0]["trace"][C]
        self.assertEqual((stats["reused"], stats["new_searches_observed"]), (3, 0))
        self.assertEqual(stats["original_searches_observed"], 3)
        self.assertEqual(stats["roles"]["qwen"]["requests"], 0)
        self.assertTrue(all(c["reused"] for c in report["calls"]))

    def test_reparse_cannot_rewrite_saved_refusal_and_new_retrieval_counts(self):
        normalize = runner.normalize_stage_reply

        def historical(value, stage, normalizations=None):
            if value.get("type") == "retrieve":
                raise ValueError("synthetic transport refusal")
            return normalize(value, stage, normalizations)

        with patch.object(runner, "normalize_stage_reply", side_effect=historical):
            self.run_fixture(conditions=(C,))
        report = self.diagnose()
        for call in report["calls"]:
            self.assertEqual(call["current_transport_parse"], "retrieve")
            self.assertEqual(call["accepted"], "no")
            self.assertTrue(call["saved_rejection"])
        self.assertTrue(all(row["started"] == "no" for row in report["cases"]))

    def test_two_rounds_and_failed_generation_do_not_prove_presentation(self):
        class FailFinal(demo.SyntheticPool):
            def call(self, role, payload):
                result = super().call(role, payload)
                if role == "qwen":
                    control = json.loads(payload["messages"][-1]["content"][0]["text"])
                    if control["stage"] == "answer":
                        return {"status": "error", "error": "synthetic failure", "usage": {}}
                    result["text"] = '{"type":"retrieve","query":"fixture"}'
                return result

        self.run_fixture(conditions=(C,), pool_factory=FailFinal)
        report = self.diagnose()
        stats = report["summary"]["groups"][0]["trace"][C]
        self.assertEqual(stats["stages"]["started"]["yes"], 3)
        self.assertEqual(stats["new_searches_observed"], 6)
        photos = [r for r in report["evidence"] if r["image_block"] == "yes" and r["request_ok"] == "no"]
        self.assertTrue(photos)
        self.assertTrue(all(r["image"] == "unknown" for r in photos))

    def test_hash_conflict_and_unsafe_output_do_not_produce_comparisons(self):
        self.run_fixture()
        source = self.root / "run"
        with self.assertRaises(ValueError):
            diagnostic.diagnose(source, source / "inside")
        self.assertFalse((source / "inside").exists())
        with self.assertRaises(FileExistsError):
            diagnostic.diagnose(source, self.root / "fixture")
        path = next(source.glob("questions/*/*/calls/*-qwen.json"))
        path.write_bytes(path.read_bytes() + b"\n")
        report = self.diagnose()
        self.assertEqual(report["summary"]["status"], "incompatible")
        self.assertIn("artifact_hash_mismatch", report["summary"]["reasons"])
        self.assertNotIn("pairs", report)

    def test_saved_null_query_is_transport_only_and_nonnull_never_triggers_search(self):
        # Exact action structure present in seven supplied raw responses.
        raw = '{\n  "stage": "choose_action",\n  "action": "answer",\n  "query": null\n}\n'
        parsed = runner.parse_reply(raw)
        before, changes = copy.deepcopy(parsed), []
        self.assertEqual(runner.normalize_action(parsed, changes), {"type": "answer"})
        self.assertEqual(parsed, before)
        self.assertIn("removed_null_query_from_answer", changes)
        refused = {"type": "abstain", "reason": "Synthetic occlusion", "query": None}
        self.assertEqual(runner.normalize_action(refused), {"type": "abstain", "reason": refused["reason"]})
        for query in ("", "archive query", False, [], {}):
            with self.assertRaisesRegex(ValueError, "conflicts with the chosen action"):
                runner.normalize_action({**before, "query": query})
        with self.assertRaises(ValueError):
            runner.normalize_action({**before, "type": "retrieve"})
        with self.assertRaises(ValueError):
            runner.normalize_action({**before, "observation_id": "unrequested-extra-argument"})
        with self.assertRaises(ValueError):
            runner.normalize_action({"type": "retrieve", "query": None})
        with self.assertRaisesRegex(ValueError, "explicit final envelope"):
            runner.normalize_stage_reply({"stage": "answer", "final": {"type": "answer", "boxes": []}}, "choose_action")

    def test_null_query_advances_local_answer_without_retry_and_keeps_stage_contracts(self):
        class NullQueryPool(demo.SyntheticPool):
            def call(self, role, payload):
                if role == "qwen":
                    control = json.loads(payload["messages"][-1]["content"][0]["text"])
                    if control["stage"] == "choose_action" and control["task_scope"]["task"] != "archival_qa":
                        return {"status": "ok", "text": '{"stage":"choose_action","action":"answer","query":null}',
                                "usage": {"model_calls": 1, "input_tokens": 32, "output_tokens": 29,
                                          "images": sum(b["type"] == "image" for m in payload["messages"] for b in m["content"])}}
                return super().call(role, payload)
        self.run_fixture(pool_factory=NullQueryPool)
        stages = self.diagnose()["summary"]["groups"][0]["trace"][C]["stages"]
        self.assertEqual(stages["proposed"], {"yes": 1, "no": 2, "unknown": 0, "not_applicable": 0})
        self.assertEqual(stages["accepted"], stages["proposed"])
        shutil.copytree(self.root / "run", self.root / "partial",
                        ignore=shutil.ignore_patterns("001-qwen.json", "004-qwen.json"))
        partial = self.diagnose("partial", "partial-out")
        observed = partial["summary"]["groups"][0]["trace"][C]["stages"]
        self.assertEqual(observed["proposed"], {"yes": 1, "no": 0, "unknown": 2, "not_applicable": 0})
        self.assertEqual(observed["accepted"], observed["proposed"])
        self.assertEqual(digest(runner.SYSTEM), "46b84a65c29c8674fc6dbaa7675fb73580175bf0c93b140c6a2dc5058244d96c")
        for row in read_json(self.root / "run/results.json")["results"]:
            folder = self.root / "run/questions" / row["question_id"] / row["condition"]
            for call_path in (folder / "calls").glob("*-qwen.json"):
                messages = read_json(call_path)["request"]["messages"]
                control = json.loads(messages[-1]["content"][0]["text"])
                expected = runner.stage_system(row["condition"], control["stage"])
                self.assertEqual(messages[0]["content"][0]["text"], expected)
                self.assertEqual("response_contract" in control, control["stage"] == "answer")
                self.assertEqual("action_contract" in control, control["stage"] == "choose_action")
            if row["condition"] == "bounded_agentic_retrieval" and row["task"] != "archival_qa":
                self.assertEqual(row["costs"]["qwen_requests"], 2)
                self.assertEqual(row["costs"]["retrieval_rounds"], 0)
                trace = read_json(folder / "reply-001.json")
                self.assertIsNone(trace["parsed"]["query"])
                self.assertEqual(trace["normalized_action"], {"type": "answer"})
                self.assertIsNone(trace["validation_error"])
                self.assertEqual(trace["allowed_action"], "retrieve_or_decide")

    def test_replay_missing_pixel_support_is_never_filled_in(self):
        path = Path(__file__).resolve().parents[1] / "scripts/2026-11-17-www-action-replay.py"
        spec = importlib.util.spec_from_file_location("www_action_replay_fixture", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        question = read_json(self.questions)["questions"][0]
        coverage = module.RecordedCoverage({"common_pixels": 1}, question)
        self.assertTrue(coverage.any())
        with self.assertRaises(module.MissingSupport):
            coverage[0:1, 0:1]
        with self.assertRaises(ValueError):
            module.RecordedCoverage({"common_pixels": -1}, question)
        with self.assertRaises(ValueError):
            runner.parse_reply('{"type":"final","decision":"change"')


class SingleConditionScoreTests(unittest.TestCase):
    setUp = review_fixtures.ReviewAndMetricsTest.setUp
    approve = review_fixtures.ReviewAndMetricsTest.approve

    def test_c_only_plan_scores_same_frozen_questions_and_rejects_old_abc_contract(self):
        questions, answers, index = self.approve()
        before = {p: sha256(p) for p in (questions, answers, self.candidates)}
        modes = ("bounded_agentic_retrieval",)
        metrics.plan(questions, answers, self.inventory, self.config, self.root / "c-plan",
                     archive_index=index, synthetic=True, conditions=modes, condition_major=True)
        runner.run(questions, self.config, self.root / "c-run", archive_index=index, synthetic=True,
                   pool_factory=demo.SyntheticPool, conditions=modes, condition_major=True)
        with self.assertRaisesRegex(ValueError, "differ from the predeclared plan"):
            metrics.score(questions, answers, self.root / "c-run", self.root / "plan/plan.private.json", self.root / "wrong-score")
        result = metrics.score(questions, answers, self.root / "c-run", self.root / "c-plan/plan.private.json", self.root / "c-score")
        report = read_json(self.root / "c-score/metrics.private.json")
        self.assertEqual(result["conditions"], list(modes))
        self.assertEqual(result["cohort_condition_rows"], 5)
        self.assertEqual({r["condition"] for r in report["cases"]}, set(modes))
        self.assertTrue(all(r["status"] == "not_planned_in_this_execution"
                            for rows in report["paired_building_differences"].values() for r in rows))
        saved = self.root / "c-score/metrics.private.json"
        good = diagnostic.diagnose(self.root / "c-run", self.root / "diagnosis",
                                   plan=self.root / "c-plan/plan.private.json", metrics=saved)
        self.assertEqual(good["quality_status"], "available")
        self.assertTrue(all(p["status"] == "not_planned_in_this_execution" for p in good["groups"][0]["pairs"]))
        mixed = diagnostic.diagnose(self.root / "c-run", self.root / "mixed",
                                    plan=self.root / "plan/plan.private.json", metrics=saved)
        self.assertEqual(mixed["status"], "incompatible")
        self.assertIn("different_conditions", mixed["reasons"])
        self.assertEqual({p: sha256(p) for p in before}, before)


if __name__ == "__main__":
    unittest.main()
