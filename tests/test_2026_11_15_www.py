"""CPU acceptance for public-only WWW inference; scripted models are explicit fixtures."""
import contextlib
import copy
from functools import partial
import io
import importlib
import json
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from facade_change.history_features import Fingerprints, digest
from facade_change.io import read_json, sha256, write_json
from facade_change.agentic import models

demo = importlib.import_module("facade_change.agentic.2026-11-15_www_demo")
runner = importlib.import_module("facade_change.agentic.2026-11-15_www_runner")
archive = importlib.import_module("facade_change.agentic.2026-11-15_www_archive")
grid_fixture = importlib.import_module("facade_change.agentic.2026-12-25_www_grid_fixture")
_GridPool, _grid_fixture = grid_fixture.GridPool, grid_fixture.grid_fixture


class WWWRunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.questions, self.package, self.config = demo.fixture(self.root / "fixture")
        archive.import_archive(self.package, self.root / "archive")
        archive.index_archive(self.root / "archive/corpus.json", self.config, self.root / "index",
                              pool_factory=demo.SyntheticPool, synthetic=True)
        self.index = self.root / "index/index.json"

    def run_fixture(self, name="run", **kwargs):
        return runner.run(self.questions, self.config, self.root / name, archive_index=self.index,
                          synthetic=True, **{"pool_factory": demo.SyntheticPool, **kwargs})

    def test_three_tasks_identical_cohort_exposure_and_resume(self):
        self.assertEqual(self.run_fixture()["outcome_counts"], {"completed": 8, "abstained": 1, "error": 0})
        records = read_json(self.root / "run/results.json")["results"]
        self.assertEqual({r["task"] for r in records}, runner.TASKS)
        for condition in runner.CONDITIONS:
            rows = [r for r in records if r["condition"] == condition]
            self.assertEqual({r["question_id"] for r in rows}, {r["question_id"] for r in read_json(self.questions)["questions"]})
            for row in rows:
                folder = self.root / "run/questions" / row["question_id"] / condition
                exposed = read_json(folder / "exposure.json")["evidence"]
                self.assertTrue(set(row["answer"]["citations"]) <= set(exposed))
                self.assertNotIn("DO_NOT_EXPOSE", (folder / "messages.json").read_text())
                self.assertLessEqual(row["costs"]["retrieval_rounds"], 2)
                if condition == "photos_only":
                    self.assertTrue(all(r["origin"] == "local_photo" for r in exposed.values()))
        for question in read_json(self.questions)["questions"]:
            messages = [read_json(self.root / "run/questions" / question["question_id"] / c / "messages.json") for c in runner.CONDITIONS]
            self.assertTrue(all(m[1] == messages[0][1] for m in messages))  # Same public question and RGB.
            self.assertEqual(messages[0][0], messages[1][0])  # A/B's shared system is unchanged.
            self.assertEqual(messages[2][0]["content"][0]["text"], runner.FINAL_SYSTEM)
        self.run_fixture("resume", resume_from=self.root / "run")
        self.run_fixture("resume-again", resume_from=self.root / "resume")
        self.assertTrue(all(r["costs"]["model_calls"] == 0 for r in read_json(self.root / "resume/results.json")["results"]))
        resumed_costs = [read_json(p) for p in (self.root / "resume/questions").glob("*/*/costs.json")]
        self.assertTrue(all(r["model_calls"] == 0 and r["source_costs"]["model_calls"] > 0 for r in resumed_costs))
        contract = read_json(self.root / "run/contract.json")
        self.assertEqual(contract["prompt_revision"], runner.PROMPT_REVISION)
        self.assertEqual(contract["prompt_sha256"], digest(runner.SYSTEM))
        with patch.object(runner, "SYSTEM", runner.SYSTEM + "\nChanged fixture instruction"), self.assertRaisesRegex(ValueError, "Resume .*changed"):
            self.run_fixture("changed-prompt", resume_from=self.root / "run")
        self.assertFalse((self.root / "changed-prompt").exists())
        self.config["budgets"]["max_output_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "Resume .*changed"):
            self.run_fixture("bad-resume", resume_from=self.root / "run")

    def test_agent_can_finish_locally_without_any_retrieval_dispatch(self):
        class LocalOnly(demo.SyntheticPool):
            def call(self, role, payload):
                if role == "jina":
                    raise AssertionError("A scripted local-only final must not dispatch retrieval")
                # Script an answer/abstention choice without retrieval. This
                # does not test whether a real model follows the new instruction.
                scripted = copy.deepcopy(payload)
                control = json.loads(scripted["messages"][-1]["content"][0]["text"])
                control["allowed_action"] = "decide" if control["stage"] == "choose_action" else "final"
                scripted["messages"][-1]["content"][0]["text"] = json.dumps(control)
                response = super().call(role, scripted)
                if control["stage"] == "choose_action":
                    value = json.loads(response["text"])
                    value["action"] = value.pop("type")
                    value["stage"] = "choose_action"
                    value.setdefault("reason", "Synthetic local sufficiency; not factual evidence")
                    response["text"] = json.dumps(value)
                return response
        modes = (runner.CONDITIONS[0], runner.CONDITIONS[2])
        result = self.run_fixture(pool_factory=LocalOnly, conditions=modes)
        self.assertEqual(result["outcome_counts"], {"completed": 4, "abstained": 2, "error": 0})
        for row in read_json(self.root / "run/results.json")["results"]:
            self.assertEqual(row["costs"]["retrieval_rounds"], 0)
            self.assertEqual(row["costs"]["qwen_requests"], 1 if row["condition"] == "photos_only" else 2)
            folder = self.root / "run/questions" / row["question_id"] / row["condition"]
            exposed = read_json(folder / "exposure.json")
            self.assertEqual(exposed["tools"], [])
            self.assertTrue(all(r["origin"] == "local_photo" for r in exposed["evidence"].values()))
        for question in read_json(self.questions)["questions"]:
            messages = [read_json(self.root / "run/questions" / question["question_id"] / c / "messages.json") for c in modes]
            self.assertEqual(messages[0][1], messages[1][1])  # Same question, scope and RGB; C has stage-scoped formatting.
            controls = [json.loads(m[2]["content"][0]["text"]) for m in messages]
            self.assertEqual([c["allowed_action"] for c in controls], ["final", "retrieve_or_decide"])
            self.assertEqual([c["remaining_retrieval_rounds"] for c in controls], [0, 2])

    def test_private_or_unknown_fields_cannot_enter_public_manifest(self):
        value = read_json(self.questions)
        value["questions"][0]["reviewed_labels"] = {"assessment": "earliest_presence"}
        write_json(self.questions, value)
        with self.assertRaises(ValueError):
            self.run_fixture()

    def test_later_archive_does_not_replace_local_task_in_any_condition(self):
        public = read_json(self.questions)
        question = public["questions"][1]
        write_json(self.questions, {**public, "questions": [question]})
        package = read_json(self.package)
        record = package["records"][0]
        record["observation_date"].update(start="2024", end="2024")
        record.update(publication_date="2024", available_at="2024")
        write_json(self.package, package)
        archive.import_archive(self.package, self.root / "later-archive")
        archive.index_archive(self.root / "later-archive/corpus.json", self.config, self.root / "later-index",
                              pool_factory=demo.SyntheticPool, synthetic=True)
        self.index = self.root / "later-index/index.json"
        self.assertNotIn("2024", question["task_dates"])
        summary = self.run_fixture()
        self.assertEqual(summary["outcome_counts"], {"completed": 3, "abstained": 0, "error": 0})
        scopes = []
        for row in read_json(self.root / "run/results.json")["results"]:
            folder = self.root / "run/questions" / row["question_id"] / row["condition"]
            calls = [read_json(p) for p in sorted((folder / "calls").glob("*-qwen.json"))]
            controls = [json.loads(c["request"]["messages"][-1]["content"][0]["text"]) for c in calls]
            initial = json.loads(calls[0]["request"]["messages"][1]["content"][0]["text"])
            scope = initial["task_scope"]
            scopes.append(scope)
            self.assertEqual(scope["task"], question["task"])
            self.assertEqual(scope["question"], question["question"])
            self.assertEqual(scope["task_dates"], question["task_dates"])
            self.assertEqual(set(scope["local_observation_ids"]), {o["observation_id"] for o in question["observations"]})
            self.assertTrue(all(c["task_scope"] == scope for c in controls))
            self.assertTrue(all("required_decisions" not in c for c in controls))
            self.assertTrue(set(row["answer"]["citations"]) <= set(scope["local_observation_ids"]))
            if row["condition"] != "photos_only":
                self.assertIn("fixture-archive-b1", controls[-1]["archive_state"]["exposed_archive_evidence_ids"])
                self.assertEqual(row["costs"]["retrieval_rounds"], 1)
        self.assertTrue(all(scope == scopes[0] for scope in scopes))

    def test_local_uncertainty_can_still_abstain_after_retrieval(self):
        reason = "Синтетический пример: локальная область закрыта лесами; сравнение недостаточно"

        class UncertainLocal(demo.SyntheticPool):
            def call(self, role, payload):
                response = super().call(role, payload)
                if role == "qwen":
                    control = json.loads(payload["messages"][-1]["content"][0]["text"])
                    if control["stage"] == "choose_action" and control["archive_state"]["searches_performed"]:
                        response["text"] = json.dumps({"type": "abstain", "reason": reason})
                return response

        public = read_json(self.questions)
        write_json(self.questions, {**public, "questions": [public["questions"][1]]})
        summary = self.run_fixture(pool_factory=UncertainLocal, conditions=("bounded_agentic_retrieval",))
        self.assertEqual(summary["outcome_counts"], {"completed": 0, "abstained": 1, "error": 0})
        row = read_json(self.root / "run/results.json")["results"][0]
        self.assertEqual(row["answer"]["decision"], "insufficient_data")
        self.assertEqual(row["answer"]["limitations"], [reason])
        self.assertEqual(row["costs"]["retrieval_rounds"], 1)

    def test_action_selection_has_no_final_scaffold_and_preserves_archive_state(self):
        self.run_fixture(conditions=("bounded_agentic_retrieval",))
        states = set()
        for row in read_json(self.root / "run/results.json")["results"]:
            folder = self.root / "run/questions" / row["question_id"] / row["condition"]
            calls = [read_json(path) for path in sorted((folder / "calls").glob("*-qwen.json"))]
            controls = [json.loads(call["request"]["messages"][-1]["content"][0]["text"]) for call in calls]
            self.assertEqual([c["stage"] for c in controls], ["choose_action", "choose_action", "answer"])
            self.assertEqual(controls[0]["archive_state"]["search_status"], "not_searched")
            self.assertEqual(controls[0]["archive_state"]["searches_performed"], 0)
            self.assertNotIn("response_contract", calls[0]["request"]["messages"][1]["content"][0]["text"])
            self.assertNotIn("response_contract", controls[0])
            self.assertNotIn("response_contract", controls[1])
            self.assertIn("response_contract", controls[2])
            self.assertEqual(controls[1]["archive_state"], controls[2]["archive_state"])
            states.add(controls[1]["archive_state"]["search_status"])
            self.assertEqual(row["costs"]["qwen_requests"], 3)
            self.assertEqual(row["costs"]["output_tokens"], 3 * 60)
            self.assertEqual(row["costs"]["input_tokens"], sum(c["usage"]["input_tokens"] for c in row["costs"]["calls"]))
        self.assertEqual(states, {"no_matches", "records_returned"})
        events = [json.loads(line) for line in (self.root / "run/events.jsonl").read_text().splitlines()]
        choices = [event for event in events if event["event_type"] == "agent_action_selected"]
        self.assertEqual(len(choices), 6)

    def test_archival_answer_rejects_local_only_support_even_when_archive_is_exposed(self):
        question = read_json(self.questions)["questions"][2]
        folder = self.root / "prepared-archive"
        folder.mkdir()
        prepared, evidence, common, support = runner._prepare(question, folder, Fingerprints(), runner.PROTOCOL)
        search = archive.ArchiveSearch(self.index, self.config, Fingerprints(), synthetic=True)
        identifier = next(iter(search.records))
        evidence[identifier], _ = runner._expose_archive(search, {"evidence_id": identifier}, 0)
        answer = {"type": "final", "decision": "supported", "answer_text": "Synthetic claim",
                  "citations": [next(iter(evidence))], "observation_ids": [], "date_interval": None,
                  "boxes": [], "limitations": []}
        with self.assertRaisesRegex(ValueError, "cited archive record"):
            runner.validate_answer(answer, question, evidence, prepared, common, support, runner.PROTOCOL)
        answer["citations"] = [identifier]
        self.assertEqual(runner.validate_answer(answer, question, evidence, prepared, common, support,
                                               runner.PROTOCOL)["status"], "completed")

    def test_stage_action_envelope_dispatches_and_keeps_raw_choice(self):
        class EnvelopePool(demo.SyntheticPool):
            def call(self, role, payload):
                response = super().call(role, payload)
                if role != "qwen":
                    return response
                value = json.loads(response["text"])
                if value["type"] == "final":
                    return response
                value["action"] = value.pop("type")
                value["stage"] = "choose_action"
                value["reason"] = "Synthetic reasoning, not an evidence record"
                value.pop("observation_id", None)
                response["text"] = json.dumps(value)
                return response

        result = self.run_fixture(pool_factory=EnvelopePool, conditions=("bounded_agentic_retrieval",))
        self.assertEqual(result["outcome_counts"], {"completed": 3, "abstained": 0, "error": 0})
        for row in read_json(self.root / "run/results.json")["results"]:
            folder = self.root / "run/questions" / row["question_id"] / row["condition"]
            reply = read_json(folder / "reply-001.json")
            self.assertEqual(reply["parsed"]["action"], "retrieve")
            self.assertNotIn("type", reply["parsed"])
            self.assertEqual(reply["normalized_action"]["type"], "retrieve")
            self.assertEqual(reply["normalized_action"]["reason"], reply["parsed"]["reason"])
            self.assertIn("action_key_to_type", reply["normalizations"])
            tool = read_json(folder / "retrieval-01.json")
            self.assertEqual(tool["arguments"]["query"], reply["parsed"]["query"])
            self.assertIsNone(tool["arguments"]["observation_id"])
            self.assertEqual(row["costs"]["retrieval_rounds"], 1)
            self.assertEqual(row["costs"]["qwen_requests"], 3)

    def test_consistent_action_discriminators_preserve_content_and_reject_conflicts(self):
        for action in ("retrieve", "answer", "abstain"):
            extras = {"query": "dated facade photo", "observation_id": "local-id"} if action == "retrieve" else {}
            for discriminator in (action, "action"):
                value = {"stage": "choose_action", "type": discriminator, "action": action,
                         "reason": "Synthetic explanation", **extras}
                original = copy.deepcopy(value)
                changes = []
                checked = runner.normalize_action(value, changes)
                self.assertEqual(checked, {"type": action, "reason": value["reason"], **extras})
                self.assertEqual(value, original)
                self.assertTrue(changes)
        for value in (
            {"type": "retrieve", "action": "answer", "query": "unchanged query"},
            {"type": "answer", "action": "abstain", "reason": "conflict"},
            {"type": "action", "action": "retrieve"},
            {"type": "action", "action": "unknown"},
            {"type": "action", "action": "abstain"},
            {"type": "action", "action": ["answer"]},
            {"type": "action", "action": "answer", "decision": "change"},
            {"stage": "answer", "type": "action", "action": "retrieve", "query": "wrong stage"},
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                runner.normalize_action(value)

    def test_dual_action_discriminators_dispatch_without_retries(self):
        for generic in (False, True):
            class DualPool(demo.SyntheticPool):
                def call(self, role, payload):
                    response = super().call(role, payload)
                    if role == "qwen":
                        value = json.loads(response["text"])
                        if value["type"] != "final":
                            value["action"] = value["type"]
                            if generic:
                                value["type"] = "action"
                            response["text"] = json.dumps(value)
                    return response

            name = "dual-generic" if generic else "dual-matching"
            summary = self.run_fixture(name, pool_factory=DualPool, conditions=("bounded_agentic_retrieval",))
            self.assertEqual(summary["outcome_counts"], {"completed": 3, "abstained": 0, "error": 0})
            for row in read_json(self.root / name / "results.json")["results"]:
                self.assertEqual(row["costs"]["qwen_requests"], 3)
                self.assertEqual(row["costs"]["retrieval_rounds"], 1)
                folder = self.root / name / "questions" / row["question_id"] / row["condition"]
                reply = read_json(folder / "reply-001.json")
                self.assertEqual(reply["parsed"]["action"], "retrieve")
                self.assertEqual(reply["normalized_action"]["type"], "retrieve")
                self.assertEqual(reply["normalized_action"]["query"], reply["parsed"]["query"])
                self.assertIsNone(reply["validation_error"])

    def test_unsupported_archive_answer_choice_can_retry_with_real_tool_dispatch(self):
        public = read_json(self.questions)
        question = public["questions"][2]
        write_json(self.questions, {**public, "questions": [question]})
        self.config["budgets"]["max_model_calls"] = 5

        class PrematureAnswer(demo.SyntheticPool):
            sent_bad_choice = False

            def call(self, role, payload):
                result = super().call(role, payload)
                if role == "qwen" and not self.sent_bad_choice:
                    self.sent_bad_choice = True
                    result["text"] = '{"type":"answer"}'
                return result

        result = self.run_fixture(pool_factory=PrematureAnswer, conditions=("bounded_agentic_retrieval",))
        self.assertEqual(result["outcome_counts"], {"completed": 1, "abstained": 0, "error": 0})
        row = read_json(self.root / "run/results.json")["results"][0]
        self.assertEqual(row["costs"]["qwen_requests"], 4)
        self.assertEqual(row["costs"]["retrieval_rounds"], 1)
        first = read_json(self.root / "run/questions" / question["question_id"] / row["condition"] / "reply-001.json")
        self.assertIn("No archive evidence", first["validation_error"])
        self.assertEqual(row["answer"]["citations"], ["fixture-archive-b1"])

    def test_stage_only_draft_preserves_content_and_rejects_conflicting_discriminators(self):
        draft = {"type": "archival_qa", "answer": {"source": "connected archive",
                 "documented_shoot_date": "2009", "evidence_id": "local-fixture-photo"}}
        value = {"stage": "answer", "response_contract": draft}
        original = copy.deepcopy(value)
        changes = []
        normalized = runner.normalize_action(value, changes)
        self.assertEqual(normalized, {"type": "answer", "response_contract": draft})
        self.assertEqual(value, original)
        self.assertIn("answer_stage_draft_to_answer_choice", changes)
        for conflicting in (
            {**value, "action": "retrieve", "query": "fixture query"},
            {**value, "type": "archival_qa"},
            {**value, "action": "answer", "type": "retrieve"},
            {**value, "response": draft},
            {"stage": "answer", "response_contract": None},
            {"response_contract": draft},
        ):
            with self.subTest(reply=conflicting), self.assertRaises(ValueError):
                runner.normalize_action(conflicting)

    def test_stage_only_archive_draft_requires_model_selected_retrieval(self):
        public = read_json(self.questions)
        question = public["questions"][2]
        write_json(self.questions, {**public, "questions": [question]})
        self.config["budgets"]["max_model_calls"] = 5
        draft = {"stage": "answer", "response_contract": {"type": "archival_qa", "answer": {
            "source": "connected archive", "documented_shoot_date": "2009",
            "evidence_id": question["observations"][0]["observation_id"]}}}

        for corrected in (False, True):
            class DraftPool(demo.SyntheticPool):
                sent_draft = False

                def call(self, role, payload):
                    response = super().call(role, payload)
                    if role == "qwen" and (not self.sent_draft or not corrected):
                        self.sent_draft = True
                        response["text"] = json.dumps(draft)
                    return response

            with self.subTest(model_corrects_reply=corrected):
                name = "corrected-draft" if corrected else "repeated-draft"
                summary = self.run_fixture(name, pool_factory=DraftPool, conditions=("bounded_agentic_retrieval",))
                self.assertEqual(summary["outcome_counts"], {
                    "completed": int(corrected), "abstained": 0, "error": int(not corrected)})
                row = read_json(self.root / name / "results.json")["results"][0]
                self.assertEqual(row["costs"]["qwen_requests"], 4 if corrected else 2)
                self.assertEqual(row["costs"]["retrieval_rounds"], int(corrected))
                folder = self.root / name / "questions" / question["question_id"] / row["condition"]
                first = read_json(folder / "reply-001.json")
                self.assertEqual(first["parsed"], draft)
                self.assertEqual(first["normalized_action"]["response_contract"], draft["response_contract"])
                self.assertIsNone(first["normalized_final"])
                self.assertIn("local_photo IDs are not archive sources", first["validation_error"])
                call = read_json(folder / "calls/000-qwen.json")
                photos = [json.loads(b["text"]) for b in call["request"]["messages"][1]["content"][1:]
                          if b["type"] == "text"]
                self.assertTrue(all(p["origin"] == "local_photo" for p in photos))
                if corrected:
                    self.assertEqual(row["answer"]["citations"], ["fixture-archive-b1"])
                else:
                    self.assertIsNone(row["answer"])
                    self.assertFalse(list(folder.glob("retrieval-*.json")))

    def test_incomplete_final_cannot_bypass_answer_validation(self):
        class PrematureFinal(demo.SyntheticPool):
            def call(self, role, payload):
                if role == "jina":
                    raise AssertionError("An invalid final must not cause automatic retrieval")
                result = super().call(role, payload)
                result["text"] = '{"type":"final"}'
                return result

        result = self.run_fixture(pool_factory=PrematureFinal, conditions=("bounded_agentic_retrieval",))
        self.assertEqual(result["outcome_counts"], {"completed": 0, "abstained": 0, "error": 3})
        for row in read_json(self.root / "run/results.json")["results"]:
            self.assertIn("missing fields", row["error"])
            self.assertEqual(row["costs"]["qwen_requests"], 2)
            self.assertEqual(row["costs"]["retrieval_rounds"], 0)

    def test_explicit_nested_final_completes_locally_without_another_model_call(self):
        public = read_json(self.questions)
        question = public["questions"][1]
        write_json(self.questions, {**public, "questions": [question]})
        envelopes = ({"type": "answer"}, {"stage": "choose_action", "action": "answer"},
                     {"stage": "answer"}, {}, {"type": "final"})
        for number, envelope in enumerate(envelopes):
            class NestedFinal(demo.SyntheticPool):
                def call(self, role, payload):
                    if role == "jina":
                        raise AssertionError("A complete local answer must not trigger retrieval")
                    scripted = copy.deepcopy(payload)
                    control = json.loads(scripted["messages"][-1]["content"][0]["text"])
                    control.update(stage="answer", allowed_action="final")
                    scripted["messages"][-1]["content"][0]["text"] = json.dumps(control)
                    response = super().call(role, scripted)
                    value = json.loads(response["text"])
                    del value["type"]
                    response["text"] = json.dumps({**envelope, "final": value})
                    return response

            with self.subTest(envelope=envelope):
                name = f"nested-{number}"
                summary = self.run_fixture(name, pool_factory=NestedFinal, conditions=("bounded_agentic_retrieval",))
                self.assertEqual(summary["outcome_counts"], {"completed": 1, "abstained": 0, "error": 0})
                row = read_json(self.root / name / "results.json")["results"][0]
                self.assertEqual(row["costs"]["qwen_requests"], 1)
                self.assertEqual(row["costs"]["retrieval_rounds"], 0)
                folder = self.root / name / "questions" / question["question_id"] / row["condition"]
                raw = read_json(folder / "final_raw.json")
                for returned, given in zip(row["answer"]["boxes"], raw["final"]["boxes"]):
                    self.assertEqual({k: returned[k] for k in given}, given)
                prepared = read_json(self.root / name / "questions" / question["question_id"] / "preparation.json")
                evidence = read_json(folder / "exposure.json")["evidence"]
                common = np.load(Path(prepared["common_support_path"]), allow_pickle=False)
                support = {"evidence_id": "fixture-support", "geometry": {"crop_shape": list(common.shape)}}
                for invalid in ({"type": "retrieve", "query": "q", "final": raw["final"]},
                                {"type": "answer", "final": {}}, {"type": "answer", "final": None},
                                {**raw, "final": {**raw["final"], "citations": ["unseen"]}}):
                    with self.assertRaises(ValueError):
                        runner.validate_answer(invalid, question, evidence, prepared, common, support, runner.PROTOCOL)

    def test_complete_stage_final_can_finish_without_redundant_choice(self):
        class DirectFinal(demo.SyntheticPool):
            def call(self, role, payload):
                if role == "jina":
                    raise AssertionError("A complete local final must not cause retrieval")
                scripted = copy.deepcopy(payload)
                control = json.loads(scripted["messages"][-1]["content"][0]["text"])
                control.update(stage="answer", allowed_action="final")
                scripted["messages"][-1]["content"][0]["text"] = json.dumps(control)
                response = super().call(role, scripted)
                value = json.loads(response["text"])
                del value["type"]
                value["stage"] = "answer"
                response["text"] = json.dumps(value)
                return response

        summary = self.run_fixture(pool_factory=DirectFinal, conditions=("bounded_agentic_retrieval",))
        self.assertEqual(summary["outcome_counts"], {"completed": 2, "abstained": 1, "error": 0})
        for row in read_json(self.root / "run/results.json")["results"]:
            self.assertEqual(row["costs"]["qwen_requests"], 1)
            self.assertEqual(row["costs"]["retrieval_rounds"], 0)
            folder = self.root / "run/questions" / row["question_id"] / row["condition"]
            reply = read_json(folder / "reply-001.json")
            self.assertIsNone(reply["normalized_action"])
            self.assertEqual(reply["normalized_final"], {
                **{k: v for k, v in reply["parsed"].items() if k != "stage"}, "type": "final"})
            self.assertEqual(read_json(folder / "final_raw.json"), reply["parsed"])

    def test_archive_draft_selects_answer_but_only_complete_final_is_scored(self):
        draft = {"type": "archival_qa", "answer": {"source": "https://example.invalid/draft",
                 "evidence_id": "unverified-draft-id", "date": "1900-01-01", "precision": "year"}}

        class DraftThenFinal(demo.SyntheticPool):
            def call(self, role, payload):
                response = super().call(role, payload)
                if role == "qwen":
                    value = json.loads(response["text"])
                    if value["type"] == "answer":
                        value = {"stage": "answer", "action": "answer", "response_contract": draft}
                    elif value["type"] == "final":
                        del value["type"]
                        value["stage"] = "answer"
                    response["text"] = json.dumps(value)
                return response

        public = read_json(self.questions)
        question = public["questions"][2]
        write_json(self.questions, {**public, "questions": [question]})
        summary = self.run_fixture(pool_factory=DraftThenFinal, conditions=("bounded_agentic_retrieval",))
        self.assertEqual(summary["outcome_counts"], {"completed": 1, "abstained": 0, "error": 0})
        row = read_json(self.root / "run/results.json")["results"][0]
        self.assertEqual(row["costs"]["qwen_requests"], 3)
        self.assertEqual(row["costs"]["retrieval_rounds"], 1)
        self.assertEqual(row["answer"]["citations"], ["fixture-archive-b1"])
        folder = self.root / "run/questions" / question["question_id"] / row["condition"]
        choice = read_json(folder / "reply-002.json")
        self.assertIsNone(choice["normalized_final"])
        self.assertIsNone(choice["validation_error"])
        self.assertEqual(choice["normalized_action"]["response_contract"], draft)
        last = read_json(folder / "reply-003.json")
        self.assertEqual(row["answer"], {**last["normalized_final"], "status": "completed"})

    def test_retrieval_cap_goes_directly_to_final_with_unchanged_call_accounting(self):
        class SearchUntilCap(demo.SyntheticPool):
            def call(self, role, payload):
                response = super().call(role, payload)
                if role == "qwen":
                    control = json.loads(payload["messages"][-1]["content"][0]["text"])
                    if control["stage"] == "choose_action":
                        query = "synthetic search " + str(control["archive_state"]["searches_performed"])
                        response["text"] = json.dumps({"type": "retrieve", "query": query})
                return response

        public = read_json(self.questions)
        question = public["questions"][2]
        write_json(self.questions, {**public, "questions": [question]})
        for cap, expected_rounds in ((4, 2), (1, 1)):
            with self.subTest(max_archive_records=cap):
                name = f"cap-{cap}"
                summary = self.run_fixture(name, pool_factory=SearchUntilCap,
                    protocol={**runner.PROTOCOL, "max_archive_records": cap}, conditions=("bounded_agentic_retrieval",))
                self.assertEqual(summary["outcome_counts"], {"completed": 1, "abstained": 0, "error": 0})
                row = read_json(self.root / name / "results.json")["results"][0]
                self.assertEqual(row["costs"]["retrieval_rounds"], expected_rounds)
                self.assertEqual(row["costs"]["qwen_requests"], expected_rounds + 1)
                self.assertEqual(row["costs"]["budget_output_tokens"], (expected_rounds + 1) * 60)
                folder = self.root / name / "questions" / question["question_id"] / row["condition"]
                calls = [read_json(p) for p in sorted((folder / "calls").glob("*-qwen.json"))]
                controls = [json.loads(c["request"]["messages"][-1]["content"][0]["text"]) for c in calls]
                self.assertEqual([c["stage"] for c in controls], ["choose_action"] * expected_rounds + ["answer"])
                self.assertIn("output_instruction", controls[-1])
                events = [json.loads(line) for line in (self.root / name / "events.jsonl").read_text().splitlines()]
                self.assertEqual(sum(e["event_type"] == "agent_final_required" for e in events), 1)

    def test_identity_freeze_and_asset_hash(self):
        value = read_json(self.package)
        base = value["records"][0]
        for status in ("probable", "unresolved", "distractor"):
            value["records"].append({**copy.deepcopy(base), "evidence_id": status, "identity_status": status})
        write_json(self.package, value)
        archive.import_archive(self.package, self.root / "archive2")
        archive.index_archive(self.root / "archive2/corpus.json", self.config, self.root / "index2",
                              pool_factory=demo.SyntheticPool, synthetic=True)
        search = archive.ArchiveSearch(self.root / "index2/index.json", self.config, Fingerprints(), synthetic=True)
        question = read_json(self.questions)["questions"][1]
        allowed, excluded = search.eligible(question)
        self.assertEqual(allowed, [base["evidence_id"]])
        self.assertEqual(len(excluded), 3)
        with self.assertRaisesRegex(ValueError, "consistently frozen"):
            search.eligible({**question, "knowledge_cutoff": "2026-11-16"})
        (self.root / "archive/assets" / Path(base["assets"][0]["path"]).name).exists()
        corpus = read_json(self.root / "archive/corpus.json")
        asset = self.root / "archive" / corpus["records"][0]["assets"][0]["path"]
        asset.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            archive.ArchiveSearch(self.index, self.config, Fingerprints(), synthetic=True)

    def test_no_synthetic_index_in_production(self):
        with self.assertRaisesRegex(ValueError, "synthetic"):
            archive.ArchiveSearch(self.index, self.config, Fingerprints())

    def test_archive_metadata_names_only_actually_shown_observations(self):
        search = archive.ArchiveSearch(self.index, self.config, Fingerprints(), synthetic=True)
        identifier = next(iter(search.records))
        question = read_json(self.questions)["questions"][1]
        for remaining in (0, 1):
            with self.subTest(remaining_images=remaining):
                record, blocks = runner._expose_archive(search, {"evidence_id": identifier}, remaining)
                metadata = json.loads(blocks[0]["text"])
                self.assertEqual(metadata["origin"], "archive")
                self.assertEqual(metadata["observation_id"], identifier if remaining else None)
                self.assertEqual(metadata["image_exposed"], bool(remaining))
                self.assertEqual(sum(b["type"] == "image" for b in blocks), remaining)
                contract = runner.response_contract(question, {identifier: record}, {"compared_observations": []})
                self.assertEqual(contract["exposed_citation_ids"], [identifier])
                self.assertEqual(set(contract["shown_photo_capture_intervals"]), {identifier} if remaining else set())

    def test_retrieved_contract_exposes_exact_dates_before_answering_in_both_modes(self):
        public = read_json(self.questions)
        question = next(q for q in public["questions"] if q["task"] == "earliest_evidence")
        write_json(self.questions, {**public, "questions": [question]})
        package = read_json(self.package)
        row = package["records"][0]
        row.update(building_id=question["building_id"], view_id=question["view_id"])

        class ArchiveAnswer(demo.SyntheticPool):
            def call(self, role, payload):
                response = super().call(role, payload)
                if role != "qwen":
                    return response
                value = json.loads(response["text"])
                if value["type"] == "final":
                    tool = next(m for m in reversed(payload["messages"])
                                if '"retrieval_status"' in m["content"][0].get("text", ""))
                    contract = json.loads(payload["messages"][-1]["content"][0]["text"])["response_contract"]
                    photo = json.loads(tool["content"][1]["text"])
                    identifier = photo["observation_id"]
                    value.update(citations=[identifier], observation_ids=[identifier], date_interval={
                        **contract["shown_photo_capture_intervals"][identifier], "uncertain": False})
                    response["text"] = json.dumps(value)
                return response

        for precision, start, end in (("day", "2008-09-28", "2008-09-28"),
                                      ("month", "2008-09", "2008-09"),
                                      ("interval", "2007", "2008")):
            with self.subTest(precision=precision):
                row["observation_date"].update(start=start, end=end, precision=precision)
                write_json(self.package, package)
                archive.import_archive(self.package, self.root / (precision + "-archive"))
                archive.index_archive(self.root / (precision + "-archive/corpus.json"), self.config,
                                      self.root / (precision + "-index"), pool_factory=demo.SyntheticPool, synthetic=True)
                result = runner.run(self.questions, self.config, self.root / precision,
                    archive_index=self.root / (precision + "-index/index.json"),
                    conditions=runner.CONDITIONS[1:], pool_factory=ArchiveAnswer, synthetic=True)
                self.assertEqual(result["outcome_counts"], {"completed": 2, "abstained": 0, "error": 0})
                for answer in read_json(self.root / precision / "results.json")["results"]:
                    self.assertEqual(answer["answer"]["date_interval"], {
                        "start": start, "end": end, "precision": precision, "uncertain": False})
                    folder = self.root / precision / "questions" / question["question_id"] / answer["condition"]
                    exposed = read_json(folder / "exposure.json")["evidence"]
                    prepared = {"compared_observations": []}
                    bad = copy.deepcopy(answer["answer"])
                    del bad["status"]
                    bad["date_interval"].update(start="2008", end="2008", precision="year")
                    original = copy.deepcopy(bad)
                    with self.assertRaisesRegex(ValueError, "documented date precision"):
                        runner.validate_answer(bad, question, exposed, prepared, None, None, runner.PROTOCOL)
                    self.assertEqual(bad, original)

    def test_archive_local_grid(self):
        self.grid_example(self.root / "g1")

    def grid_example(self, root):
        """The runbook calls this same offline acceptance with a persistent fresh root."""
        spec = {"seed": 8, "synthetic_fixture": True, "models_executed": False,
                "fixture_sha256": sha256(Path(__file__)),
                "skipped": {"real_jina": "offline CPU fixture", "retrieval_quality": "deferred to G2"}}
        journal = archive.new_run(root, spec, "www_archive_grid_fixture")
        try:
            with patch.object(models, "_Worker", side_effect=AssertionError("live worker")), \
                    patch("socket.socket.connect", side_effect=AssertionError("network")), \
                    patch("socket.getaddrinfo", side_effect=AssertionError("DNS")):
                result = self._exercise_grid(journal.out, journal.record["config"]["seed"])
            write_json(journal.out / "summary.json", result)
            archive.complete_run(journal, "completed", summary=result)
            return result
        except BaseException as exc:
            archive.complete_run(journal, "failed", error=str(exc))
            raise
        finally:
            journal.close()

    def _exercise_grid(self, root, seed):
        www = importlib.import_module("facade_change.agentic.2026-11-15_www")
        plan = importlib.import_module("facade_change.agentic.2026-12-18_www_intervention_plan")
        question, package, pixels, other = _grid_fixture(root, seed)
        config = www.load_config(root / "settings.json")
        corpus = root / "archive/corpus.json"
        build = partial(archive.index_archive, synthetic=True, pool_factory=_GridPool)

        def load(name, settings=config):
            return archive.ArchiveSearch(root / name / "index.json", settings, Fingerprints(), synthetic=True)

        def index(name, data, grid=(2, 2), settings=config):
            source = root / (name + ".json")
            write_json(source, data)
            return build(source, settings, root / name, image_grid=grid)

        started = time.monotonic()
        control = build(corpus, {**config, "cache_root": str(root / "control-cache")}, root / "v1")
        control["wall_seconds"] = time.monotonic() - started
        control["index_bytes"] = (root / "v1/index.json").stat().st_size
        original = load("v1")
        v1_calls = read_json(root / "v1/calls.json")
        plan.check_index(original, read_json(root / "v1/index.json"), v1_calls)
        self.assertEqual(len(v1_calls), 8)
        control["pool_requests"] = len(v1_calls)
        control["cache_hits"] = sum(c["response"]["cache_hit"] for c in v1_calls)
        control["worker_requests"] = sum(len(c["response"]["usage"].get("attempts", [])) for c in v1_calls)
        control["visual_vectors"] = sum("image_paths" in c["request"] for c in v1_calls)
        control["text_vectors"] = len(v1_calls) - control["visual_vectors"]
        with self.assertRaisesRegex(ValueError, "image-grid"):
            original.search_local(question, "red", None, None, 2)

        output = io.StringIO()
        started = time.monotonic()
        with patch.object(archive, "index_archive", build), contextlib.redirect_stdout(output):
            self.assertEqual(www.main(["archive-index", "--corpus", str(corpus),
                                       "--config", str(root / "settings.json"), "--image-grid", "2", "2",
                                       "--out", str(root / "grid"), "--quiet"]), 0)
        summary = json.loads(output.getvalue())
        summary["wall_seconds"] = time.monotonic() - started
        raw = read_json(root / "grid/index.json")
        calls = read_json(root / "grid/calls.json")
        self.assertEqual((raw["schema_version"], raw["image_grid"]), (2, [2, 2]))
        for version in (1, 3):
            invalid = root / f"version-{version}.json"
            write_json(invalid, {**raw, "schema_version": version})
            with self.assertRaisesRegex(ValueError, "v1 archive|Unsupported"):
                archive.ArchiveSearch(invalid, config, Fingerprints(), synthetic=True)
        self.assertEqual([summary[k] for k in ("image_links", "unique_photos", "duplicate_links",
                                               "regions", "text_vectors", "visual_vectors",
                                               "worker_requests", "cache_hits")], [4, 2, 2, 8, 4, 10, 12, 2])
        self.assertEqual(len(raw["resource_contracts"]), len(calls))
        self.assertEqual(summary["worker_requests"],
                         sum(len(c["response"]["usage"].get("attempts", [])) for c in calls))
        with patch.object(models, "_timed_sha256", wraps=models._timed_sha256) as reads:
            search = load("grid")
            self.assertEqual(reads.call_count, 1)
        with self.assertRaisesRegex(ValueError, "unverified_www_archive_index"):
            plan.recorded(root / "grid/index.json", Fingerprints(), "www_archive_index")
        with self.assertRaisesRegex(ValueError, "incomplete_embedding_history"):
            plan.check_index(search, raw, calls)

        links = {(e["evidence_id"], e["asset_index"]): e for e in raw["entries"] if e["modality"] == "image"}
        page = links["m-pages", 1]
        self.assertEqual(page["call_index"], links["z-copy", 0]["call_index"])
        self.assertEqual(links["m-pages", 0]["call_index"], links["a-cover", 0]["call_index"])
        self.assertNotEqual(search.records["m-pages"]["assets"][0]["sha256"],
                            search.records["a-cover"]["assets"][0]["sha256"])
        full = calls[page["call_index"]]["request"]
        self.assertEqual(set(full), {"op", "image_paths"})
        np.testing.assert_array_equal(np.asarray(Image.open(full["image_paths"][0])), pixels)
        cells = [r for r in raw["regions"] if r["rgb_sha256"] == page["rgb_sha256"]]
        self.assertEqual([r["bbox_xyxy"] for r in cells],
                         [[0, 0, 3, 2], [3, 0, 7, 2], [0, 2, 3, 5], [3, 2, 7, 5]])
        coverage = np.zeros((5, 7), dtype=int)
        areas = []
        for cell in cells:
            request = calls[cell["call_index"]]["request"]
            x, y, right, bottom = cell["bbox_xyxy"]
            coverage[y:bottom, x:right] += 1
            crop = np.asarray(Image.open(request["image_paths"][0]))
            np.testing.assert_array_equal(crop, pixels[y:bottom, x:right])
            areas.append(crop.shape[0] * crop.shape[1])
        self.assertEqual(areas, [6, 8, 9, 12])
        np.testing.assert_array_equal(coverage, np.ones((5, 7)))

        costs = {}
        with _GridPool(config["models"], root / "queries") as pool:
            def query(name, method, image=None, exposed=()):
                start = time.monotonic()
                result = method(question, "red", image, pool, 2, exposed)
                costs[name] = {"elapsed_seconds": time.monotonic() - start,
                               "requests": len(result["calls"]),
                               "cache_hits": sum(c["response"]["cache_hit"] for c in result["calls"])}
                write_json(root / (name + ".json"), result)
                return result

            before, after = query("before", original.search), query("after", search.search)
            for field in ("matches", "ranking", "excluded", "ranking_policy"):
                self.assertEqual(before[field], after[field])
            self.assertEqual([r["evidence_id"] for r in after["ranking"]],
                             ["a-cover", "m-pages", "z-copy", "p-doc"])
            self.assertAlmostEqual(after["ranking"][0]["score"], 120 / np.hypot(120, 100))
            self.assertEqual(query("both-v1", original.search, root / "cover.png", ["a-cover"])["ranking"],
                             query("both-grid", search.search, root / "cover.png", ["a-cover"])["ranking"])
            local = query("local", search.search_local)["matches"]
            self.assertEqual([(m["rank"], m["evidence_id"], m["asset_index"], m["cell"]) for m in local],
                             [(1, "m-pages", 1, [1, 1]), (2, "a-cover", 0, [0, 0])])
            self.assertEqual(local[0]["bbox_xyxy"], [3, 2, 7, 5])
            self.assertEqual(local[0]["asset"]["page_index"], 2)
            self.assertEqual(local[0]["parent_evidence_id"], "p-doc")
            self.assertAlmostEqual(local[0]["score"], 240 / 260)
            self.assertGreater(local[0]["score"], after["ranking"][0]["score"])
            reordered = {**package, "records": list(reversed(package["records"]))}
            index("reordered", reordered)
            # Import canonicalizes paths. Compare results for the same original files.
            index("ordered", package)
            self.assertEqual(query("ordered-query", load("ordered").search_local)["matches"],
                             query("reordered-query", load("reordered").search_local)["matches"])
            reasons = self._grid_permissions(package, question, other, index, load, pool)
            failures = self._grid_failures(root, config, package, raw, cells, index, load)
            failures["queries"] = self._grid_query_failures(search, question, pool)
            rebuilt = build(corpus, config, root / "rebuild", image_grid=[2, 2])
            self.assertEqual((rebuilt["worker_requests"], rebuilt["cache_hits"]), (0, 14))
            self.assertEqual(sha256(root / "grid/index.json"), sha256(root / "rebuild/index.json"))
            self.assertEqual(query("recovered", load("rebuild").search_local)["matches"], local)
            self.assertEqual(query("reloaded", load("grid").search)["ranking"], before["ranking"])
        return {"status": "completed", "control": control, "grid": summary, "areas": areas,
                "query_costs": costs, "before": before["ranking"], "after": after["ranking"],
                "local": local, "exclusions": reasons, "failures": failures, "rebuild": rebuilt,
                "seed": seed, "models_executed": False}

    def _grid_permissions(self, package, question, other, index, load, pool):
        copy_row, pages, cover, document = package["records"]
        unknown = {"start": None, "end": None, "precision": "unknown", "basis": None}
        date = copy_row["observation_date"]
        # The first link owns the embedding request, but cannot supply the winning metadata.
        denied = {**pages, "evidence_id": "00-denied", "title": "Forbidden title",
                  "assets": [{**pages["assets"][1], "page_index": 99}],
                  "observation_date": {**date, "start": "2008", "end": "2008"},
                  "rights": {"statement": "restricted", "url": None}}
        high = {**copy_row, "assets": [other]}
        repeated = {**pages, "assets": [*pages["assets"], {**pages["assets"][1], "page_index": 3}]}
        package = {**package, "records": [copy_row, repeated, cover, document, denied,
                   {**high, "evidence_id": "other", "building_id": "b2"},
                   {**high, "evidence_id": "view", "view_id": "different"},
                   {**high, "evidence_id": "blank", "view_id": None},
                   {**high, "evidence_id": "unverified", "identity_status": "probable"},
                   {**high, "evidence_id": "unknown", "observation_date": unknown},
                   {**high, "evidence_id": "past", "observation_date": {**date, "start": "1900", "end": "1900"}},
                   {**high, "evidence_id": "blocked", "assets": [], "access_status": "blocked"},
                   {**high, "evidence_id": "excluded"}]}
        self.assertEqual(index("policy", package)["unique_photos"], 3)
        search = load("policy")
        temporal = {**question, "task": "temporal_change", "task_dates": ["2008", "2010"]}
        result = search.search_local(temporal, "red", None, pool, 2, exposed=["excluded"])
        first, second = result["matches"]
        self.assertEqual([first["evidence_id"], second["evidence_id"]], ["m-pages", "a-cover"])
        for field in ("title", "observation_date", "rights", "available_at", "availability_basis"):
            self.assertEqual(first[field], pages[field])
        self.assertEqual(first["asset"], pages["assets"][1])
        self.assertEqual(first["asset_index"], 1)
        self.assertEqual(first["record_sha256"], digest(repeated))
        self.assertNotIn("Forbidden title", json.dumps(result))
        reasons = {r["evidence_id"]: r["reason"] for r in result["excluded"]}
        self.assertEqual(reasons, {
            "00-denied": "Missing or restricted source rights", "blocked": "access_blocked",
            "other": "different_building_or_view", "view": "different_building_or_view",
            "blank": "missing_view", "past": "outside_observation_window", "p-doc": "access_metadata_only",
            "unknown": "unknown_observation_date", "excluded": "explicit_exclusion",
            "unverified": "identity_not_verified; not corroboration"})
        free = search.search_local(question, "red", None, pool, 1, exposed=["excluded", "past"])
        self.assertEqual(free["matches"][0]["observation_date"], unknown)
        self.assertGreater(free["matches"][0]["score"], first["score"])
        for text, reason in (("Do not search the archive", "archive_prohibited"),
                             ("Without photos", "photos_prohibited"),
                             ("Find the document", "document_passage_required")):
            empty = search.search_local({**question, "question": text}, "red", None, None, 1)
            self.assertEqual((empty["matches"], empty["calls"]), ([], []))
            self.assertIn({"evidence_id": "m-pages", "reason": reason}, empty["excluded"])
        with self.assertRaisesRegex(ValueError, "retrospective"):
            search.search_local({**question, "knowledge_cutoff": "2010"}, "red", None, None, 1)
        return reasons

    def _grid_query_failures(self, search, question, pool):
        reply = pool.call("jina", {"op": "embed", "texts": ["red"], "task": "retrieval.query"})
        failures = []
        for change, reason in [
            ({"vectors": [[1., 0., 0.]]}, "dimensions"),
            ({"vectors": [[0., 0.]]}, "zero vector"),
            ({"vectors": [[float("nan"), 0.]]}, "finite"),
            ({"space": {**reply["space"], "revision": "other"}}, "same verified Jina space"),
            ({"provenance": {"resources": []}}, "resources differ"),
        ]:
            with patch.object(pool, "call", return_value={**reply, **change}):
                for method in (search.search, search.search_local):
                    with self.assertRaisesRegex(ValueError, reason) as error:
                        method(question, "red", None, pool, 1)
                failures.append(str(error.exception))
        return failures

    def _grid_failures(self, root, config, package, raw, cells, index, load):
        failures = {}
        for name, field, value, reason in (
            ("bounds", "bbox_xyxy", [0, 0, 2, 2], "geometry"),
            ("vector", "vector", [1., 0.], "vector differs"),
            ("dimension", "vector", [1., 0., 0.], "vector differs"),
        ):
            folder = root / name
            shutil.copytree(root / "grid", folder)
            damaged = copy.deepcopy(raw)
            damaged["regions"][raw["regions"].index(cells[0])][field] = value
            write_json(folder / "index.json", damaged)
            # Even updating the candidate file hash cannot change the independent call log.
            run = read_json(folder / "run.json")
            run["artifact_sha256"]["index.json"] = sha256(folder / "index.json")
            write_json(folder / "run.json", run)
            with self.assertRaisesRegex(ValueError, reason) as error:
                load(name)
            failures[name] = str(error.exception)

        tampered = root / "tampered-call"
        shutil.copytree(root / "grid", tampered)
        calls = read_json(tampered / "calls.json")
        calls[0]["response"]["vectors"] = [[1., 0.]]
        write_json(tampered / "calls.json", calls)
        with self.assertRaisesRegex(ValueError, "Hash mismatch") as error:
            load("tampered-call")
        failures["calls"] = str(error.exception)

        row = package["records"][0]
        single = {**package, "records": [row]}
        for name, grid, reason in (("empty", [6, 2], "empty cell"), ("wide", [2, 8], "empty cell"),
                                   ("zero", [0, 1], "positive"), ("negative", [1, -1], "positive"),
                                   ("future", [2, 2], "never backdate")):
            data = single if name != "future" else {**single, "records": [{**row, "available_at": "2027"}]}
            with self.assertRaisesRegex(ValueError, reason):
                index(name, data, grid)
            run = read_json(root / name / "run.json")
            self.assertEqual(run["status"], "failed")
            failures[name] = run["error"]

        class WrongDimension(_GridPool):
            def request(self, request, deadline):
                reply = super().request(request, deadline)
                del reply["space"]["dimensions"]
                if "geometry" in request:
                    reply["vectors"][0].append(0.)
                return reply

        failed = root / "wrong-dimension"
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            archive.index_archive(root / "archive/corpus.json", {**config, "cache_root": None}, failed,
                                  image_grid=[2, 2], synthetic=True, pool_factory=WrongDimension)
        run = read_json(failed / "run.json")
        self.assertEqual(run["status"], "failed")
        self.assertEqual(len(read_json(failed / "calls.json")), 3)
        failures["worker"] = run["error"]

        # Isolate all destructive probes from both control indexes, inputs and cache.
        private = root / "probe"
        private.mkdir()
        resource = private / "fixture.bin"
        resource.write_bytes(b"synthetic-resource-A")
        settings = {**config, "cache_root": str(private / "cache"),
                    "models": {"jina": {"device": "cpu", "source_root": str(private)}}}
        parent = private / "parent.png"
        shutil.copyfile(root / "strong.png", parent)
        record = {**row, "assets": [{**row["assets"][0], "path": "probe/parent.png"}]}
        data = {**single, "records": [record]}
        first = index("single", data, settings=settings)
        self.assertEqual([first[k] for k in ("unique_photos", "regions", "visual_vectors", "text_vectors",
                                             "worker_requests")], [1, 4, 5, 1, 6])
        self.assertEqual(index("same", data, settings=settings)["cache_hits"], 6)
        # 1x4 and 1x5 share an identical first slice. Geometry must still isolate the calls.
        self.assertEqual(index("four", data, (1, 4), settings)["worker_requests"], 4)
        self.assertEqual(index("five", data, (1, 5), settings)["worker_requests"], 5)
        loaded = load("single", settings)
        with self.assertRaises(FileExistsError):
            archive.index_archive(root / "single.json", settings, root / "single", image_grid=[2, 2],
                                  synthetic=True, pool_factory=_GridPool)
        rgb = np.asarray(Image.open(parent)).copy()
        rgb[0, 0, 0] += 1
        Image.fromarray(rgb).save(parent)
        with self.assertRaisesRegex(ValueError, "Input changed"):
            loaded.search_local({}, "red", None, None, 2)
        with self.assertRaisesRegex(ValueError, "Hash mismatch") as error:
            load("single", settings)
        failures["parent"] = str(error.exception)
        record["assets"][0]["sha256"] = sha256(parent)
        changed = index("different-content", data, settings=settings)
        self.assertEqual((changed["worker_requests"], changed["cache_hits"]), (5, 1))
        resource.write_bytes(b"synthetic-resource-B")
        with self.assertRaisesRegex(ValueError, "resources are missing or changed") as error:
            load("different-content", settings)
        failures["resource"] = str(error.exception)
        self.assertEqual(index("different-model", data, settings=settings)["worker_requests"], 6)
        load("different-model", settings)
        crop = read_json(root / "different-model/calls.json")[2]["request"]["image_paths"][0]
        Image.fromarray(np.zeros((2, 3, 3), np.uint8)).save(crop)
        with self.assertRaisesRegex(ValueError, "native RGB slice") as error:
            load("different-model", settings)
        failures["crop"] = str(error.exception)
        return failures

    def resource_index(self):
        weights, tokenizer = self.root / "weights.bin", self.root / "tokenizer.json"
        weights.write_bytes(b"synthetic-weights-A")
        tokenizer.write_bytes(b"synthetic-tokenizer")
        alias = self.root / "weights-alias.bin"
        alias.symlink_to(weights)
        value = read_json(self.index)
        value["entries"] = [copy.deepcopy(value["entries"][i % len(value["entries"])]) for i in range(77)]
        value["resource_contracts"] = [[{"path": str(weights if i % 2 else alias), "sha256": sha256(weights)},
                                       {"path": str(tokenizer), "sha256": sha256(tokenizer)}] for i in range(77)]
        write_json(self.index, value)
        return value, weights, tokenizer

    def test_archive_load_hashes_repeated_resolved_resources_once_per_load(self):
        original, weights, tokenizer = self.resource_index()
        index_sha = sha256(self.index)
        with patch.object(models, "_timed_sha256", wraps=models._timed_sha256) as reads:
            search = archive.ArchiveSearch(self.index, self.config, Fingerprints(), synthetic=True)
            self.assertCountEqual([Path(call.args[0]) for call in reads.call_args_list], [weights, tokenizer])
            self.assertEqual(search.index["resource_contracts"], original["resource_contracts"])
            self.assertEqual(len(search.index["entries"]), 77)
            archive.ArchiveSearch(self.index, self.config, Fingerprints(), synthetic=True)
            self.assertEqual(reads.call_count, 4)  # No approval survives into the next load.
        self.assertEqual(sha256(self.index), index_sha)

    def test_archive_load_rejects_conflicting_hashes_for_symlink_alias(self):
        value, weights, _ = self.resource_index()
        value["resource_contracts"][-1][0]["sha256"] = "0" * 64
        write_json(self.index, value)
        with patch.object(models, "_timed_sha256", wraps=models._timed_sha256) as reads:
            with self.assertRaisesRegex(ValueError, "Conflicting Jina resource hashes") as error:
                archive.ArchiveSearch(self.index, self.config, Fingerprints(), synthetic=True)
            self.assertIn(str(weights), str(error.exception))
            reads.assert_not_called()

    def test_archive_load_rejects_modified_or_missing_repeated_resource(self):
        _, weights, _ = self.resource_index()
        archive.ArchiveSearch(self.index, self.config, Fingerprints(), synthetic=True)
        weights.write_bytes(b"synthetic-weights-B")  # Same size, different actual bytes.
        with self.assertRaisesRegex(ValueError, "resources are missing or changed"):
            archive.ArchiveSearch(self.index, self.config, Fingerprints(), synthetic=True)
        weights.unlink()
        with self.assertRaisesRegex(ValueError, "resources are missing or changed"):
            archive.ArchiveSearch(self.index, self.config, Fingerprints(), synthetic=True)

    def test_archive_dedup_preserves_required_resources_for_each_real_embedding(self):
        value, _, _ = self.resource_index()
        value["synthetic_fixture"] = False
        value["resource_contracts"][-1] = []
        write_json(self.index, value)
        with self.assertRaisesRegex(ValueError, "real Jina index requires recorded model resources"):
            archive.ArchiveSearch(self.index, self.config, Fingerprints())

    def test_no_backdating_and_month_precision(self):
        value = read_json(self.package)
        row = value["records"][0]
        row.update(availability_basis="collection_time", available_at="2010")
        with self.assertRaisesRegex(ValueError, "never backdate"):
            archive.validate_package(value, self.package.parent, Fingerprints())
        row.update(availability_basis="documented_publication", collected_at="2026-11-16T10:00:00+03:00")
        with self.assertRaisesRegex(ValueError, "new consistent"):
            archive.validate_package(value, self.package.parent, Fingerprints())
        self.assertLess(archive._date("2010-02", "month"), archive._date("2010-03", "month"))

    def test_runtime_failure_is_error_without_answer_retry(self):
        class BrokenJina(demo.SyntheticPool):
            def call(self, role, payload):
                return {"status": "error", "error": "fixture GPU unavailable", "usage": {}} if role == "jina" else super().call(role, payload)
        self.run_fixture(pool_factory=BrokenJina)
        rows = read_json(self.root / "run/results.json")["results"]
        affected = next(r for r in rows if r["task"] == "temporal_change" and r["condition"] == "bounded_agentic_retrieval")
        self.assertEqual(affected["status"], "error")
        self.assertIn("fixture GPU unavailable", affected["error"])
        self.assertEqual(affected["costs"]["qwen_requests"], 1)

    def test_model_cannot_exceed_two_adaptive_rounds(self):
        class RepeatedSearch(demo.SyntheticPool):
            def call(self, role, payload):
                result = super().call(role, payload)
                if role == "qwen":
                    result["text"] = json.dumps({"type": "retrieve", "query": "Synthetic question-specific query", "observation_id": None})
                return result
        self.run_fixture(pool_factory=RepeatedSearch, conditions=("bounded_agentic_retrieval",))
        rows = read_json(self.root / "run/results.json")["results"]
        self.assertTrue(all(r["costs"]["retrieval_rounds"] == 2 for r in rows))
        self.assertTrue(all(r["status"] == "error" and "round budget exhausted" in r["error"] for r in rows))
        self.assertTrue(all(r["costs"]["qwen_requests"] == 4 for r in rows))

    def test_retrieval_does_not_grant_extra_model_or_token_budget(self):
        for budget, limit, error in (("max_model_calls", 1, "model request budget"),
                                     ("max_total_output_tokens", 60, "token/image budget")):
            with self.subTest(budget=budget):
                config = copy.deepcopy(self.config)
                config["budgets"][budget] = limit
                runner.run(self.questions, config, self.root / budget, archive_index=self.index,
                    pool_factory=demo.SyntheticPool, synthetic=True, conditions=(runner.CONDITIONS[2],))
                rows = read_json(self.root / budget / "results.json")["results"]
                self.assertTrue(all(r["status"] == "error" and error in r["error"] for r in rows))
                self.assertTrue(all(r["costs"]["retrieval_rounds"] == 1 and r["costs"]["qwen_requests"] == 1 for r in rows))

    def test_invalid_citations_and_json_keep_bounded_errors(self):
        class Invalid(demo.SyntheticPool):
            def call(self, role, payload):
                result = super().call(role, payload)
                if role == "qwen":
                    result["text"] = '{"type":"final","answer_text":"truncated'
                    result["generation"]["reached_max_new_tokens"] = True
                return result
        summary = self.run_fixture(pool_factory=Invalid)
        self.assertEqual(summary["outcome_counts"]["error"], 9)
        rows = read_json(self.root / "run/results.json")["results"]
        self.assertTrue(all(r["costs"]["qwen_requests"] == 2 for r in rows))
        self.assertTrue(all("Unterminated string" in r["error"] for r in rows))
        event_text = (self.root / "run/events.jsonl").read_text()
        self.assertIn('"reached_max_new_tokens": true', event_text)

    def test_support_and_coordinate_owner_are_strict(self):
        question = read_json(self.questions)["questions"][1]
        folder = self.root / "prepared"
        folder.mkdir()
        prepared, evidence, common, support = runner._prepare(question, folder, Fingerprints(), runner.PROTOCOL)
        ids = list(evidence)
        answer = {"type": "final", "decision": "change", "answer_text": "Fixture", "citations": ids, "observation_ids": ids,
            "date_interval": {"start": "2009", "end": "2015", "precision": "interval", "uncertain": True}, "limitations": [],
            "boxes": [{"evidence_id": ids[-1], "coordinate_system": "region_crop_pixels", "bbox_xyxy": [3, 1, 6, 4]}]}
        self.assertEqual(runner.validate_answer(answer, question, evidence, prepared, common, support, runner.PROTOCOL)["status"], "completed")
        common[2, 3] = False
        with self.assertRaisesRegex(ValueError, "full saved geometric support"):
            runner.validate_answer(answer, question, evidence, prepared, common, support, runner.PROTOCOL)
        common[:] = True
        answer["boxes"][0]["observation_id"] = "wrong-owner"
        with self.assertRaisesRegex(ValueError, "owner"):
            runner.validate_answer(answer, question, evidence, prepared, common, support, runner.PROTOCOL)
        answer["boxes"] = []
        answer["citations"] = ["not-exposed"]
        with self.assertRaisesRegex(ValueError, "actually exposed"):
            runner.validate_answer(answer, question, evidence, prepared, common, support, runner.PROTOCOL)

    def test_box_shape_is_checked_against_its_photo_without_rescaling(self):
        question = read_json(self.questions)["questions"][1]
        folder = self.root / "prepared"
        folder.mkdir()
        prepared, evidence, common, support = runner._prepare(question, folder, Fingerprints(), runner.PROTOCOL)
        local_ids = list(evidence)
        search = archive.ArchiveSearch(self.index, self.config, Fingerprints(), synthetic=True)
        archive_id = next(iter(search.records))
        record, _ = runner._expose_archive(search, {"evidence_id": archive_id}, 1)
        evidence[archive_id] = record
        for identifier, coordinate, shape in (
            (local_ids[-1], "region_crop_pixels", question["frame"]["shape"]),
            (archive_id, "observation_native", record["shape"]),
        ):
            with self.subTest(coordinate=coordinate):
                answer = {"type": "final", "decision": "change", "answer_text": "Synthetic change.",
                    "citations": local_ids + [archive_id], "observation_ids": local_ids,
                    "date_interval": {"start": "2009", "end": "2015", "precision": "interval", "uncertain": True},
                    "limitations": [], "boxes": [{"evidence_id": identifier, "coordinate_system": coordinate,
                                                  "bbox_xyxy": [3, 1, 6, 4], "shape": list(shape)}]}
                original = copy.deepcopy(answer)
                result = runner.validate_answer(answer, question, evidence, prepared, common, support, runner.PROTOCOL)
                self.assertEqual(result["boxes"][0]["shape"], shape)
                self.assertEqual(result["boxes"][0]["bbox_xyxy"], [3, 1, 6, 4])
                self.assertEqual(answer, original)
                for invalid in (None, [shape[0], shape[1] + 1], [float(shape[0]), shape[1]],
                                [True, shape[1]], [shape[0]], {"height": shape[0], "width": shape[1]}):
                    with self.subTest(shape=invalid), self.assertRaisesRegex(ValueError, "shape must match"):
                        answer["boxes"][0]["shape"] = invalid
                        runner.validate_answer(answer, question, evidence, prepared, common, support, runner.PROTOCOL)
                answer["boxes"][0]["shape"] = list(shape)
                answer["boxes"][0]["bbox_xyxy"] = [3, 1, shape[1] + 1, 4]
                with self.assertRaises(ValueError):
                    runner.validate_answer(answer, question, evidence, prepared, common, support, runner.PROTOCOL)
                answer["boxes"][0]["bbox_xyxy"] = [3, 1, 6, 4]
                answer["boxes"][0]["observation_id"] = "wrong-owner"
                with self.assertRaisesRegex(ValueError, "owner"):
                    runner.validate_answer(answer, question, evidence, prepared, common, support, runner.PROTOCOL)
                del answer["boxes"][0]["observation_id"]
                answer["boxes"][0]["invented_label"] = "not a supported field"
                with self.assertRaisesRegex(ValueError, "Unexpected localization fields:.*invented_label"):
                    runner.validate_answer(answer, question, evidence, prepared, common, support, runner.PROTOCOL)

    def test_final_boxes_with_shape_survive_all_conditions_without_retry(self):
        public = read_json(self.questions)
        question = public["questions"][1]
        write_json(self.questions, {**public, "questions": [question]})

        class ShapePool(demo.SyntheticPool):
            def call(self, role, payload):
                response = super().call(role, payload)
                if role == "qwen":
                    value = json.loads(response["text"])
                    for box in value.get("boxes", []):
                        box["shape"] = question["frame"]["shape"]
                    response["text"] = json.dumps(value)
                return response

        summary = self.run_fixture(pool_factory=ShapePool)
        self.assertEqual(summary["outcome_counts"], {"completed": 3, "abstained": 0, "error": 0})
        rows = read_json(self.root / "run/results.json")["results"]
        for row, calls in zip(rows, (1, 1, 3)):
            self.assertEqual(row["costs"]["qwen_requests"], calls)
            self.assertEqual(row["answer"]["boxes"][0]["shape"], question["frame"]["shape"])
            self.assertEqual(row["answer"]["boxes"][0]["bbox_xyxy"], [3, 1, 6, 4])
            folder = self.root / "run/questions" / question["question_id"] / row["condition"]
            self.assertEqual(read_json(folder / "final_raw.json")["boxes"][0]["shape"], question["frame"]["shape"])
            self.assertTrue(all(read_json(p)["validation_error"] is None for p in folder.glob("reply-*.json")))

    def test_empty_archive_is_explicit_plumbing(self):
        with self.assertRaisesRegex(ValueError, "explicit plumbing"):
            runner.run(self.questions, self.config, self.root / "empty", pool_factory=demo.SyntheticPool, synthetic=True)
        result = runner.run(self.questions, self.config, self.root / "empty", allow_empty_archive=True,
                            pool_factory=demo.SyntheticPool, synthetic=True)
        self.assertEqual(result["comparison_scope"], "plumbing_no_archive")

    def test_required_dates_are_not_silently_dropped(self):
        question = read_json(self.questions)["questions"][0]
        with self.assertRaisesRegex(ValueError, "no silent temporal truncation"):
            runner._prepare(question, self.root, Fingerprints(), {**runner.PROTOCOL, "max_local_images": 1})

    def test_condition_major_keeps_all_a_then_c_and_checkpoints_before_b(self):
        order = ("photos_only", "bounded_agentic_retrieval", "fixed_retrieval")
        original = runner._condition

        def interrupt_before_b(question, condition, *args, **kwargs):
            if condition == "fixed_retrieval":
                raise KeyboardInterrupt("synthetic interruption before B")
            return original(question, condition, *args, **kwargs)

        with patch.object(runner, "_condition", side_effect=interrupt_before_b), self.assertRaises(KeyboardInterrupt):
            self.run_fixture("partial", conditions=order, condition_major=True)
        partial = self.root / "partial"
        rows = read_json(partial / "results.json")["results"]
        self.assertEqual([r["condition"] for r in rows], [order[0]] * 3 + [order[1]] * 3)
        self.assertEqual(read_json(partial / "run.json")["status"], "interrupted")
        self.assertEqual(read_json(partial / "contract.json")["execution_order"], "conditions_first")
        self.run_fixture("resumed-phases", conditions=order, condition_major=True, resume_from=partial)
        resumed = read_json(self.root / "resumed-phases/results.json")["results"]
        self.assertEqual([r["condition"] for r in resumed], [c for c in order for _ in range(3)])
        self.assertTrue(all(r["costs"]["model_calls"] == 0 for r in resumed[:6]))
        with self.assertRaisesRegex(ValueError, "Resume .*changed"):
            self.run_fixture("different-order", conditions=order, resume_from=partial)


class GridComparisonTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.grid = importlib.import_module("facade_change.agentic.2026-12-25_www_grid")
        for guard in (patch("socket.socket.connect"), patch("socket.create_connection"),
                      patch("socket.getaddrinfo"), patch.object(models, "_Worker")):
            blocked = guard.start()
            blocked.side_effect = AssertionError("live worker or network")
            self.addCleanup(guard.stop)
            self.addCleanup(blocked.assert_not_called)

    def revise(self, spec, name, **updates):
        path = self.root / (name + ".json")
        write_json(path, {**read_json(spec), **updates})
        write_json(path.with_suffix(".approval.json"), {
            "spec_sha256": sha256(path), "status": "approved", "reviewer": "procedural-fixture"})
        return path

    def execute(self, spec, name, pool=grid_fixture.ScriptedPool):
        base = self.root / name
        guard = AssertionError("offline stage called a worker")
        with patch.object(models.ModelPool, "call", side_effect=guard):
            summary = self.grid.prepare(spec, base / "plan", synthetic=True)
        self.assertEqual((summary["model_calls"], summary["trajectories"]), (0, 13))
        link = self.grid.plan.reference(base / "plan/run.json")
        self.grid.execute(link, base / "execution", pool)
        with patch.object(models.ModelPool, "call", side_effect=guard):
            self.grid.readback(self.grid.plan.reference(base / "execution/run.json"), base / "report",
                               expected_plan=link["sha256"])
        return self.rows(base)

    @staticmethod
    def rows(base):
        rows = read_json(base / "report/results.private.json")
        return {(r["snapshot"], r["condition"]): r for r in rows}

    def test_equal_budgets_and_oracle(self):
        www = importlib.import_module("facade_change.agentic.2026-11-15_www")
        for m in (1, 2):
            base = self.root / f"m{m}"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(www.main(["grid-compare", "--synthetic", "--shortlist", str(m),
                                           "--out", str(base), "--quiet"]), 0)
            rows = self.rows(base)
            self.assertEqual(len(rows), 13)
            summary = read_json(base / "report/summary.json")
            for name in self.grid.SNAPSHOTS:
                group = [r for (snapshot, _), r in rows.items() if snapshot == name]
                self.assertEqual(len({r["public_sha256"] for r in group}), 1)
                if name == "full_removal":
                    self.assertTrue(all(not r["archive_present"] and not r["eligible"]
                                        and r["photo_hit"] == "no" and r["useful_region_hit"] == "no"
                                        and r["abstained"] and r["structured_correct"] for r in group))
                    for route in self.grid.ROUTES:
                        counts = summary["conditions"][name]["routes"][route]["photo_recall"]
                        self.assertEqual((counts["hits"], counts["denominator"]), (0, 0))
            self.assertFalse(rows["intact", "adaptive_f"]["searched"])
            f = rows["local_removal", "adaptive_f"]
            self.assertEqual([s["action"] for s in f["trace"]["actions"]],
                             ["search_archive", "open_source", "abstain"])
            self.assertEqual(f["costs"]["repeated_images"], 2)
            self.assertEqual(f["costs"]["charged"]["budget_images"], 4)
            self.assertEqual(f["costs"]["charged"]["budget_requests"], 4)
            expected = {"global": 0, "direct_local": 1, "hierarchical": int(m == 2)}
            for route, hits in expected.items():
                group = summary["conditions"]["local_removal"]["routes"][route]
                for measure in ("photo_recall", "region_recall"):
                    value = group[measure]
                    counts = value["hits"], value["denominator"], value["unknown"]
                    self.assertEqual(counts, (hits, 1, 0))
            visual = [rows["local_removal", route] for route in expected]
            self.assertEqual(len({r["calls"][0]["semantic_request_sha256"] for r in visual}), 1)
            whole, local, hierarchy = visual
            ranks = whole["photo_rank"], local["photo_rank"], local["useful_rank"]
            self.assertEqual(ranks, (2, 1, 1))
            self.assertEqual((whole["trace"]["whole_scored"], local["trace"]["cells_scored"]), (2, 8))
            best = local["trace"]["selected"][0]
            self.assertEqual((best["evidence_id"], best["asset_index"], best["asset"]["page_index"],
                              best["bbox_xyxy"]), ("m-pages", 1, 2, [3, 2, 7, 5]))
            self.assertEqual(best["asset"]["sha256"], sha256(base / "inputs/strong.png"))
            self.assertEqual(local["calls"][-1]["delivery"][-1]["sha256"], best["image_sha256"])
            self.assertIn({"evidence_id": "00-denied", "reason": "Missing or restricted source rights"},
                          local["trace"]["excluded"])
            self.assertEqual((local["photo_delivered"], local["detail_delivered"]), ("yes", "yes"))
            self.assertEqual(local["semantic_support"], "unreviewed")
            trace = hierarchy["trace"]
            self.assertEqual((trace["shortlist_size"], trace["cells_scored"]), (m, m * 4))
            self.assertEqual({h["rgb_sha256"] for h in trace["cells"]}, set(trace["shortlist"]))
            self.assertEqual(best["rgb_sha256"] in trace["shortlist"], m == 2)
            self.assertEqual(hierarchy["first_stage_loss"], m == 1)
            self.assertEqual(hierarchy["first_gap"], "shortlist" if m == 1 else None)
            self.assertEqual(len({h["rgb_sha256"] for h in trace["whole"]}), 2)
            oracle = rows["local_removal", "oracle"]
            self.assertEqual((oracle["photo_hit"], oracle["detail_delivered"], oracle["searched"]),
                             ("not_applicable", "yes", False))
            self.assertEqual(oracle["costs"]["roles"]["jina"]["requests"], 0)
            self.assertNotIn("oracle", summary["conditions"]["local_removal"]["routes"])
            path = base / "execution/0001"
            request = read_json(next((path / "oracle/calls").glob("*-qwen.json")))["request"]
            ordinary = read_json(next((path / "direct_local/calls").glob("*-qwen.json")))["request"]
            self.assertEqual(request["messages"][2], ordinary["messages"][2])
            for marker in ("oracle", "useful", "assessment", "present_by", "target", "answer_key",
                           "equivalent_observation_ids", "Restricted alias", "loc-09"):
                self.assertNotIn(marker, json.dumps(request, ensure_ascii=False))
            self.assertEqual(request["messages"][2]["content"][1]["evidence_id"], "m-pages")
            removed = read_json(base / "inputs/reduced/corpus.json")
            kept = {r["evidence_id"]: r for r in removed["records"]}
            self.assertEqual(set(kept), {"a-cover", "m-pages", "p-doc"})
            self.assertEqual([a["page_index"] for a in kept["m-pages"]["assets"]], [1])
            for artifact in ("index.json", "calls.json"):
                saved = (base / "inputs/g1-reduced" / artifact).read_text()
                for marker in ("cobalt-7615", "z-copy", best["rgb_sha256"], best["image_sha256"]):
                    self.assertNotIn(marker, saved)

    def copy_case(self, spec):
        case, = read_json(spec)["cases"]
        case["target"].update(evidence_id="z-copy", asset_index=0,
                              sha256=sha256(spec.parent / "copy.png"))
        return case

    def custom_copy(self, name, *, reencode=False, **updates):
        """Construct a fresh source package before either of the G1 indexes is built."""
        original = archive.import_archive

        def build(path, out):
            package = read_json(path)
            row = next(r for r in package["records"] if r["evidence_id"] == "z-copy")
            row.update(updates)
            if reencode:
                copy_path = path.with_name("reviewed-copy.png")
                with Image.open(path.with_name("copy.png")) as photo:
                    photo.save(copy_path, compress_level=0)
                row["assets"][0].update(path=copy_path.name, sha256=sha256(copy_path))
            alternate = path.with_name("alternate-package.json")
            write_json(alternate, package)
            return original(alternate, out)

        with patch.object(archive, "import_archive", side_effect=build):
            return grid_fixture.fixture(self.root / name)

    def test_oracle_reviewed_link(self):
        spec = grid_fixture.fixture(self.root / "inputs")
        case = self.copy_case(spec)
        rows = self.execute(self.revise(spec, "pin-copy", cases=[case]), "copy")
        root = self.root / "copy"
        plan = read_json(root / "plan/plan.private.json")
        supplied = plan["cells"][1]["oracle"]
        oracle = rows["local_removal", "oracle"]
        selected, = oracle["trace"]["selected"]
        self.assertEqual(selected, {**supplied, "display_id": "z-copy"})
        self.assertEqual((supplied["evidence_id"], supplied["asset_index"]), ("z-copy", 0))
        self.assertEqual(supplied["asset"]["sha256"], case["target"]["sha256"])
        self.assertIsNone(supplied["asset"]["page_index"])
        self.assertEqual(supplied["bbox_xyxy"], [3, 2, 7, 5])
        ordinary, = rows["local_removal", "direct_local"]["trace"]["selected"]
        self.assertEqual((ordinary["evidence_id"], ordinary["asset_index"]), ("m-pages", 1))
        self.assertEqual(ordinary["rgb_sha256"], supplied["rgb_sha256"])
        self.assertEqual(ordinary["image_sha256"], supplied["image_sha256"])
        self.assertNotEqual(ordinary["record_sha256"], supplied["record_sha256"])
        folder = root / "execution/0001/oracle"
        record = read_json(folder / "exposure.json")["evidence"]["z-copy"]
        for field in ("view_id", "rights", "observation_date", "record_sha256"):
            self.assertEqual(record[field], supplied[field])
        call = read_json(folder / "calls/000-qwen.json")
        messages = call["request"]["messages"]
        meta, image = messages[2]["content"]
        source = json.loads(meta["text"])
        self.assertEqual((source["source_id"], source["record_type"]), ("z-copy", "image"))
        self.assertIsNone(source["page_index"])
        self.assertEqual(source["observation_date"]["start"], "2009")
        self.assertEqual(image["evidence_id"], "z-copy")
        receipt = call["response"]["image_inputs"][-1]
        self.assertEqual((receipt["path"], receipt["sha256"]),
                         (image["path"], supplied["image_sha256"]))
        for private in ("oracle", "assessment", "present_by", "target", "useful",
                        "m-pages", "Permitted page", "equivalent_observation_ids"):
            self.assertNotIn(private, json.dumps(messages))
        self.assertEqual(oracle["citations"], ["z-copy"])
        self.assertTrue(oracle["structured_correct"])
        self.assertEqual(oracle["costs"]["roles"]["jina"]["requests"], 0)
        self.assertEqual((oracle["photo_hit"], oracle["detail_delivered"]),
                         ("not_applicable", "yes"))

    def test_oracle_distinct_capture(self):
        spec = self.custom_copy("dated", reencode=True, title="Independent copy title",
                                rights={"statement": "permitted", "url": None},
                                observation_date={"start": "2007", "end": "2007",
                                                  "precision": "year", "basis": "copy record"})
        case = self.copy_case(spec)
        case["target"]["sha256"] = sha256(spec.parent / "reviewed-copy.png")
        self.assertNotEqual(case["target"]["sha256"], sha256(spec.parent / "strong.png"))
        for snapshot in ("intact", "local_removal"):
            case["answers"][snapshot] = {"assessment": "earliest_presence",
                                         "earliest_observation_id": "z-copy", "present_by": "2007"}
        rows = self.execute(self.revise(spec, "dated-key", cases=[case]), "dates")
        expected = [("oracle", "z-copy", "2007"), ("direct_local", "m-pages", "2009")]
        for route, key, date in expected:
            folder = self.root / "dates/execution/0001" / route
            call = read_json(next((folder / "calls").glob("*-qwen.json")))
            meta = json.loads(call["request"]["messages"][2]["content"][0]["text"])
            self.assertEqual((meta["source_id"], meta["observation_date"]["start"]), (key, date))
            row = rows["local_removal", route]
            self.assertEqual(row["citations"], [key])
            self.assertEqual(row["answer"]["date_interval"]["start"], date)
            self.assertEqual(row["structured_correct"], route == "oracle")
        selected, = rows["local_removal", "oracle"]["trace"]["selected"]
        self.assertEqual(selected["rights"]["statement"], "permitted")
        self.assertEqual(selected["asset"]["sha256"], case["target"]["sha256"])

    def test_oracle_cannot_fall_back_to_another_link(self):
        variants = [
            ("excluded", {}),
            ("denied", {"rights": {"statement": "restricted", "url": None}}),
            ("absent", {"assets": [], "access_status": "metadata_only"}),
        ]
        for name, updates in variants:
            with self.subTest(name=name):
                spec = self.custom_copy(name, **updates)
                case = self.copy_case(spec)
                if name == "excluded":
                    case["exclude"] = ["z-copy"]
                for state in ("intact", "local_removal"):
                    case["answers"][state]["equivalent_observation_ids"].remove("z-copy")
                frozen = self.revise(spec, name + "-key", cases=[case])
                with patch.object(models.ModelPool, "call", side_effect=AssertionError) as call:
                    reason = "wrong_target" if name == "absent" else "missing_permitted_oracle"
                    with self.assertRaisesRegex(ValueError, reason):
                        self.grid.prepare(frozen, self.root / (name + "-plan"), synthetic=True)
                    call.assert_not_called()

    def test_f_rights_before_visible_k(self):
        spec = grid_fixture.fixture(self.root / "inputs", m=2)
        case, = read_json(spec)["cases"]
        case["exclude"] = ["a-cover"]
        rows = self.execute(self.revise(spec, "scope", cases=[case], k=2), "rights")
        folder = self.root / "rights/execution/0001/adaptive_f"
        result = read_json(folder / "retrieval-01.json")["result"]
        self.assertEqual([h["evidence_id"] for h in result["matches"]], ["m-pages", "z-copy"])
        self.assertAlmostEqual(result["matches"][0]["score"], .7682212795973759)
        self.assertAlmostEqual(result["matches"][1]["score"], .6353978729595401)
        self.assertEqual(result["base_ranking"], result["matches"])
        row = rows["local_removal", "adaptive_f"]
        self.assertIn("restricted", row["trace"]["f_excluded"]["00-denied"])
        self.assertNotIn("00-denied", row["citations"])
        self.assertEqual([s["evidence_id"] for s in row["trace"]["selected"]], ["m-pages"])
        self.assertEqual(row["trace"]["selected"][0]["asset"]["page_index"], 1)
        calls = sorted((folder / "calls").glob("*-qwen.json"))
        self.assertEqual(len(calls), 3)
        for i, path in enumerate(calls):
            call = read_json(path)
            messages = call["request"]["messages"]
            for marker in ("00-denied", "Restricted alias"):
                self.assertNotIn(marker, json.dumps(messages))
            if not i:
                continue
            blocks = [json.loads(m["content"][0]["text"]) for m in messages
                      if m["role"] == "user" and m["content"][0]["text"].startswith("{")]
            result, = [b for b in blocks if b.get("tool") == "search_archive"]
            self.assertEqual([(h["rank"], h["evidence_id"], h["title"], h["capture"]["start"])
                              for h in result["candidates"]],
                             [(1, "m-pages", "Permitted page", "2009"),
                              (2, "z-copy", "Explicit synthetic source", "2009")])
            self.assertNotIn(sha256(spec.parent / "copy.png"),
                             [image["sha256"] for image in call["response"]["image_inputs"]])
        self.assertEqual(blocks[-1]["archive_state"]["exposed_archive_evidence_ids"], ["m-pages"])
        control = read_json(calls[1])["request"]["messages"][-1]["content"][0]["text"]
        self.assertEqual(json.loads(control)["action_contract"]["open_source"]["evidence_id"],
                         ["m-pages", "z-copy"])
        # A permitted ID must not inherit the denied record's metadata in a saved request.
        result["candidates"][1]["title"] = "Restricted alias"
        with self.assertRaisesRegex(ValueError, "different_public_f_candidates"):
            message = {"role": "user", "content": [runner.actions.block(result)]}
            self.grid.check_candidate_blocks([message], row["trace"])

    def test_readback_rejects_substituted_link_and_denied_candidate(self):
        spec = grid_fixture.fixture(self.root / "inputs", m=2)
        case = self.copy_case(spec)
        case["exclude"] = ["a-cover"]
        frozen = self.revise(spec, "copy-key", cases=[case], k=2)
        old_target = read_json(spec)["cases"][0]["target"]
        oracle = self.grid.oracle_source
        exclusions = self.grid.f_exclusions

        def substitute(search, target, rejected):
            return oracle(search, old_target, rejected)

        def unsafe(*args):
            denied = exclusions(*args)
            denied.pop("00-denied", None)
            return denied

        # Produce internally hashed, fresh bad runs. Never modify a frozen manifest or ledger.
        for method, defect, reason in (
                ("oracle_source", substitute, "different_oracle_source"),
                ("f_exclusions", unsafe, "restricted_f_candidate")):
            with self.subTest(method=method):
                base = self.root / method
                with patch.object(self.grid, method, side_effect=defect):
                    self.grid.prepare(frozen, base / "plan", synthetic=True)
                    link = self.grid.plan.reference(base / "plan/run.json")
                    self.grid.execute(link, base / "execution", grid_fixture.ScriptedPool)
                execution = self.grid.plan.reference(base / "execution/run.json")
                with patch.object(models.ModelPool, "call", side_effect=AssertionError):
                    with self.assertRaisesRegex(ValueError, reason):
                        self.grid.readback(execution, base / "rejected",
                                           expected_plan=link["sha256"])

    def test_archival_record_score_with_wrong_page(self):
        class CitePhoto(grid_fixture.ScriptedPool):
            def request(self, request, deadline):
                response = super().request(request, deadline)
                if request["op"] != "generate":
                    return response
                messages = request["messages"]
                metadata, _ = runner.template.request_blocks(messages)
                shown = [k for k, item in metadata.items() if item.get("image_exposed")]
                options = json.loads(messages[-1]["content"][0]["text"])["action_contract"]
                if shown:
                    reply = {"type": "final", "decision": "supported",
                             "answer_text": "Деталь видна.",
                             "citations": shown[:1], "observation_ids": shown[:1],
                             "date_interval": None, "boxes": [], "limitations": []}
                elif "open_source" in options:
                    reply = {"type": "open_source",
                             "evidence_id": options["open_source"]["evidence_id"][0]}
                elif "search_archive" in options:
                    question = json.loads(messages[1]["content"][0]["text"])["question"]
                    reply = {"type": "search_archive", "query": question}
                else:
                    return response
                text = json.dumps(reply, ensure_ascii=False)
                response["text"] = text
                response["generation"]["actual_output_tokens"] = len(text)
                response["usage"]["output_tokens"] = len(text)
                return response

        spec = grid_fixture.fixture(self.root / "inputs")
        case, = read_json(spec)["cases"]
        case["exclude"] = ["a-cover"]
        public = read_json(spec.parent / "questions.json")
        question, = public["questions"]
        question.update(task="archival_qa",
                        question="На архивной фотографии видна красная деталь?")
        path = self.root / "photo.json"
        write_json(path, public)
        answer = {"decision": "supported", "observation_ids": ["m-pages"], "date_interval": None}
        for name in ("local_removal", "intact"):
            case["answers"][name] = {"assessment": "archival_fact",
                                     "acceptable_structured_answers": [answer]}
        key = self.revise(spec, "photo-key", questions=self.grid.plan.reference(path),
                          cases=[case])
        rows = self.execute(key, "photo-run", CitePhoto)
        f = rows["local_removal", "adaptive_f"]
        page, = f["trace"]["selected"]
        self.assertEqual((page["asset"]["page_index"], f["citations"]), (1, ["m-pages"]))
        self.assertEqual(f["cited_inputs_received"], {"m-pages": "yes"})
        self.assertTrue(f["structured_correct"])
        self.assertFalse(f["target_cited"])
        self.assertEqual((f["photo_delivered"], f["detail_delivered"]), ("no", "no"))
        self.assertEqual(f["semantic_support"], "unreviewed")
        oracle, = rows["local_removal", "oracle"]["trace"]["selected"]
        self.assertEqual(oracle["asset"]["page_index"], 2)

    def test_failed_delivery_and_unresolved_attachment(self):
        class FailOnPage(grid_fixture.ScriptedPool):
            def request(self, request, deadline):
                if request["op"] == "generate":
                    meta, _ = runner.template.request_blocks(request["messages"])
                    if meta.get("m-pages", {}).get("page_index") == 2:
                        raise models.WorkerError("timeout", "scripted timeout before receipt")
                return super().request(request, deadline)

        spec = grid_fixture.fixture(self.root / "inputs")
        case, = read_json(spec)["cases"]
        case["exclude"] = ["a-cover"]
        rows = self.execute(self.revise(spec, "excluded", cases=[case]), "probe", FailOnPage)
        f = rows["local_removal", "adaptive_f"]
        self.assertEqual((f["photo_hit"], f["unresolved_attachments"]), ("unknown", ["m-pages"]))
        self.assertEqual(f["trace"]["selected"][0]["asset"]["page_index"], 1)
        self.assertEqual(f["photo_delivered"], "no")
        for route in ("direct_local", "oracle"):
            failed = rows["local_removal", route]
            self.assertEqual((failed["selected"], failed["status"], failed["detail_delivered"]),
                             (True, "error", "unknown"))
            self.assertIsNone(failed["structured_correct"])
            self.assertEqual(failed["first_gap"], "unconfirmed_delivery")
            self.assertTrue(failed["costs"]["timeout"] and failed["costs"]["incomplete"])
        summary = read_json(self.root / "probe/report/summary.json")
        self.assertEqual((summary["rows"], summary["errors"]), (13, 3))
        self.assertEqual(summary["conditions"]["local_removal"]["routes"]["adaptive_f"]["photo_recall"]
                         ["unknown"], 1)

    def test_duplicate_links_and_separate_cache(self):
        path = grid_fixture.fixture(self.root / "inputs", cache_full=True)
        spec = read_json(path)
        case, = spec["cases"]
        q, = read_json(spec["questions"]["path"])["questions"]
        search = self.grid.open_grid(spec["index"], read_json(spec["config"]["path"]),
                                     archive.identity.Identities(), Fingerprints(), True)
        parents, _ = search._local_links(q, [])
        single, _ = search._local_links(q, ["00-denied", "z-copy"])
        self.assertEqual(parents, single)
        self.assertEqual(len(parents), 2)
        args = (search, parents, [[1., 0.]])
        with patch.object(np, "dot", wraps=np.dot) as score:
            first = self.grid.rank(*args, "hierarchical", 1, 1)
        self.assertEqual(score.call_count, 2 + 4)
        self.assertFalse(set(first["shortlist"]).intersection(case["useful"]))
        self.assertEqual(self.grid.rank(*args, "direct_local", 2, 2)["matches"],
                         self.grid.rank(search, single, [[1., 0.]], "direct_local", 2, 2)["matches"])
        clean = self.grid.prepare(path, self.root / "plan", synthetic=True)
        self.assertEqual(clean["model_calls"], 0)
        cache = self.root / "inputs/removed-cache"
        shutil.copyfile(next((self.root / "inputs/cache").glob("*.json")), cache / "extra.json")
        with self.assertRaisesRegex(ValueError, "unrelated_cached_responses"):
            self.grid.prepare(path, self.root / "stale", synthetic=True)

    def test_slot_cap_and_missing_receipt(self):
        class NoReceipt(grid_fixture.ScriptedPool):
            def request(self, request, deadline):
                response = super().request(request, deadline)
                if request["op"] == "generate":
                    response.pop("image_inputs")
                return response

        spec = grid_fixture.fixture(self.root / "inputs", m=2)
        rows = self.execute(self.revise(spec, "two", k=2), "cap", NoReceipt)
        whole = rows["local_removal", "global"]
        self.assertEqual((whole["photo_hit"], whole["useful_region_hit"]), ("yes", "no"))
        self.assertEqual((whole["first_gap"], whole["photo_delivered"]), ("not_selected", "no"))
        direct = rows["local_removal", "direct_local"]
        self.assertEqual((direct["photo_hit"], direct["target_cited"]), ("yes", True))
        self.assertEqual((direct["photo_delivered"], direct["cited_after_receipt"]),
                         ("unknown", "unknown"))
        self.assertEqual(direct["semantic_support"], "unreviewed")

    def test_retry_charges_crop_again(self):
        class RetryCrop(grid_fixture.ScriptedPool):
            def request(self, request, deadline):
                response = super().request(request, deadline)
                if request["op"] == "generate" and not getattr(self, "retried", False):
                    meta, _ = runner.template.request_blocks(request["messages"])
                    if meta.get("m-pages", {}).get("page_index") == 2:
                        self.retried = True
                        response["text"] = "{"
                        response["usage"]["output_tokens"] = 1
                        response["generation"]["actual_output_tokens"] = 1
                return response

        rows = self.execute(grid_fixture.fixture(self.root / "inputs"), "retry", RetryCrop)
        row = rows["local_removal", "direct_local"]
        self.assertEqual((row["status"], row["detail_delivered"]), ("completed", "yes"))
        costs = row["costs"]
        self.assertEqual([c["role"] for c in row["calls"]], ["jina", "qwen", "qwen"])
        self.assertEqual((costs["charged"]["budget_images"], costs["displayed_crops"],
                          costs["repeated_images"]), (4, 2, 2))

    def test_key_only_change_and_reuse(self):
        spec = grid_fixture.fixture(self.root / "inputs", later=True)
        first = self.execute(spec, "first")
        case, = read_json(spec)["cases"]
        case["answers"]["full_removal"] = {"assessment": "insufficient_evidence"}
        second = self.execute(self.revise(spec, "new-key", cases=[case]), "second")
        for key, row in first.items():
            self.assertEqual(row["answer"], second[key]["answer"])
            self.assertEqual(row["trace"].get("matches"), second[key]["trace"].get("matches"))
            self.assertEqual([c["semantic_request_sha256"] for c in row["calls"]],
                             [c["semantic_request_sha256"] for c in second[key]["calls"]])
        self.assertTrue(first["full_removal", "global"]["structured_correct"])
        self.assertFalse(second["full_removal", "global"]["structured_correct"])
        self.assertEqual(first["full_removal", "global"]["answer"]["date_interval"]["start"], "2015")
        old = self.grid.plan.reference(self.root / "first/execution/run.json")
        with self.assertRaisesRegex(ValueError, "incompatible_scoring_plan"):
            wrong = sha256(self.root / "second/plan/run.json")
            self.grid.readback(old, self.root / "wrong", expected_plan=wrong)
        with self.assertRaises(FileExistsError):
            self.grid.execute(self.grid.plan.reference(self.root / "second/plan/run.json"),
                              self.root / "first/execution", grid_fixture.ScriptedPool)

    def test_removal_and_plan_binding(self):
        spec = grid_fixture.fixture(self.root / "inputs")
        original = read_json(spec)
        case, = original["cases"]
        with self.assertRaisesRegex(ValueError, "incomplete_full_removal"):
            bad = self.revise(spec, "bad", cases=[{**case, "full_index": original["index"]}])
            self.grid.prepare(bad, self.root / "rejected", synthetic=True)
        with self.assertRaisesRegex(ValueError, "unknown_useful_cell"):
            key = next(iter(case["useful"]))
            bad = self.revise(spec, "wrong-box", cases=[{**case, "useful": {key: [[0, 0, 1, 1]]}}])
            self.grid.prepare(bad, self.root / "rejected-box", synthetic=True)
        with self.assertRaisesRegex(ValueError, "different_earliest_interval"):
            case["answers"]["local_removal"]["present_by"] = "2008"
            bad = self.revise(spec, "wrong-date", cases=[case])
            self.grid.prepare(bad, self.root / "rejected-date", synthetic=True)
        self.grid.prepare(spec, self.root / "plan", synthetic=True)
        link = self.grid.plan.reference(self.root / "plan/run.json")
        extra = self.root / "inputs/reduced/assets/unreferenced.png"
        extra.write_bytes((self.root / "inputs/strong.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "unaccounted_derived_assets"):
            self.grid.execute(link, self.root / "leaked", grid_fixture.ScriptedPool)
        write_json(self.root / "inputs/loc-15.png", {"different": "bytes"})
        with self.assertRaisesRegex(ValueError, "Hash mismatch"):
            self.grid.execute(link, self.root / "execution", grid_fixture.ScriptedPool)

    def test_physical_building_averaging(self):
        rows = []
        for i, building in enumerate(("a", "a", "b", "c")):
            for route in ("global", "direct_local"):
                rows.append({"physical": building, "question_id": str(i), "condition": route,
                             "snapshot": "intact", "public_sha256": str(i), "eligible": True,
                             "photo_hit": "unknown" if i == 3 else
                             ("yes" if route == "direct_local" and i < 2 else "no")})
        paired = self.grid.paired(rows, "global", "direct_local", "photo_hit")
        self.assertEqual(paired["second_minus_first"], .5)
        self.assertEqual(paired["missing_ids"], ["3"])
        self.assertEqual(paired["questions"], 3)


if __name__ == "__main__":
    unittest.main()
