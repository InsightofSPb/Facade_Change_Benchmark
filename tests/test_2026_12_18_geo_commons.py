"""Synthetic GEO-002 contract tests. No socket connection or DNS resolution allowed."""
import copy
import importlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from facade_change.io import read_json, sha256, write_json

commons = importlib.import_module("facade_change.2026-12-18_geo_commons")
geo = importlib.import_module("facade_change.2026-12-17_geo_import")
AS_OF = "2026-12-17T23:59:59Z"
CORNER, COURT, NEXT = "osm/relation/10", "osm/way/11", "osm/way/12"
EXAMPLE = commons._example


def reply(data):
    return commons.Reply(json.dumps(data).encode(), commons.EXAMPLE_TIME)


def hashes(root):
    return {p.relative_to(root): sha256(p) for p in root.rglob("*") if p.is_file()}


class CommonsTests(unittest.TestCase):
    def setUp(self):
        for name in ("socket.getaddrinfo", "socket.socket.connect", "socket.create_connection",
                     "http.client.HTTPSConnection.request"):
            guard = patch(name, side_effect=AssertionError("External request in offline test"))
            guard.start()
            self.addCleanup(guard.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.parent = self.root / "register"
        with redirect_stdout(io.StringIO()):
            geo.run(self.parent, {}, example=True)
        self.rows = read_json(self.parent / "registry.json")

    def collect(self, name, *flags, fixture=EXAMPLE, error=None):
        out = self.root / name
        argv = ["--registry-run", str(self.parent), "--out", str(out), "--as-of", AS_OF, *flags]
        with patch.object(commons, "_example", fixture), redirect_stderr(io.StringIO()) as err, \
                redirect_stdout(io.StringIO()) as stdout:
            if error:
                with self.assertRaises(SystemExit):
                    commons.main(argv)
                self.assertIn(error, err.getvalue())
                self.assertEqual(read_json(out / "run.json")["status"], "failed")
                events = (out / "events.jsonl").read_text().splitlines()
                self.assertEqual(json.loads(events[-1])["event_type"], "failed")
            else:
                commons.main(argv)
                self.assertEqual(json.loads(stdout.getvalue()), read_json(out / "summary.json"))
                self.assertEqual(read_json(out / "run.json")["status"], "completed")
        return out

    def test_example_and_exact_offline_replay(self):
        before = hashes(self.parent)
        first = self.collect("first", "--example")
        contract = read_json(first / "experiment_contract.json")
        self.assertEqual(contract["parent"]["run_id"], "register")
        self.assertEqual(contract["parent"]["registry_sha256"], before[Path("registry.json")])
        self.assertEqual(contract["parent"]["snapshot"],
                         read_json(self.parent / "inputs/snapshot.json"))
        self.assertEqual(contract["as_of"], AS_OF)
        self.assertGreater(contract["collected_at"], AS_OF)
        summary = read_json(first / "summary.json")
        self.assertEqual(summary["buildings"], 3)
        self.assertEqual(summary["distinct_files"], 2)
        self.assertEqual(summary["candidate_versions"], 2)
        self.assertEqual(summary["buildings_with_candidates"], 2)
        self.assertEqual(summary["buildings_with_available_candidates"], 1)
        self.assertEqual(summary["discovery_fraction"], 2 / 3)
        self.assertEqual(summary["available_by_cutoff_fraction"], 1 / 3)
        self.assertIsNone(summary["verified_photo_coverage"])
        self.assertIsNone(summary["verified_wall_coverage"])
        buildings = read_json(first / "buildings.json")
        for row, building in zip(self.rows, buildings):
            self.assertEqual({k: building[k] for k in row}, row)
        self.assertEqual([b["commons_status"] for b in buildings],
                         ["searched_with_matches", "searched_with_matches", "searched_no_matches"])
        a, b = read_json(first / "candidates.json")
        self.assertEqual([a["page_id"], b["page_id"]], [101, 202])
        self.assertLess(a["availability"]["first_known_available_at"], AS_OF)
        self.assertEqual(a["availability"]["basis"], "documented_archive_snapshot")
        self.assertGreater(a["metadata_observed_at"], AS_OF)
        self.assertFalse(a["metadata_known_by_cutoff"])
        self.assertEqual(a["author"], "<span>Author A</span>")
        self.assertEqual(a["publication_date"]["raw"], "2020")
        self.assertEqual(a["capture_date"]["raw"], "2018-03-05")
        self.assertEqual(a["license_name"], "Example only")
        self.assertEqual(b["capture_date"]["start"], "2019-01-01")
        self.assertEqual(b["capture_date"]["end"], "2019-12-31")
        self.assertEqual(b["capture_date"]["precision"], "year")
        self.assertEqual(b["availability"]["reason"], "first_evidence_after_cutoff")
        self.assertTrue({"missing_license", "missing_author"} <= set(b["warnings"]))
        for item in (a, b):
            self.assertIsNone(item["media_sha256"])
            self.assertIsNone(item["assigned_registry_id"])
            self.assertIsNone(item["wall_id"])
            self.assertFalse(item["rights_verified"])
        queries = read_json(first / "query_log.json")
        by_id = {q["query_id"]: q for q in queries}
        self.assertCountEqual([by_id[q]["basis"] for q in a["reasons"][CORNER]],
                              ["First St 1", "Second St 2", "Category:Synthetic corner", 101])
        self.assertEqual([by_id[q]["kind"] for q in b["reasons"][COURT]], ["geosearch"])
        self.assertEqual([q["basis"] for q in queries if q["kind"] == "imageinfo"], [101, 202])
        manifest = read_json(first / "responses.json")
        continued = [r for r in manifest if r["params"].get("list") == "categorymembers"]
        self.assertEqual(len(continued), 2)
        for k, v in continued[0]["continuation"].items():
            self.assertEqual(continued[1]["params"][k], v)
        for request in manifest:
            self.assertEqual(sha256(first / request["path"]), request["sha256"])
        frozen = hashes(first)
        with patch.object(commons, "Capture", side_effect=AssertionError("HTTP fallback")):
            replay = self.collect("again", "--replay", str(first), fixture=None)
        for name in (*commons.OUTPUTS, "experiment_contract.json", "hints.json"):
            self.assertEqual((first / name).read_bytes(), (replay / name).read_bytes())
        self.assertEqual(hashes(first / "raw"), hashes(replay / "raw"))
        self.assertEqual(hashes(first), frozen)
        self.assertEqual(hashes(self.parent), before)

    def test_shared_queries_coordinates_and_link_preservation(self):
        rows = copy.deepcopy(self.rows)
        rows[0].update(link_status="reviewed", building_id="Known_1", split="val",
                       search_status="source_unavailable")
        rows[2]["addresses"].append("First St 1")
        rows[2]["kgiop_ids"] = ["123456"]
        queries = commons._plan(rows, {}, commons._settings({"radius": 70, "limit": 4}))
        shared, = [q for q in queries if q["basis"] == "First St 1"]
        self.assertEqual(shared["registry_ids"], [CORNER, NEXT])
        self.assertFalse(any(q["kind"] in ("page_id", "title") for q in queries))
        neighbour, = [q["params"] for q in queries if q["kind"] == "geosearch"
                      and NEXT in q["registry_ids"]]
        self.assertEqual(neighbour["gscoord"], "0.00150000|0.00850000")
        self.assertEqual((neighbour["gsradius"], neighbour["gslimit"]), (70, 4))
        self.assertEqual(neighbour["gsnamespace"], 6)
        self.assertEqual(shared["params"]["srnamespace"], 6)
        client = commons.Client(EXAMPLE, commons._settings({}), self.root)
        candidates = commons._discover(client, queries, {}, AS_OF)
        buildings, summary = commons._account(rows, queries, candidates)
        a = candidates[0]
        self.assertEqual(summary["ambiguous_versions"], 1)
        self.assertEqual(set(a["reasons"]), {CORNER, NEXT})
        self.assertIsNone(a["assigned_registry_id"])
        self.assertEqual(buildings[0]["links"][0]["candidate_id"],
                         buildings[2]["links"][0]["candidate_id"])
        self.assertEqual({k: buildings[0][k] for k in rows[0]}, rows[0])
        self.assertIsNone(buildings[2]["building_id"])

    def test_permuted_hits_and_explicit_alias(self):
        hints = copy.deepcopy(commons.EXAMPLE_HINTS)
        hints[CORNER]["titles"] = ["File:Alias A.jpg"]
        path = self.root / "hints.json"
        write_json(path, hints)

        def permuted(params, key, attempt):
            if params.get("srsearch") == "First St 1":
                hits = [{"ns": 6, "pageid": 101, "title": "File:Previous name.jpg"},
                        {"ns": 6, "pageid": 202, "title": "File:Synthetic B.jpg"}]
                return reply({"query": {"search": hits[::step]}})
            return EXAMPLE(params, key, attempt)

        step = 1
        first = self.collect("original", "--example", "--hints", str(path), fixture=permuted)
        step = -1
        other = self.collect("reversed", "--example", "--hints", str(path), fixture=permuted)
        for name in ("candidates.json", "buildings.json", "summary.json", "query_log.json"):
            self.assertEqual((first / name).read_bytes(), (other / name).read_bytes())
        self.assertNotEqual(hashes(first / "raw"), hashes(other / "raw"))
        a, b = read_json(first / "candidates.json")
        self.assertIn("File:Previous name.jpg", a["aliases"])
        self.assertIn("File:Alias A.jpg", a["aliases"])
        self.assertTrue(b["ambiguous"])

    def test_unavailable_interrupted_neighbour_and_partial_replay(self):
        def interrupt(params, key, attempt):
            if params.get("srsearch") == "First St 3":
                if "sroffset" not in params:
                    return reply({"query": {"search": []},
                                  "continue": {"sroffset": 10, "continue": "-||"}})
                return commons.Reply(None, commons.EXAMPLE_TIME, None, "timeout")
            return EXAMPLE(params, key, attempt)

        out = self.collect("partial", "--example", fixture=interrupt)
        summary = read_json(out / "summary.json")
        self.assertEqual(summary["buildings_with_candidates"], 2)
        self.assertEqual(summary["incomplete_buildings"], 1)
        self.assertIsNone(summary["discovery_fraction"])
        self.assertIsNone(summary["available_by_cutoff_fraction"])
        neighbour = read_json(out / "buildings.json")[2]
        self.assertEqual(neighbour["commons_status"], "source_unavailable")
        self.assertTrue(neighbour["incomplete"])
        requests = read_json(out / "responses.json")
        self.assertEqual(sum(r["outcome"] == "timeout" for r in requests), 2)
        replay = self.collect("partial-again", "--replay", str(out))
        self.assertEqual(summary, read_json(replay / "summary.json"))

    def test_budget_does_not_starve_metadata_until_all_searches_finish(self):
        out = self.collect("limited", "--example", "--max-requests", "9")
        summary = read_json(out / "summary.json")
        self.assertTrue(summary["incomplete"])
        self.assertEqual(summary["requests"], 9)
        self.assertEqual(summary["buildings_with_candidates"], 2)
        self.assertIsNone(summary["discovery_fraction"])
        self.assertEqual(read_json(out / "buildings.json")[2]["commons_status"], "not_searched")

    def test_two_geosearches_preserve_both_links_and_one_file_version(self):
        def nearby(params, key, attempt):
            if params.get("gscoord") == "0.00150000|0.00850000":
                return reply({"query": {"geosearch": [
                    {"ns": 6, "pageid": 202, "title": "File:Synthetic B.jpg",
                     "lat": 0.00351, "lon": 0.00352, "dist": 80}]}})
            return EXAMPLE(params, key, attempt)

        out = self.collect("nearby", "--example", fixture=nearby)
        a, b = read_json(out / "candidates.json")
        self.assertFalse(a["ambiguous"])
        self.assertEqual(set(b["reasons"]), {COURT, NEXT})
        self.assertEqual(len(b["coordinates"]["geosearch"]), 2)
        self.assertTrue(b["ambiguous"])
        self.assertIsNone(b["assigned_registry_id"])
        self.assertEqual(len(b["metadata_requests"]), 1)
        metadata, = [q for q in read_json(out / "query_log.json")
                     if q["kind"] == "imageinfo" and q["basis"] == 202]
        self.assertEqual(metadata["registry_ids"], [COURT, NEXT])

    def test_no_attempts_and_empty_register_are_not_negatives(self):
        for name, args in (("plan", []), ("zero", ["--example", "--max-requests", "0"])):
            out = self.collect(name, *args)
            summary = read_json(out / "summary.json")
            self.assertEqual(summary["commons_status"]["not_searched"], 3)
            self.assertEqual(summary["requests"], 0)
            self.assertIsNone(summary["discovery_fraction"])
            self.assertEqual(read_json(out / "responses.json"), [])
        _, empty = commons._account([], [], [])
        self.assertEqual(empty["buildings"], 0)
        self.assertIsNone(empty["discovery_fraction"])

    def test_partial_query_preserves_hits_on_token_budget_and_api_failures(self):
        for name, options in (("repeated_continuation", {}), ("page_budget", {"max_pages": 1}),
                              ("request_budget", {"max_requests": 1}), ("missing_page", {}),
                              ("api_error:badtitle", {}), ("invalid_continuation", {})):
            with self.subTest(name=name):
                def broken(params, key, attempt):
                    token = {"continue": "-||", "sroffset": 10}
                    if name == "invalid_continuation":
                        token["action"] = "other"
                    if "sroffset" in params:
                        if name == "missing_page":
                            return reply({"query": {}})
                        if name == "api_error:badtitle":
                            return reply({"error": {"code": "badtitle"}})
                    return reply({"query": {"search": [
                        {"ns": 6, "pageid": 101, "title": "File:A.jpg"}]}, "continue": token})

                folder = self.root / name
                folder.mkdir()
                client = commons.Client(broken, commons._settings(options), folder)
                query = commons._plan(self.rows, {}, client.settings)[0]
                self.assertTrue(client.fetch(query))
                self.assertEqual(query["outcome"], name)
                self.assertLessEqual(len(client.manifest), 2)

    def test_missing_file_wrong_namespace_and_unavailable_metadata(self):
        for i, bad in enumerate(({"missing": True, "ns": 6}, {"pageid": 202, "ns": 6},
                                 {"pageid": 202, "ns": 0, "title": "Main Page"},
                                 {"pageid": 202, "ns": 6, "title": "File:B.jpg"})):
            def absent(params, key, attempt):
                if params.get("pageids") == 202:
                    return reply({"query": {"pages": [bad]}})
                return EXAMPLE(params, key, attempt)

            out = self.collect(f"missing-{i}", "--example", fixture=absent)
            summary = read_json(out / "summary.json")
            self.assertEqual(summary["observed_file_pages"], 2)
            self.assertEqual(summary["distinct_files"], 1)
            self.assertIsNone(summary["discovery_fraction"])
            self.assertEqual(read_json(out / "buildings.json")[1]["commons_status"],
                             "source_unavailable")

    def test_revised_file_unconfirmed_version_and_unsupported_date(self):
        def versions(params, key, attempt):
            original = EXAMPLE(params, key, attempt)
            if "imageinfo" in params.get("prop", "") and params.get("pageids") == 101:
                data = json.loads(original.body)
                items = data["query"]["pages"][0]["imageinfo"]
                items[0]["extmetadata"]["DateTimeOriginal"]["value"] = "circa 1890?"
                items.extend([dict(items[0]), {**items[0], "sha1": "c" * 40,
                                               "timestamp": "2026-12-18T02:00:00Z"},
                              {**items[0], "sha1": None}])
                return reply(data)
            return original

        out = self.collect("versions", "--example", fixture=versions)
        rows = [r for r in read_json(out / "candidates.json") if r["page_id"] == 101]
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertIsNone(row["capture_date"]["start"])
            self.assertEqual(row["capture_date"]["raw"], "circa 1890?")
            self.assertIn("unsupported_date:extmetadata.DateTimeOriginal", row["warnings"])
            self.assertEqual(row["availability"]["eligible_by_cutoff"],
                             row["reported_sha1"] == "a" * 40)
        self.assertEqual({r["availability"]["reason"] for r in rows},
                         {"unconfirmed_version", "first_evidence_after_cutoff",
                          "available_by_cutoff"})

    def test_early_upload_alone_cannot_backdate_a_later_observation(self):
        hints = self.root / "no-proof.json"
        write_json(hints, {})

        def missing_date(params, key, attempt):
            original = EXAMPLE(params, key, attempt)
            if "imageinfo" in params.get("prop", ""):
                data = json.loads(original.body)
                del data["query"]["pages"][0]["imageinfo"][0]["extmetadata"]["DateTimeOriginal"]
                return reply(data)
            return original

        out = self.collect("no-proof", "--example", "--hints", str(hints), fixture=missing_date)
        a, b = read_json(out / "candidates.json")
        self.assertLess(a["version_timestamp"], AS_OF)
        self.assertEqual(a["availability"]["basis"], "collection_time")
        self.assertFalse(a["availability"]["eligible_by_cutoff"])
        self.assertEqual(a["capture_date"]["precision"], "unknown")
        self.assertIsNone(b["capture_date"]["raw"])
        summary = read_json(out / "summary.json")
        self.assertEqual(summary["discovery_fraction"], 2 / 3)
        self.assertEqual(summary["available_by_cutoff_fraction"], 0)

    def test_reject_unknown_hint_and_unsafe_selectors(self):
        path = self.root / "hints.json"
        for index, (value, message) in enumerate((
                ({"osm/way/999": {}}, "known registry IDs"),
                ({NEXT: {"page_ids": [True]}}, "Commons page IDs"),
                ({NEXT: {"titles": ["File:Good|Other"]}}, "single File:"),
                ({NEXT: {"categories": ["File:Bad"]}}, "single Category:"))):
            write_json(path, value)
            self.collect(f"bad-hints-{index}", "--example", "--hints", str(path), error=message)
        with self.assertRaises(ValueError):
            commons._utc("2026-12-17T23:59:59")
        self.assertEqual(commons._utc("2026-12-18T02:59:59+03:00"), AS_OF)

    def test_tampered_parent_and_missing_terminal_event(self):
        path = self.parent / "registry.json"
        raw = path.read_bytes()
        path.write_bytes(raw + b" ")
        self.collect("tampered", "--example", error="Hash mismatch")
        path.write_bytes(raw)
        events = self.parent / "events.jsonl"
        events.write_bytes(b"".join(events.read_bytes().splitlines(True)[:-1]))
        record = read_json(self.parent / "run.json")
        record["artifact_sha256"]["events.jsonl"] = sha256(events)
        write_json(self.parent / "run.json", record)
        self.collect("no-terminal", "--example", error="terminal event")

    def test_tampered_response_or_mismatched_cutoff_blocks_replay(self):
        original = self.collect("original", "--example")
        self.collect("different", "--replay", str(original), "--as-of", "2025-01-01T00:00:00Z",
                     error="cutoff")
        raw = next((original / "raw").iterdir())
        raw.write_bytes(raw.read_bytes() + b" ")
        out = self.collect("replay", "--replay", str(original), error="Hash mismatch")
        self.assertFalse((out / "candidates.json").exists())
        record = read_json(original / "run.json")
        record["artifact_sha256"][str(raw.relative_to(original))] = sha256(raw)
        write_json(original / "run.json", record)
        self.collect("changed-hash", "--replay", str(original), error="Response hash")

    def test_throttling_stops_and_retry_is_bounded(self):
        def throttled(params, key, attempt):
            return commons.Reply(b"please wait", commons.EXAMPLE_TIME, 429, retry_after="120")

        out = self.collect("throttled", "--example", fixture=throttled)
        requests = read_json(out / "responses.json")
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["outcome"], "http_429")
        self.assertEqual((out / requests[0]["path"]).read_bytes(), b"please wait")
        self.assertTrue(read_json(out / "summary.json")["incomplete"])
        self.assertEqual(read_json(out / "query_log.json")[-1]["outcome"], "throttled")

    def test_capture_requires_explicit_contact_and_sane_budgets(self):
        for agent in (None, "anonymous", "Tool/1 bad\nHeader: me@example.invalid"):
            with self.assertRaises(ValueError):
                commons.Capture(agent)
        for key, value in (("max_requests", -1), ("limit", 9999), ("radius", 2),
                           ("max_pages", 11)):
            with self.assertRaises(ValueError):
                commons._settings({key: value})


if __name__ == "__main__":
    unittest.main()
