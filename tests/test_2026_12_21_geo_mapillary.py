"""GEO-003 on generated GEO-001 inputs. Fail on any real socket or capture."""
import importlib
import io
import json
import math
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from facade_change.io import read_json, sha256, write_json

m = importlib.import_module("facade_change.2026-12-21_geo_mapillary")
media = importlib.import_module("facade_change.2026-12-23_geo_mapillary_media")
A, B, C = "osm/relation/10", "osm/way/11", "osm/way/12"
CUTOFF = "2026-12-21T00:00:00Z"
SECRET = "NeverStoreThis_Secret_10987"
NEXT = m.ENDPOINT + "?after=page2&access_token=" + SECRET


def frame(number, x=.0085, y=.00095, heading=0, seq="C", ms=0, kind="perspective"):
    return {"id": str(number), "geometry": {"type": "Point", "coordinates": [x, y]},
            "captured_at": 1577836800000 + ms, "sequence": seq, "compass_angle": heading,
            "camera_type": kind}


def page(*images, url=None):
    return {"data": list(images), "paging": {"next": url} if url else {}}


def hashes(root):
    return {p.relative_to(root): sha256(p) for p in root.rglob("*") if p.is_file()}


class MapillaryTests(unittest.TestCase):
    def setUp(self):
        for name in ("socket.getaddrinfo", "socket.socket.connect", "socket.create_connection",
                     "socket.socket.sendto", "http.client.HTTPSConnection.request"):
            guard = patch(name, side_effect=AssertionError("Network in offline test"))
            guard.start()
            self.addCleanup(guard.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.registry = self.root / "registry"
        with redirect_stdout(io.StringIO()):
            m.geo.run(self.registry, {}, example=True)

    def collect(self, name, *flags, cutoff=CUTOFF, error=None, registry=None):
        out = self.root / name
        args = ["--registry-run", str(registry or self.registry), "--out", str(out),
                "--as-of", cutoff, *map(str, flags)]
        stderr, stdout = io.StringIO(), io.StringIO()
        with redirect_stderr(stderr), redirect_stdout(stdout):
            if error:
                with self.assertRaises(SystemExit) as exc:
                    m.main(args)
                self.assertNotEqual(exc.exception.code, 0)
                self.assertRegex(stderr.getvalue(), error)
            else:
                m.main(args)
        self.assertNotIn(SECRET, stderr.getvalue() + stdout.getvalue())
        if out.exists() and error != "fresh":
            record = read_json(out / "run.json")
            status = "failed" if error else "completed"
            self.assertEqual(record["status"], status)
            end = json.loads((out / "events.jsonl").read_bytes().splitlines()[-1])
            self.assertEqual(end["event_type"], status)
            for path, checksum in record["artifact_sha256"].items():
                self.assertEqual(sha256(out / path), checksum)
            for path in hashes(out):
                self.assertNotIn(SECRET.encode(), (out / path).read_bytes())
        return out

    def capture(self, name, replies, *flags, **options):
        stream = iter(replies)
        calls = []

        def request(method, target, headers):
            self.assertEqual(method, "GET")
            self.assertEqual(headers["Authorization"], "OAuth " + SECRET)
            self.assertNotIn(SECRET, target)
            self.assertEqual(urlsplit(target).path, "/images")
            params = parse_qs(urlsplit(target).query)
            self.assertLessEqual(set(params), {"bbox", "fields", "limit", "after"})
            self.assertEqual(params["fields"], [",".join(m.FIELDS)])
            calls.append(params)

        def response():
            data = next(stream)
            if isinstance(data, Exception):
                raise data
            status, body = data if isinstance(data, tuple) else (200, data)
            reply = Mock(status=status)
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            reply.read.side_effect = lambda size: raw[:size]
            return reply

        with patch.dict(os.environ, MAPILLARY_ACCESS_TOKEN=SECRET), \
                patch.object(m.commons, "_now", return_value=m.EXAMPLE_TIME), \
                patch.object(m.time, "sleep"), \
                patch.object(m.http.client, "HTTPSConnection") as conn:
            conn.return_value.request.side_effect = request
            conn.return_value.getresponse.side_effect = response
            out = self.collect(name, "--capture", *flags, **options)
            for call in conn.call_args_list:
                self.assertEqual(call.args, ("graph.mapillary.com",))
                self.assertEqual(call.kwargs["timeout"], m.POLICY["timeout_seconds"])
        self.assertEqual(len(calls), len(replies))
        self.assertEqual(read_json(out / "run.json")["actual_http_requests"], len(calls))
        return out

    def unchanged_replay(self, original, name):
        before = hashes(original)
        with patch.object(m, "os") as system:
            replay = self.collect(name, "--replay", original)
            system.environ.get.assert_not_called()
        self.assertEqual(hashes(original), before)
        for path in [*m.OUTPUTS, *original.glob("pages/*.json")]:
            name = path.relative_to(original) if isinstance(path, Path) else path
            self.assertEqual((original / name).read_bytes(), (replay / name).read_bytes())
        self.assertEqual(read_json(replay / "run.json")["actual_http_requests"], 0)
        return replay

    def baselines(self, empty_commons=False):
        doc = {"schema": "geo-003-archive-v1", "as_of": CUTOFF,
               "source_sha256": "b" * 64,
               "registry_sha256": sha256(self.registry / "registry.json"),
               "snapshot_sha256": sha256(self.registry / "inputs/snapshot.json"),
               "buildings": {k: {"complete": True, "observations": []} for k in (A, B, C)}}
        doc["buildings"][A]["observations"].append({
            "id": "local-1", "captured_at": "2016-03-01T00:00:00Z",
            "available_at": "2017-01-01T00:00:00Z"})
        archive, commons = self.root / "archive.json", self.root / "commons"
        write_json(archive, doc)
        hints = self.root / "hints.json"
        write_json(hints, {})
        fixture = m.commons._example

        def only_b(params, key, attempt):
            if empty_commons and params.get("list") == "geosearch":
                return m.commons.Reply(b'{"query":{"geosearch":[]}}', m.commons.EXAMPLE_TIME)
            if params.get("list") == "search":
                return m.commons.Reply(b'{"query":{"search":[]}}', m.commons.EXAMPLE_TIME)
            return fixture(params, key, attempt)

        with patch.object(m.commons, "_example", only_b), redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()):
            m.commons.main(["--registry-run", str(self.registry), "--as-of", CUTOFF,
                            "--example", "--hints", str(hints), "--out", str(commons)])
        return archive, commons

    def test_plan_is_offline_and_covers_the_whole_registry(self):
        before = hashes(self.registry)
        with patch.object(m, "os") as system:
            system.environ.get.return_value = SECRET
            plan = self.collect("plan", cutoff="2026-12-21T03:00:00+03:00")
            system.environ.get.assert_not_called()
        report = read_json(plan / "summary.json")
        self.assertEqual(report["mapillary_status"]["not_searched"], 3)
        self.assertEqual(report["addressless_buildings"], 1)
        self.assertEqual(report["requests"], 0)
        for key in ("verified_photo_coverage", "verified_wall_coverage"):
            self.assertIsNone(report[key])
        self.assertIsNone(report["comparison"]["mapillary"]["fraction"])
        self.assertIsNone(report["comparison"]["mapillary"]["new_count"])
        contract = read_json(plan / "experiment_contract.json")
        self.assertEqual(contract["as_of"], CUTOFF)
        self.assertEqual(contract["settings"]["tile_overlap_m"], 60)
        queries = read_json(plan / "query_log.json")
        self.assertEqual([q["registry_ids"] for q in queries], [[A], [B], [C]])
        self.assertTrue(queries[0]["bbox"][0] < .001 < .007 < queries[0]["bbox"][2])
        self.assertEqual(read_json(plan / "responses.json"), [])
        self.unchanged_replay(plan, "again")
        self.assertEqual(before, hashes(self.registry))

    def test_example_and_three_source_increment(self):
        archive, commons = self.baselines()
        before = hashes(commons)
        with patch.object(m, "os") as system:
            example = self.collect("example", "--example")
            system.environ.get.assert_not_called()
        self.unchanged_replay(example, "again")
        original = read_json(example / "summary.json")
        self.assertEqual(original["requests"], 4)
        self.assertEqual(original["distinct_images"], 3)
        self.assertIsNone(original["comparison"]["mapillary"]["new_count"])
        compared = self.collect("compare", "--replay", example, "--archive-summary", archive,
                                "--commons-run", commons)
        summary = read_json(compared / "summary.json")
        self.assertEqual(summary["eligible_courtyard_ids"], [B])
        self.assertEqual(summary["new_courtyard_only_ids"], [])
        comparison = summary["comparison"]
        for name, ids, added, fraction in (("archive", [A], A, 1 / 3),
                                           ("commons", [B], B, 2 / 3),
                                           ("mapillary", [B, C], C, 1)):
            self.assertEqual(comparison[name]["eligible_ids"], ids)
            self.assertEqual(comparison[name]["union_fraction"], fraction)
            self.assertEqual(comparison[name]["new_ids"], [added])
            self.assertEqual(comparison[name]["new_count"], 1)
        hits = read_json(compared / "candidates.json")
        self.assertEqual([len(h["links"]) for h in hits], [2, 2, 1])
        obs = read_json(compared / "observations.json")
        self.assertEqual([o["image_ids"] for o in obs if o["registry_id"] == C], [["201", "202"]])
        self.unchanged_replay(compared, "reproduce")
        b = frame(101, .0035, .00295, seq="B")
        c1, c2 = frame(201, .0084), frame(202, ms=2000)
        reordered = self.capture("reordered", [page(b), page(b), page(c1, url=NEXT),
                                                page(c2, c1)],
                                 "--archive-summary", archive, "--commons-run", commons)
        for filename in m.OUTPUTS:
            self.assertEqual((compared / filename).read_bytes(),
                             (reordered / filename).read_bytes())
        self.assertEqual(before, hashes(commons))

    def test_numeric_equivalence_keeps_page_evidence_and_increment(self):
        archive, commons = self.baselines()
        for i, (first, second) in enumerate(((0, 0.0), (0.0, 0), (0, -0.0), (0, 90))):
            with self.subTest(first=first, second=second):
                replies = [page(), page(), page(frame(201, heading=first), url=NEXT),
                           page(frame(201, heading=second))]
                out = self.capture(f"heading-{i}", replies, "--archive-summary", archive,
                                   "--commons-run", commons)
                hit, = read_json(out / "candidates.json")
                summary = read_json(out / "summary.json")
                gain = summary["comparison"]["mapillary"]
                refs = {ref["request_id"]: ref["fields_sha256"] for ref in hit["links"]}
                self.assertEqual(len(refs), 2)
                for entry in read_json(out / "responses.json")[-2:]:
                    fields, = read_json(out / entry["path"])["data"]
                    self.assertEqual(refs[entry["request_id"]], m.digest(fields))
                self.assertEqual({m.digest(v) for v in hit["source_fields"]}, set(refs.values()))
                self.assertEqual(len(hit["source_fields"]), 2)
                conflict = first != second
                self.assertEqual(hit["conflicting_metadata"], conflict)
                self.assertEqual(hit["eligible_by_cutoff"], not conflict)
                self.assertEqual(summary["incomplete_buildings"], int(conflict))
                self.assertEqual(summary["eligible_observations"], int(not conflict))
                self.assertEqual(gain["new_ids"], None if conflict else [C])
                self.assertEqual(gain["new_count"], None if conflict else 1)
                self.assertEqual(gain["union_fraction"], None if conflict else 1.0)
                self.unchanged_replay(out, f"heading-replay-{i}")

    def test_coordinates_compare_exactly_and_other_field_types_stay_strict(self):
        one = [frame(1, x=0, y=1), frame(2), frame(3), frame(4)]
        two = [frame(1, x=-0.0, y=1.0), frame(2, x=math.nextafter(.0085, 1)),
               frame(3, heading=False), frame(4, ms=0.0)]
        out = self.capture("numbers", [page(), page(), page(*one, url=NEXT), page(*two)])
        hits = read_json(out / "candidates.json")
        self.assertEqual([h["conflicting_metadata"] for h in hits], [False, True, True, True])
        self.assertIsNone(hits[1]["camera_position"])
        self.assertIsNone(hits[2]["heading"])
        self.assertIsNone(hits[3]["captured_at"])
        self.assertIsNone(m._fields({**frame(5), "id": 5.0}))
        self.unchanged_replay(out, "numbers-replay")

    def test_page_order_grouping_separate_sides_sequences_and_gap(self):
        south = [frame(1), frame(2, ms=1000)]
        east = frame(3, .00905, .0015, 270, ms=2000)
        others = [east, frame(4, seq="D"), frame(5, ms=30000), frame(6, ms=50000)]
        rows = south + others
        for name, data in (("normal", rows), ("permuted", rows[::-1])):
            result = self.capture(name, [page(), page(), page(*data, url=NEXT), page(south[0])])
            obs = read_json(result / "observations.json")
            self.assertEqual([o["image_ids"] for o in obs],
                             [["1", "2"], ["4"], ["3"], ["5"], ["6"]])
            self.assertNotEqual(obs[0]["segment"], obs[2]["segment"])
            summary = read_json(result / "summary.json")
            self.assertEqual(summary["comparison"]["mapillary"]["eligible_ids"], [C])
        for filename in m.OUTPUTS:
            self.assertEqual((self.root / "normal" / filename).read_bytes(),
                             (self.root / "permuted" / filename).read_bytes())

    def test_separate_courtyard_building_contributes_once(self):
        archive, commons = self.baselines(empty_commons=True)
        out = self.collect("nested", "--example", "--archive-summary", archive,
                           "--commons-run", commons)
        summary = read_json(out / "summary.json")
        self.assertEqual(summary["buildings"], 3)
        self.assertEqual(summary["comparison"]["commons"]["eligible_ids"], [])
        self.assertEqual(summary["comparison"]["mapillary"]["new_ids"], [B, C])
        self.assertEqual(summary["eligible_courtyard_ids"], [B])
        self.assertEqual(summary["eligible_courtyard_only_ids"], [B])
        self.assertEqual(summary["new_courtyard_only_ids"], [B])
        self.assertIsNone(summary["verified_photo_coverage"])
        self.assertIsNone(summary["verified_wall_coverage"])
        b, c = read_json(out / "observations.json")
        self.assertEqual((b["registry_id"], b["side"], b["segment"]), (B, "courtyard", [0, 0, 0]))
        self.assertEqual(b["image_ids"], ["101"])
        self.assertEqual((c["registry_id"], c["side"]), (C, "street"))
        link, = read_json(out / "buildings.json")[1]["links"]
        self.assertEqual(link["reason"], "heading_intersection")
        self.assertEqual(link["side_reason"], "enclosing_courtyard")
        self.assertEqual(link["courtyard"], {"registry_id": A, "part": 0, "ring": 1})
        self.unchanged_replay(out, "nested-replay")

    def test_uncertain_enclosure_does_not_establish_courtyard(self):
        out = self.collect("stock", "--example")
        queries = read_json(out / "query_log.json")
        camera = read_json(out / "candidates.json")[0]
        for case in ("two_owners", "camera_boundary", "camera_outside", "concave",
                     "touching", "other_component", "no_heading"):
            with self.subTest(case=case):
                rows = read_json(self.registry / "registry.json")
                owner, target, other = [r["geometry"] for r in rows]
                hole = owner["coordinates"][1]
                image = dict(camera)
                if case == "two_owners":
                    rows[2]["geometry"] = owner
                elif case in ("camera_boundary", "camera_outside"):
                    for point in hole:
                        if point[1] == .002:
                            point[1] = .00295 if case == "camera_boundary" else .00296
                elif case == "concave":
                    # Every target vertex is inside, but the north edge crosses the notch.
                    owner["coordinates"][1] = [
                        [.002, .002], [.006, .002], [.006, .006], [.0037, .006],
                        [.0037, .0035], [.0033, .0035], [.0033, .006], [.002, .006], [.002, .002]]
                elif case == "touching":
                    for point in hole:
                        if point[0] == .002:
                            point[0] = .003
                elif case == "other_component":
                    rows[1]["geometry"] = {"type": "MultiPolygon",
                                           "coordinates": [target["coordinates"],
                                                           other["coordinates"]]}
                else:
                    image["heading"] = None
                buildings, obs = m._account(rows, queries, [image], m._settings({}))
                link, = buildings[1]["links"]
                self.assertEqual(link["side"], "unknown")
                if case == "no_heading":
                    self.assertEqual(obs, [])
                else:
                    self.assertEqual(link["segment"], [0, 0, 0])
                    self.assertEqual(obs[0]["registry_id"], B)
                if case == "camera_boundary":
                    # Entering the courtyard does not split a run along the same segment.
                    inside = dict(image, image_id="102", camera_position=[.0035, .00296],
                                  captured_at="2020-01-01T00:00:01.000Z")
                    images = [image, inside]
                    buildings, obs = m._account(rows, queries, images, m._settings({}))
                    self.assertEqual([o["image_ids"] for o in obs], [["101", "102"]])
                    self.assertEqual(obs[0]["side"], "unknown")
                    summary = m._summary(queries, [], images, obs, buildings, {})
                    self.assertEqual(summary["eligible_courtyard_ids"], [B])
                    self.assertEqual(summary["eligible_courtyard_only_ids"], [])

    def test_hole_unknown_heading_panorama_and_unresolved_identity(self):
        court = frame(1, .00205, .004, 270)
        pano = frame(2, .00205, .004, 90, kind="spherical")
        result = self.capture("hole", [page(court, pano), page(),
                                       page(frame(3, heading=None), frame(4, heading=180))])
        buildings = read_json(result / "buildings.json")
        self.assertEqual([x["side"] for x in buildings[0]["links"]], ["courtyard"] * 2)
        self.assertEqual(buildings[0]["links"][1]["reason"], "panorama_nearest_boundary")
        self.assertEqual(buildings[0]["links"][0].get("side_reason"), "target_inner_ring")
        self.assertEqual([x["reason"] for x in buildings[2]["links"]],
                         ["unknown_heading", "no_forward_intersection"])
        self.assertEqual(buildings[2]["eligible_image_ids"], [])
        self.assertIsNone(read_json(result / "candidates.json")[2]["heading"])
        summary = read_json(result / "summary.json")
        self.assertEqual(summary["eligible_courtyard_only_ids"], [A])
        self.assertEqual(summary["comparison"]["mapillary"]["raw_ids"], [A, C])
        self.assertEqual(summary["comparison"]["mapillary"]["eligible_ids"], [A])
        for item in read_json(result / "candidates.json"):
            self.assertIsNone(item["assigned_registry_id"])
            self.assertIsNone(item["wall_id"])

    def test_time_evidence_and_conflicting_metadata(self):
        unknown = frame(7)
        del unknown["captured_at"]
        conflict = frame(8, heading=135)
        out = self.capture("history", [page(), page(), page(unknown, frame(8), frame(9), url=NEXT),
                                       page(conflict)], cutoff="2021-01-01T00:00:00Z")
        hits = read_json(out / "candidates.json")
        self.assertEqual([c["reason"] for c in hits],
                         ["unknown_capture", "conflicting_metadata", "first_evidence_after_cutoff"])
        self.assertEqual(len(hits[1]["source_fields"]), 2)
        self.assertEqual(len(hits[1]["links"]), 2)
        self.assertIsNone(hits[1]["heading"])
        self.assertEqual(read_json(out / "summary.json")["mapillary_status"]["partial"], 1)
        self.assertTrue(all(not c["eligible_by_cutoff"] for c in hits))
        self.assertIsNone(hits[0]["capture_precision"])
        self.assertEqual(hits[-1]["capture_precision"], "millisecond")
        self.assertIsNone(hits[-1]["published_at"])
        self.assertEqual(hits[-1]["first_known_available_at"], m.EXAMPLE_TIME)
        self.assertEqual(hits[-1]["captured_at"], "2020-01-01T00:00:00.000Z")
        reached = read_json(out / "summary.json")["comparison"]["mapillary"]
        self.assertEqual(reached["raw_ids"], [C])
        self.assertEqual(reached["eligible_ids"], [])
        inclusive = self.collect("inclusive", "--example", cutoff=m.EXAMPLE_TIME)
        self.assertEqual(read_json(inclusive / "summary.json")["available_by_cutoff_images"], 3)

    def test_auth_and_allowlist_never_persist_secrets(self):
        dangerous = {**frame(1, seq=SECRET), "thumb_256_url": "https://example.invalid/" + SECRET,
                     "headers": {"Authorization": SECRET}, "extra": SECRET}
        dangerous["geometry"]["url"] = SECRET
        bad = [frame(0), frame("1?auth=" + SECRET), frame(-1), frame(True)]
        out = self.capture("redacted", [page(), page(), page(dangerous, url=NEXT), page(*bad)])
        summary = read_json(out / "summary.json")
        self.assertEqual(summary["quarantined"], len(bad))
        self.assertEqual(summary["distinct_images"], 1)
        self.assertEqual(summary["mapillary_status"]["partial"], 1)
        self.assertIsNone(read_json(out / "candidates.json")[0]["sequence_id"])
        for path in hashes(out):
            data = (out / path).read_bytes()
            for forbidden in (b"thumb_256", b"example.invalid", b"page2",
                              b"access_token", b"OAuth "):
                self.assertNotIn(forbidden, data)
        self.unchanged_replay(out, "offline")
        with patch.dict(os.environ, MAPILLARY_ACCESS_TOKEN=""):
            self.collect("no-token", "--capture", error="requires MAPILLARY_ACCESS_TOKEN")

    def test_unsafe_paging_redirects_transport_errors_and_limits(self):
        for name, response, reason in (
                ("foreign", page(url="https://graph.mapillary.com.evil.invalid/images?after=X"),
                 "unsafe_continuation"),
                ("clear", page(url="http://graph.mapillary.com/images?after=X"),
                 "unsafe_continuation"),
                ("path", page(url=m.ENDPOINT + "/other?after=X"), "unsafe_continuation"),
                ("redirect", (302, SECRET), "redirect"), ("transport", OSError(SECRET),
                 "transport_error"), ("bad-json", (200, b"{" + SECRET.encode()), "invalid_json"),
                ("huge", (200, b" " * (m.POLICY["max_bytes"] + 10)), "too_large"),
                ("throttled", (429, {"message": SECRET}), "http_error")):
            with self.subTest(name=name):
                out = self.capture(name, [response], "--max-requests", 1)
                first = read_json(out / "query_log.json")[0]
                self.assertEqual(first["outcome"], reason)
                s = read_json(out / "summary.json")
                self.assertEqual(s["mapillary_status"]["source_unavailable"], 1)
                self.assertEqual(s["incomplete_buildings"], 3)
                self.assertIsNone(s["comparison"]["mapillary"]["fraction"])

    def test_partial_search_preserves_hits_and_replays(self):
        archive, commons = self.baselines()
        replies = [page(), page(), page(frame(1), url=NEXT), (500, {"error": SECRET})]
        result = self.capture("partial", replies, "--archive-summary", archive,
                              "--commons-run", commons)
        s = read_json(result / "summary.json")
        self.assertEqual(s["mapillary_status"]["partial"], 1)
        self.assertEqual(s["mapillary_status"]["searched_no_matches"], 2)
        self.assertEqual(s["incomplete_buildings"], 1)
        last = s["comparison"]["mapillary"]
        self.assertEqual(last["eligible_ids"], [C])
        self.assertEqual(last["new_lower_bound_ids"], [C])
        self.assertEqual(last["observed_union_count"], 3)
        for key in ("new_ids", "new_count", "union_fraction", "fraction"):
            self.assertIsNone(last[key])
        self.unchanged_replay(result, "again")

    def test_empty_budget_timeout_and_repeated_cursor(self):
        complete = self.capture("empty", [TimeoutError(SECRET), page(), page(), page()])
        s = read_json(complete / "summary.json")
        self.assertEqual(s["mapillary_status"]["searched_no_matches"], 3)
        self.assertEqual(s["comparison"]["mapillary"]["fraction"], 0)
        self.unchanged_replay(complete, "empty-replay")
        for name, replies, flags, reason in (
                ("budget", [], ["--max-requests", 0], "request_budget"),
                ("page", [page(url=NEXT)], ["--max-pages", 1, "--max-requests", 1], "page_budget"),
                ("cycle", [page(url=NEXT)] * 2, ["--max-requests", 2], "repeated_cursor"),
                ("retry", [TimeoutError(SECRET)] * 2, ["--max-requests", 2], "timeout")):
            with self.subTest(name=name):
                out = self.capture(name, replies, *flags)
                self.assertEqual(read_json(out / "query_log.json")[0]["outcome"], reason)
                self.assertTrue(read_json(out / "summary.json")["incomplete"])

    def test_replay_validates_http_counts_for_each_invocation(self):
        plan = self.collect("plan")
        example = self.collect("example", "--example")
        budget = self.capture("budget", [], "--max-requests", 0)
        self.unchanged_replay(budget, "budget-replay")
        replies = [TimeoutError(SECRET), page(), page(), page(frame(1), url=NEXT),
                   (500, {"error": SECRET})]
        capture = self.capture("capture", replies)
        replay = self.unchanged_replay(capture, "replay")
        again = self.unchanged_replay(replay, "again")
        for source in (capture, replay, again):
            summary = read_json(source / "summary.json")
            self.assertEqual(summary["requests"], 5)
            self.assertTrue(summary["incomplete"])
        bad_examples = ["missing", 999, -1, False, 0.0, "0", None]
        for source, invalid in ((plan, [1]), (example, bad_examples),
                                (budget, [1]), (capture, [0, 4, 5.0]), (replay, [5])):
            for i, value in enumerate(invalid):
                with self.subTest(source=source.name, value=value):
                    name = f"{source.name}-{i}"
                    copy = self.root / name
                    shutil.copytree(source, copy)
                    record = read_json(copy / "run.json")
                    if value == "missing":
                        del record["actual_http_requests"]
                    else:
                        record["actual_http_requests"] = value
                    write_json(copy / "run.json", record)
                    before = hashes(copy)
                    out = self.collect("bad-" + name, "--replay", copy,
                                       error="actual_http_requests")
                    self.assertEqual(hashes(copy), before)
                    self.assertFalse((out / "summary.json").exists())
                    self.assertFalse((out / "responses.json").exists())

    def test_replay_rejects_changed_missing_extra_or_wrong_evidence(self):
        frozen = self.collect("frozen", "--example")
        before = hashes(frozen)
        self.collect("cutoff", "--replay", frozen, cutoff=m.EXAMPLE_TIME, error="cutoff")
        self.collect("settings", "--replay", frozen, "--max-pages", 1, error="frozen settings")
        self.collect("frozen", "--example", error="fresh")
        self.collect("invalid-zone", cutoff="2026-12-21T00:00:00", error="time zone")
        self.collect("limit", "--limit", 0, error="limit")
        self.collect("modes", "--capture", "--example", error="not allowed")
        self.assertEqual(hashes(frozen), before)
        entry = read_json(frozen / "responses.json")[0]
        for i, name in enumerate([entry["path"], *m.OUTPUTS, "events.jsonl",
                                  "experiment_contract.json"]):
            with self.subTest(name=name):
                path = frozen / name
                data = path.read_bytes()
                path.write_bytes(data + b" ")
                self.collect(f"bad-{i}", "--replay", frozen, error="Hash mismatch")
                path.write_bytes(data)
        path = frozen / entry["path"]
        path.rename(frozen / "moved")
        self.collect("missing", "--replay", frozen, error="No such file")
        (frozen / "moved").rename(path)
        write_json(frozen / "pages/extra.json", {})
        self.collect("extra", "--replay", frozen, error="extra frozen evidence")

    def test_checked_inputs_and_frozen_baselines(self):
        archive, commons = self.baselines()
        doc = read_json(archive)
        for key, new in (("schema", "v9"), ("registry_sha256", "0" * 64),
                         ("snapshot_sha256", "a" * 64), ("as_of", m.EXAMPLE_TIME),
                         ("source_sha256", "bad"), ("buildings", {A: {}, B: {}, "other": {}})):
            with self.subTest(field=key):
                write_json(archive, {**doc, key: new})
                self.collect(key, "--archive-summary", archive, error="mismatch")
        write_json(archive, doc)
        self.collect("other-time", "--commons-run", commons, cutoff=m.EXAMPLE_TIME,
                     error="cutoff")
        other = self.root / "another"
        with redirect_stdout(io.StringIO()):
            m.geo.run(other, {}, example=True)
        self.collect("other-run", "--commons-run", commons, registry=other, error="registry")
        changed = self.collect("bound", "--example", "--archive-summary", archive)
        comparison = read_json(changed / "summary.json")["comparison"]
        self.assertIsNone(comparison["mapillary"]["new_count"])
        self.assertIsNone(comparison["mapillary"]["union_fraction"])
        write_json(archive, {**doc, "source_sha256": "a" * 64})
        self.collect("other-source", "--replay", changed, "--archive-summary", archive,
                     error="comparison evidence")
        write_json(commons / "candidates.json", [])
        self.collect("altered", "--commons-run", commons, error="Hash mismatch")
        write_json(self.registry / "inputs/area.geojson", {})
        self.collect("area", error="Hash mismatch")

    def test_unknown_prior_search_does_not_imply_new_buildings(self):
        archive, commons = self.baselines()
        doc = read_json(archive)
        doc["buildings"][C]["complete"] = False
        doc["buildings"][A]["observations"][0]["available_at"] = None
        write_json(archive, doc)
        out = self.collect("unknown", "--example", "--archive-summary", archive,
                           "--commons-run", commons)
        sources = read_json(out / "summary.json")["comparison"]
        self.assertEqual(sources["archive"]["raw_ids"], [A])
        self.assertEqual(sources["archive"]["eligible_ids"], [])
        self.assertEqual(sources["archive"]["incomplete_ids"], [C])
        self.assertEqual(sources["mapillary"]["new_lower_bound_ids"], [])
        self.assertIsNone(sources["mapillary"]["new_count"])
        self.assertIsNone(sources["mapillary"]["union_fraction"])

    def test_empty_registry_and_shared_query(self):
        paths = {key: self.root / name for key, name in
                 (("area", "area.geojson"), ("buildings", "buildings.geojson"),
                  ("snapshot", "snapshot.json"))}
        m.geo._example(paths)
        write_json(paths["area"], {"type": "Polygon", "coordinates": [
            [[1, 1], [1, 2], [2, 2], [2, 1], [1, 1]]]})
        snapshot = read_json(paths["snapshot"])
        write_json(paths["snapshot"], {**snapshot, "area_sha256": sha256(paths["area"])})
        empty = self.root / "empty"
        with redirect_stdout(io.StringIO()):
            m.geo.run(empty, paths)
        result = self.collect("empty-plan", registry=empty)
        s = read_json(result / "summary.json")
        self.assertEqual(s["buildings"], 0)
        self.assertIsNone(s["comparison"]["mapillary"]["fraction"])
        self.assertIsNone(s["verified_photo_coverage"])
        rows = read_json(self.registry / "registry.json")
        other = {**rows[0], "registry_id": "osm/way/99", "kgiop_ids": None}
        one, = m._plan([other, rows[0]], m._settings({}))
        self.assertEqual(one["registry_ids"], [A, "osm/way/99"])


class MapillaryMediaTests(unittest.TestCase):
    def setUp(self):
        self.t = MapillaryTests()
        self.t.setUp()
        self.addCleanup(self.t.doCleanups)
        self.root, self.registry = self.t.root, self.t.registry
        self.source = self.t.collect("mapillary", "--example")
        self.inputs = hashes(self.registry), hashes(self.source)
        self.addCleanup(self.assert_inputs)
        self.photo = self.root / "random-name.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (32, 18), (31, 12, 77)).save(self.photo, exif=exif)
        self.item = self.decision()
        self.flags = ["--media-file", self.photo]

    def assert_inputs(self):
        self.assertEqual(self.inputs, (hashes(self.registry), hashes(self.source)))

    def decision(self, number="201", *, source=None, path=None, **changes):
        source = source or self.source
        hit, = [h for h in read_json(source / "candidates.json") if h["image_id"] == number]
        image = "mapillary:" + number
        receipt = {"image_id": image, "representation": "thumb_1024_url", "received_at": CUTOFF,
                   "sha256": sha256(path or self.photo), "evidence": "Synthetic transfer ledger"}
        return {"schema": "geo-006-review-v1", "source_ref": sha256(source / "run.json"),
                "as_of": CUTOFF, "candidate_sha256": m.digest(hit), "image_id": image,
                "representation": "thumb_1024_url", "registry_id": C, "side": "street",
                "segment": [0, 0, 0], "wall_candidate_id": "wall-a", "analysis": "approved",
                "display": "unknown", "author": "Fixture", "attribution": "Test image",
                "reviewer": "fixture", "evidence": "Procedural view and rights",
                "receipt": receipt, **changes}

    def collect(self, name, *flags, item=None, source=None, registry=None, cutoff=CUTOFF,
                status="completed", reason=None, calls=0):
        out = self.root / name
        path = self.root / (name + "-review.json")
        write_json(path, item or self.item)
        args = ["--registry-run", registry or self.registry,
                "--mapillary-run", source or self.source,
                "--media-review", path, "--as-of", cutoff, "--out", out, *(flags or self.flags)]
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            if status == "completed":
                media.main(list(map(str, args)))
            else:
                with self.assertRaises(SystemExit) as failure:
                    media.main(list(map(str, args)))
                self.assertEqual(failure.exception.code, 3 if status == "unavailable" else 1)
        record = read_json(out / "run.json")
        events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
        self.assertEqual(record["status"], status)
        self.assertEqual(events[-1]["event_type"], status)
        self.assertEqual(record["actual_http_requests"], calls)
        for filename, checksum in record["artifact_sha256"].items():
            self.assertEqual(sha256(out / filename), checksum)
        artifacts = [p.read_bytes() for p in out.rglob("*") if p.is_file()]
        for secret in (SECRET, "signed-cdn-link", "private-error-body"):
            self.assertNotIn(secret, stdout.getvalue() + stderr.getvalue())
            for blob in artifacts:
                self.assertNotIn(secret.encode(), blob)
        if status != "completed":
            self.assertFalse((out / "media.json").exists())
            self.assertFalse((out / "media").exists())
        if status == "failed":
            if reason:
                self.assertEqual(record["error"], reason)
            return out
        summary = read_json(out / "summary.json")
        self.assertEqual(summary, json.loads(stdout.getvalue()))
        self.assertEqual(summary, events[-1]["summary"])
        self.assertEqual(summary["actual_http_requests"], calls)
        self.assertEqual(record["input_sha256"]["mapillary"],
                         sha256((source or self.source) / "run.json"))
        self.assertIsNone(summary["verified_photo_coverage"])
        self.assertIsNone(summary["verified_wall_coverage"])
        if reason:
            self.assertIn(reason, summary["reasons"])
        return out

    def read_media(self, name, folder, *, source=None):
        out = self.root / name
        baseline = hashes(folder)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            media.review.main(list(map(str, [
                "--registry-run", self.registry, "--mapillary-run", source or self.source,
                "--as-of", CUTOFF, "--media-manifest", folder / "media.json",
                "--media-root", folder / "media", "--out", out])))
        self.assertEqual(hashes(folder), baseline)
        run = read_json(out / "run.json")
        self.assertEqual(run["actual_http_requests"], 0)
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["summary"]["stages"]["confirmed"]["count"], 0)
        self.assertIsNone(run["summary"]["verified_photo_coverage"])
        self.assertIsNone(run["summary"]["verified_wall_coverage"])
        return out

    def check_chain(self, original, item):
        runs = [original]
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(media.http.client, "HTTPSConnection") as http:
            for name, stamp in (("replay", "2026-12-23T09:00:00.000001Z"),
                                ("again", "2026-12-23T10:00:00Z")):
                parent = runs[-1]
                before = hashes(parent)
                with patch.object(m.commons, "_now", return_value=stamp):
                    run = self.collect(name, "--media-replay", parent, item=item)
                self.assertEqual(hashes(parent), before)
                record = read_json(run / "run.json")
                log = (run / "events.jsonl").read_text().splitlines()
                events = [json.loads(line) for line in log]
                verified, = [e for e in events if e["event_type"] == "file_verified"]
                for entry in (record, verified):
                    self.assertEqual(entry["replay_run_sha256"], sha256(parent / "run.json"))
                    self.assertEqual(entry["replayed_at"], stamp)
                runs.append(run)
            http.assert_not_called()
        outputs = [self.read_media(f"read-{d.name}", d) for d in runs]
        for run, checked in zip(runs, outputs):
            for filename in ("media.json", "provenance.json", "rights.json"):
                self.assertEqual((run / filename).read_bytes(), (original / filename).read_bytes())
            row, = read_json(run / "media.json")["observations"]
            self.assertEqual(row["image_id"], "mapillary:201")
            self.assertEqual(row["source_ref"], sha256(self.source / "run.json"))
            self.assertEqual((run / "media" / row["path"]).read_bytes(), self.photo.read_bytes())
            self.assertEqual(row["sha256"], sha256(self.photo))
            for filename in ("observations.json", "pairs.json", "review.json", "summary.json"):
                self.assertEqual((checked / filename).read_bytes(),
                                 (outputs[0] / filename).read_bytes())
            self.assertEqual(read_json(checked / "pairs.json")["pairs"], [])
            summary = read_json(checked / "summary.json")
            self.assertEqual(summary["stages"]["approved_media"]["ids"], [C])
        return runs

    def test_one_thumbnail_and_exact_offline_replay(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(media.http.client, "HTTPSConnection") as http:
            local = self.collect("import")
            http.assert_not_called()
        for run in self.check_chain(local, self.item):
            summary = read_json(run / "summary.json")
            self.assertEqual((run / "summary.json").read_bytes(),
                             (local / "summary.json").read_bytes())
            self.assertEqual([summary[k] for k in ("candidate_ids", "selected_ids", "unique_files",
                                                   "passes", "distinct_dates", "buildings",
                                                   "pairs", "public_display_approvals")],
                             [3, 1, 1, 1, 1, 1, 0, 0])
            self.assertIn("one_year_only", summary["pair_reasons"])
            proof = read_json(run / "provenance.json")
            self.assertEqual(proof["captured_at"], "2020-01-01T00:00:00.000Z")
            self.assertEqual(proof["metadata_available_at"], m.EXAMPLE_TIME)
            self.assertEqual(proof["receipt"], self.item["receipt"])
            self.assertEqual((proof["file"]["width"], proof["file"]["height"]), (32, 18))
            rows = read_json(self.registry / "registry.json")
            self.assertEqual(proof["split"], rows[2]["split"])

    def reject_changed_record(self, parent, name, field, value, item=None):
        copy = shutil.copytree(parent, self.root / ("copy-" + name))
        record = read_json(copy / "run.json")
        if value is ...:
            del record[field]
        else:
            record[field] = value
        write_json(copy / "run.json", record)
        with patch.object(media.http.client, "HTTPSConnection") as http:
            self.collect("reject-" + name, "--media-replay", copy, item=item, status="failed")
            http.assert_not_called()

    def test_replay_rejects_changed_parent_hash_or_time(self):
        original = self.collect("r0")
        first = self.collect("r1", "--media-replay", original)
        before = hashes(original), hashes(first)
        self.collect("r2", "--media-replay", first)
        for field, variants in (
                ("replay_run_sha256", (..., None, "invalid", sha256(first / "run.json"))),
                ("replayed_at", (..., None, "2026-02-30T00:00:00Z", "2026-12-23T12:00:00",
                                 "2026-12-24T12:00:00Z"))):
            for i, value in enumerate(variants):
                with self.subTest(field=field, value=value):
                    self.reject_changed_record(first, f"{field}-{i}", field, value)
        self.collect("retry", "--media-replay", first)
        self.assertEqual((hashes(original), hashes(first)), before)

    def test_acquisition_rejects_replay_metadata(self):
        local = self.collect("import")
        fetched = self.fetch("fetch", [self.response(self.provider()),
                                       self.response(self.photo.read_bytes(), "image/jpeg")])
        for run, item in ((local, self.item), (fetched, self.fetch_review())):
            for field, value in (("replayed_at", CUTOFF), ("replay_run_sha256", "a" * 64)):
                with self.subTest(mode=run.name, field=field):
                    self.reject_changed_record(run, f"{run.name}-{field}", field, value, item)

    def test_one_pass_then_independent_early_photo(self):
        from tests.test_2026_12_21_geo_review import make_control

        first = self.collect("first")
        path = self.root / "second.png"
        Image.new("RGB", (12, 8), (1, 2, 3)).save(path)
        second = self.collect("second", "--media-file", path, item=self.decision("202", path=path))
        combined = self.root / "combined"
        target = combined / "media"
        target.mkdir(parents=True)
        doc = read_json(first / "media.json")
        doc["observations"].extend(read_json(second / "media.json")["observations"])
        for folder, row in zip((first, second), doc["observations"]):
            shutil.copyfile(folder / "media" / row["path"], target / row["path"])
        self.assertEqual(len({row["group_id"] for row in doc["observations"]}), 1)
        write_json(combined / "media.json", doc)
        one = self.read_media("one-pass", combined)
        self.assertEqual(read_json(one / "pairs.json")["pairs"], [])
        self.assertIn("same_pass", read_json(one / "review.json")["buildings"][2]["reasons"])

        with redirect_stdout(io.StringIO()):
            early = make_control(self.root / "control")["observations"][0]
        extended = self.root / "extended"
        shutil.copytree(combined, extended)
        shutil.copyfile(self.root / "control/media" / early["path"],
                        extended / "media" / early["path"])
        doc["observations"].append(dict(early, registry_id=C, side="street"))
        write_json(extended / "media.json", doc)
        both = self.read_media("two-dates", extended)
        pair, = read_json(both / "pairs.json")["pairs"]
        self.assertEqual(pair["reference"]["image_id"], "local:early")
        self.assertEqual(pair["source"]["image_id"], "mapillary:201")
        self.assertEqual(read_json(both / "review.json")["pairs"][0]["decision"], "pending")

    def test_pixel_receipt_cutoff_is_independent_of_metadata(self):
        for name, stamp, allowed in (("before", "2026-12-20T18:59:59.999999-05:00", 1),
                                     ("exact", "2026-12-21T03:00:00+03:00", 1),
                                     ("late", "2026-12-21T00:00:00.000001Z", 0)):
            with self.subTest(name=name):
                item = dict(self.item, receipt=dict(self.item["receipt"], received_at=stamp))
                reason = None if allowed else "file_after_cutoff"
                out = self.collect(name, item=item, reason=reason)
                summary = read_json(out / "summary.json")
                self.assertEqual(summary["approved_files"], allowed)
                self.assertEqual(summary["temporal_scope"],
                                 "causal" if allowed else "retrospective_only")
                self.assertEqual(len(hashes(out / "media")), allowed)
                checked = self.read_media("read-" + name, out)
                stage = read_json(checked / "summary.json")["stages"]["approved_media"]
                self.assertEqual(stage["count"], allowed)
                self.assertEqual(read_json(checked / "pairs.json")["pairs"], [])
                group, = [o for o in read_json(checked / "observations.json")
                          if o["registry_ids"] == [C]]
                self.assertEqual(group["side"], "street")

    def test_analysis_and_display_require_distinct_permissions(self):
        with patch.dict(os.environ, MAPILLARY_ACCESS_TOKEN=SECRET), \
                patch.object(media.http.client, "HTTPSConnection") as http, \
                patch.object(media, "_read_bytes") as read:
            for flag, decision in (("unknown", "pending"), ("denied", "excluded")):
                for name, mode, review in (("file", self.flags, self.item),
                                           ("fetch", ["--fetch-media"], self.fetch_review())):
                    item = dict(review, analysis=flag, display="approved")
                    out = self.collect(f"{flag}-{name}", *mode, item=item,
                                       reason="analysis_" + flag)
                    rights = read_json(out / "rights.json")
                    self.assertEqual(rights["decision"], decision)
                    self.assertFalse(rights["public_display"])
                    self.assertEqual(read_json(out / "media.json")["observations"], [])
                    self.assertEqual(hashes(out / "media"), {})
            read.assert_not_called()
            http.assert_not_called()
        out = self.collect("display", item=dict(self.item, display="approved"))
        self.assertTrue(read_json(out / "rights.json")["public_display"])

    def test_review_receipt_and_view_substitutions(self):
        cases = [{"image_id": "mapillary:202"}, {"registry_id": B}, {"source_ref": "a" * 64},
                 {"candidate_sha256": "b" * 64}, {"representation": "thumb_original_url"},
                 {"as_of": m.EXAMPLE_TIME}, {"segment": [0, 0, 1]}, {"side": "courtyard"},
                 {"receipt": None}, {"reviewer": ""}]
        for fields in ({"image_id": "mapillary:202"}, {"representation": "thumb_2048_url"},
                       {"sha256": "c" * 64}, {"received_at": "2019-01-01T00:00:00Z"},
                       {"received_at": "2026-12-21"}, {"evidence": ""}):
            cases.append({"receipt": dict(self.item["receipt"], **fields)})
        for i, changes in enumerate(cases):
            with self.subTest(changes=changes):
                self.collect(f"invalid-{i}", item={**self.item, **changes}, status="failed")
        self.collect("cutoff", cutoff=m.EXAMPLE_TIME, status="failed")
        other = self.t.collect("same-frames", "--replay", self.source)
        self.collect("wrong-run", source=other, status="failed",
                     reason="source_or_cutoff_mismatch")

    def test_damaged_inputs_and_media_never_fall_back(self):
        from tests.test_2026_12_18_geo_commons import reindex

        original = self.collect("original")
        saved = hashes(original)
        with patch.object(media.http.client, "HTTPSConnection") as http:
            for name in ("bytes", "path", "side", "receipt", "link", "journal"):
                folder = self.root / name
                shutil.copytree(original, folder)
                manifest = read_json(folder / "media.json")
                row, = manifest["observations"]
                file = folder / "media" / row["path"]
                if name == "bytes":
                    file.write_bytes(b"corrupt")
                elif name == "link":
                    file.unlink()
                    file.symlink_to(self.photo)
                elif name == "journal":
                    (folder / "events.jsonl").write_bytes(b"")
                elif name == "receipt":
                    proof = read_json(folder / "provenance.json")
                    proof["receipt"]["received_at"] = m.EXAMPLE_TIME
                    reindex(folder, "provenance.json", proof)
                else:
                    row[name] = "../random-name.jpg" if name == "path" else "courtyard"
                    reindex(folder, "media.json", manifest)
                with self.subTest(name=name):
                    self.collect("reject-" + name, "--media-replay", folder, status="failed")
            self.collect("changed", "--media-replay", original, status="failed",
                         item=dict(self.item, reviewer="other"))
            damaged = self.root / "damaged"
            shutil.copytree(self.source, damaged)
            next((damaged / "pages").iterdir()).write_bytes(b"{}")
            self.collect("broken", source=damaged, status="failed")
            self.collect("retry", "--media-replay", original)
            http.assert_not_called()
        self.assertEqual(hashes(original), saved)

    def test_partial_search_keeps_lower_bounds(self):
        original = self.t.capture("partial", [page(), page(), page(frame(201), url=NEXT),
                                              (500, {"error": SECRET})])
        before = hashes(original)
        out = self.collect("one", source=original, item=self.decision(source=original))
        summary = read_json(out / "summary.json")
        self.assertTrue(summary["counts_are_lower_bounds"])
        self.assertEqual(summary["mapillary_candidates"]["incomplete_ids"], [C])
        self.assertIsNone(summary["mapillary_candidates"]["fraction"])
        checked = self.read_media("read", out, source=original)
        self.assertEqual(read_json(checked / "summary.json")["comparison"]["mapillary"],
                         summary["mapillary_candidates"])
        self.assertEqual(hashes(original), before)

    def fetch_review(self):
        return dict(self.item, receipt=None,
                    fetch={"access": "approved", "storage": "approved",
                           "access_evidence": "Synthetic application approval A-01",
                           "storage_evidence": "Synthetic permission to retain thumbnail 201 S-01"})

    def test_fetch_requires_explicit_permissions_and_evidence(self):
        item = self.fetch_review()
        valid = item["fetch"]
        cases = [
            {"access": "denied", "storage": "unknown"},
            {"access": "Synthetic app", "storage": "Test storage permission"},
            {"access": "<основание доступа>", "storage": "<основание хранения>"},
            {"access": "approved", "storage": "approved"},
            None,
        ]
        for key in ("access", "storage", "access_evidence", "storage_evidence"):
            cases.append({k: v for k, v in valid.items() if k != key})
            if key in ("access", "storage"):
                invalid = ("denied", "unknown", "Approved", True)
            else:
                invalid = ("", "   ", "<основание>", "TBD", "https://example.invalid", "a\nb")
            cases.extend({**valid, key: value} for value in invalid)
        with patch.dict(os.environ, MAPILLARY_ACCESS_TOKEN=SECRET):
            for i, permission in enumerate(cases):
                with self.subTest(fetch=permission), \
                        patch.object(media.http.client, "HTTPSConnection") as http:
                    http.return_value.getresponse.return_value = self.response({}, status=403)
                    self.collect(f"unverified-{i}", "--fetch-media",
                                 item=dict(item, fetch=permission), status="unavailable",
                                 reason="access_or_storage_unverified")
                    http.assert_not_called()
            with patch.object(media.http.client, "HTTPSConnection") as http:
                self.collect("malformed", "--fetch-media", status="failed",
                             item=dict(item, fetch=dict(valid, extra="unexpected")))
                http.assert_not_called()

    def provider(self):
        return {**frame(201, x=.0084), "thumb_1024_url":
                "https://scontent-test.xx.fbcdn.net/m1/v/thumb.jpg?sig=signed-cdn-link"}

    def response(self, data, mime="application/json", status=200, size=None):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        reply = Mock(status=status)
        reply.read.side_effect = lambda n: data[:n]
        length = len(data) if size is None else size
        reply.getheader.side_effect = {"Content-Type": mime, "Content-Length": str(length)}.get
        return reply

    def fetch(self, name, replies, *, received=CUTOFF, **expected):
        requests = []

        def request(method, target, headers):
            self.assertEqual(method, "GET")
            self.assertNotIn(SECRET, target)
            if not requests:
                self.assertEqual(urlsplit(target).path, "/201")
                self.assertEqual(headers["Authorization"], "OAuth " + SECRET)
                self.assertEqual(parse_qs(urlsplit(target).query),
                                 {"fields": [",".join([*m.FIELDS, "thumb_1024_url"])]})
            else:
                self.assertNotIn("Authorization", headers)
                self.assertNotIn(SECRET, str(headers))
                self.assertEqual(target, "/m1/v/thumb.jpg?sig=signed-cdn-link")
            requests.append(target)

        with patch.dict(os.environ, MAPILLARY_ACCESS_TOKEN=SECRET), \
                patch.object(m.commons, "_now", return_value=received), \
                patch.object(media.http.client, "HTTPSConnection") as http:
            http.return_value.request.side_effect = request
            http.return_value.getresponse.side_effect = replies
            out = self.collect(name, "--fetch-media", item=self.fetch_review(),
                               calls=len(replies), **expected)
            self.assertEqual([call.args[0] for call in http.call_args_list],
                             ["graph.mapillary.com", "scontent-test.xx.fbcdn.net"][:len(replies)])
        self.assertEqual(len(requests), len(replies))
        return out

    def test_two_mocked_requests_then_secret_free_replay(self):
        graph = self.response(self.provider())
        thumbnail = self.response(self.photo.read_bytes(), "image/jpeg")
        out = self.fetch("fetch", [graph, thumbnail])
        self.assertEqual(read_json(out / "summary.json")["decision"], "approved")
        self.check_chain(out, self.fetch_review())
        late = self.fetch("late", [graph, thumbnail], received="2026-12-21T00:00:00.000001Z",
                          reason="file_after_cutoff")
        self.assertEqual(hashes(late / "media"), {})
        self.assertEqual(read_json(late / "media.json")["observations"], [])

    def test_provider_unavailable_denied_and_empty_are_distinct(self):
        with patch.dict(os.environ, {"MAPILLARY_ACCESS_TOKEN": ""}), \
                patch.object(media.http.client, "HTTPSConnection") as http:
            self.collect("no-access", "--fetch-media", item=self.fetch_review(),
                         status="unavailable", reason="access_unavailable")
            self.collect("no-storage", "--fetch-media", item=dict(self.item, receipt=None),
                         status="unavailable", reason="access_or_storage_unverified")
            http.assert_not_called()
        for name, responses in (
                ("provider_denied", [self.response(b"private-error-body", status=403)]),
                ("provider_error", [self.response(self.provider()),
                                    self.response(b"private-error-body", status=503)]),
                ("empty_result", [self.response({})]),
                ("transport_unavailable", [TimeoutError("private-error-body " + SECRET)])):
            with self.subTest(name=name):
                self.fetch(name, responses, status="unavailable", reason=name)

    def test_no_redirects_foreign_hosts_inconsistent_metadata_or_bad_pixels(self):
        raw = self.photo.read_bytes()
        row = self.provider()
        cases = [[self.response(dict(row, id="202"))],
                 [self.response(dict(row, captured_at=1))],
                 [self.response(dict(row, compass_angle=90))],
                 [self.response(row, status=302)]]
        for url in ("http://scontent-test.xx.fbcdn.net/m1/v/thumb",
                    "https://scontent-test.xx.fbcdn.net.evil.invalid/m1/v/thumb",
                    "https://user@scontent-test.xx.fbcdn.net/m1/v/thumb",
                    row["thumb_1024_url"] + "&access_token=" + SECRET):
            cases.append([self.response(dict(row, thumb_1024_url=url))])
        for thumb in (self.response(raw, status=301), self.response(raw, "text/html"),
                      self.response(raw, "image/jpeg", size=media.MAX_BYTES + 1),
                      self.response(raw, "image/jpeg", size=len(raw) + 1),
                      self.response(b"not an image", "image/jpeg"),
                      self.response(raw, "image/png")):
            cases.append([self.response(row), thumb])
        for index, replies in enumerate(cases):
            with self.subTest(index=index):
                self.fetch(f"bad-{index}", replies, status="failed")
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
            media.main(["--token", SECRET])
        self.assertNotIn(SECRET, stderr.getvalue())

    def test_late_hint_does_not_change_pass_side(self):
        from tests.test_2026_12_21_geo_review import ReviewTests

        controls = ReviewTests()
        controls.setUp()
        self.addCleanup(controls.doCleanups)
        inside, outside = controls._courtyard_boundary()
        for name, stamp, side in (("late", "2026-12-21T00:00:00.000001Z", "courtyard"),
                                  ("exact", CUTOFF, "unknown")):
            source = controls._boundary_pass(name, inside, page(outside), stamp)
            item = self.decision("101", source=source, registry_id=B, side=side)
            out = self.collect(name, source=source, registry=controls.registry, item=item)
            proof = read_json(out / "provenance.json")
            self.assertEqual(proof["side"], side)
            self.assertEqual(proof["segment"], [0, 0, 0])
            summary = read_json(out / "summary.json")
            self.assertEqual(summary["approved_files"], int(name == "late"))

    def test_offline_commons_pair_does_not_depend_on_mapillary_access(self):
        from tests.test_2026_12_18_geo_commons import CommonsTests

        t = CommonsTests()
        t.setUp()
        self.addCleanup(t.doCleanups)
        with patch.object(media.http.client, "HTTPSConnection") as http:
            self.collect("unavailable", "--fetch-media", item=dict(self.item, receipt=None),
                         status="unavailable", reason="access_or_storage_unverified")
            t.freeze()
            approved = t.media("local")
            out = t.into_geo004(t.with_later_photo(approved))
            http.assert_not_called()
        pair, = read_json(out / "pairs.json")["pairs"]
        self.assertEqual(pair["reference"]["image_id"], "commons:" + t.selected["candidate_id"])
        self.assertEqual(pair["source"]["image_id"], "local:later")
        self.assertEqual(read_json(out / "review.json")["pairs"][0]["decision"], "pending")
        summary = read_json(out / "summary.json")
        self.assertIsNone(summary["comparison"]["mapillary"])
        self.assertEqual(summary["stages"]["confirmed"]["count"], 0)

    def test_ambiguous_building_and_late_metadata_stay_pending(self):
        common = frame(201, .0035, .0025, kind="spherical")
        source = self.t.capture("shared", [page(common), page(common), page()],
                                "--padding-m", "80")
        groups = read_json(source / "observations.json")
        self.assertEqual({g["registry_id"] for g in groups}, {A, B})
        b, = [g for g in groups if g["registry_id"] == B]
        item = self.decision(source=source, registry_id=B, segment=b["segment"], side=b["side"])
        held = self.collect("held", "--media-file", "absent", source=source, item=item,
                            reason="ambiguous_building")
        self.assertEqual(read_json(held / "summary.json")["decision"], "pending")
        self.assertFalse(hashes(held / "media"))

        earlier = "2026-12-20T09:59:59.999999Z"
        late = self.t.collect("metadata-late", "--example", cutoff=earlier)
        item = self.decision(source=late, as_of=earlier, side="unknown")
        out = self.collect("causal", "--media-file", "absent", cutoff=earlier,
                           source=late, item=item, reason="first_evidence_after_cutoff")
        self.assertEqual(read_json(out / "media.json")["observations"], [])

    def test_decoding_and_fresh_output_are_required(self):
        for name, mode, size in (("greyscale", "L", (8, 4)), ("large", "RGB", (1025, 2))):
            file = self.root / (name + ".png")
            Image.new(mode, size).save(file)
            self.collect(name, "--media-file", file, item=self.decision(path=file),
                         status="failed", reason="invalid_image")
        out = self.collect("valid")
        snapshot = hashes(out)
        args = ["--registry-run", self.registry, "--mapillary-run", self.source,
                "--as-of", CUTOFF, "--media-review", self.root / "valid-review.json",
                "--media-file", self.photo]
        for destination in (out, self.source / "child", self.registry / "child"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                media.main(list(map(str, [*args, "--out", destination])))
            self.assertEqual(error.exception.code, 2)
        self.assertEqual(snapshot, hashes(out))


if __name__ == "__main__":
    unittest.main()
