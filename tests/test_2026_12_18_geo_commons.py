"""Synthetic GEO-002 contract tests. No socket connection or DNS resolution allowed."""
import copy
import hashlib
import importlib
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from facade_change.io import read_json, sha256, write_json

commons = importlib.import_module("facade_change.2026-12-18_geo_commons")
geo = importlib.import_module("facade_change.2026-12-17_geo_import")
AS_OF = "2026-12-17T23:59:59Z"
CORNER, COURT, NEXT = "osm/relation/10", "osm/way/11", "osm/way/12"
EXAMPLE = commons._example
review = importlib.import_module("facade_change.2026-12-21_geo_review")
MEDIA_TIME = "2026-12-21T00:00:00Z"
LATE_HIT = "2026-12-21T00:00:00.000001Z"
ORIGINAL = "https://upload.wikimedia.org/wikipedia/commons/a/ab/Synthetic_A.png"
AGENT = "FacadeTest/1.0 (test@example.invalid)"


def original_png():
    image = Image.new("RGB", (8, 6))
    image.putdata([(5 * i, 255 - 3 * i, i) for i in range(48)])
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def response(data, status=200, mime="image/png", **headers):
    result = Mock(status=status)
    result.getheader.side_effect = {"Content-Type": mime, **headers}.get
    result.read1.side_effect = io.BytesIO(data).read
    return result


def reply(data):
    return commons.Reply(json.dumps(data).encode(), commons.EXAMPLE_TIME)


def continued_a(*pages):
    """Override A's imageinfo on successive pages. None simulates a missing page."""
    def respond(params, key, attempt):
        original = EXAMPLE(params, key, attempt)
        if params.get("pageids") != 101 or "imageinfo" not in params.get("prop", ""):
            return original
        index = int(params.get("iicontinue", 0))
        if pages[index] is None:
            return reply({"query": {"pages": []}})
        data = json.loads(original.body)
        page = data["query"]["pages"][0]
        changes = dict(pages[index])
        page["title"] = changes.pop("title", page["title"])
        page["imageinfo"][0].update(changes)
        if index + 1 < len(pages):
            data["continue"] = {"continue": "||", "iicontinue": str(index + 1)}
        return reply(data)

    return respond


def neighbour_search(*pages, partial=False):
    """Give each search response for NEXT its own receipt time and optional file."""
    titles = {101: "File:Synthetic A.png", 202: "File:Synthetic B.jpg", 303: "File:Other.jpg"}

    def wrap(transport):
        now = commons.EXAMPLE_TIME

        def respond(params, key, attempt):
            nonlocal now
            if params.get("srsearch") == "First St 3":
                index = params.get("sroffset", 0)
                now, number = pages[index]
                hits = [] if number is None else [
                    {"pageid": number, "ns": 6, "title": titles[number]}]
                data = {"query": {"search": hits}}
                if index + 1 < len(pages):
                    data["continue"] = {"sroffset": index + 1, "continue": "-||"}
                elif partial:
                    data["warnings"] = {"search": "Incomplete results"}
            elif params.get("pageids") == 303:
                # First imageinfo arrives after the search continuation.
                info = {"sha1": "c" * 40, "timestamp": "2020-01-01T00:00:00Z"}
                data = {"query": {"pages": [{"pageid": 303, "ns": 6, "title": titles[303],
                                             "imageinfo": [info]}]}}
            else:
                return commons.Reply(transport(params, key, attempt).body, now)
            return commons.Reply(json.dumps(data).encode(), now)

        return respond
    return wrap


def timed_page(kind, stamp):
    """Time a second discovery hit or imageinfo page, then keep that receipt clock."""
    if kind == "owner":
        return neighbour_search((stamp, 101))

    def wrap(transport):
        now = commons.EXAMPLE_TIME

        def respond(params, key, attempt):
            nonlocal now
            body = transport(params, key, attempt).body
            if kind == "repeat" and params.get("srsearch") == "Second St 2":
                if "sroffset" in params:
                    now = stamp
                else:
                    page = json.loads(body)
                    page["continue"] = {"sroffset": 1, "continue": "-||"}
                    body = json.dumps(page).encode()
            elif "iicontinue" in params:
                now = stamp
            return commons.Reply(body, now)

        return respond
    return wrap


def hashes(root):
    return {p.relative_to(root): sha256(p) for p in root.rglob("*") if p.is_file()}


def reindex(root, name, value):
    """Keep the artifact index and event consistent to exercise semantic validation."""
    write_json(root / name, value)
    record = read_json(root / "run.json")
    checksum = sha256(root / name)
    log = root / "events.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines()]
    for entry in events:
        if entry.get("path") == name:
            entry["sha256"] = checksum
    log.write_text("".join(json.dumps(e) + "\n" for e in events))
    record["artifact_sha256"].update({name: checksum, "events.jsonl": sha256(log)})
    write_json(root / "run.json", record)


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

    def freeze(self, name="commons", *, data=None, cutoff=MEDIA_TIME, changes=None,
               extra=(), transport=None, proof=None, capture=False):
        self.cutoff = cutoff
        self.data = original_png() if data is None else data
        self.file = self.root / (name + ".png")
        self.file.write_bytes(self.data)
        info = {"title": "File:Synthetic A.png", "sha1": hashlib.sha1(self.data).hexdigest(),
                "url": ORIGINAL, "mime": "image/png", "width": 8, "height": 6,
                "size": len(self.data), **(changes or {})}
        fixture = continued_a(info, *({**info, **item} for item in extra))
        hints = copy.deepcopy(commons.EXAMPLE_HINTS)
        if proof:
            hints[CORNER]["availability"][0].update(sha1=info["sha1"], available_at=proof)
        else:
            hints[CORNER].pop("availability")
        path = self.root / (name + "-hints.json")
        write_json(path, hints)
        fixture = transport(fixture) if transport else fixture
        flags = ["--as-of", cutoff, "--hints", str(path)]
        if capture:
            with patch.object(commons.Capture, "__call__", side_effect=fixture), \
                    patch.object(commons, "_now", return_value=commons.EXAMPLE_TIME):
                self.source = self.collect(name, "--capture", "--user-agent", AGENT, *flags)
        else:
            self.source = self.collect(name, "--example", *flags, fixture=fixture)
        candidates = read_json(self.source / "candidates.json")
        self.selected = next(c for c in candidates if c["page_id"] == 101
                             and c["version_timestamp"] == info.get(
                                 "timestamp", "2021-05-01T08:00:00Z"))
        self.approval = {
            "schema": "geo-005-review-v1", "purpose": "geo-004", "reviewer": "fixture",
            "source_ref": sha256(self.source / "run.json"),
            **{k: self.selected[k] for k in (
                "candidate_id", "page_id", "version_timestamp", "reported_sha1")},
            "registry_id": CORNER, "side": "courtyard", "segment": [0, 1, 0],
            "wall_candidate_id": "wall-a", "evidence": "Synthetic view and rights record",
            "analysis": "approved", "display": "unknown"}

    def media(self, name, *flags, error=None, **changes):
        path = self.root / (name + "-review.json")
        write_json(path, {**self.approval, **changes})
        out = self.collect(name, "--as-of", self.cutoff, "--media-from", str(self.source),
                           "--media-review", str(path),
                           *map(str, flags or ("--media-file", self.file)), error=error)
        if error:
            self.assertFalse((out / "media.json").exists())
            self.assertFalse(list((out / "media").glob("*")))
        else:
            self.assertEqual(out.stat().st_mode & 0o077, 0)
            self.assert_ledger(out)
        return out

    def assert_ledger(self, root):
        record = read_json(root / "run.json")
        events = (root / "events.jsonl").read_text().splitlines()
        self.assertEqual(json.loads(events[-1])["event_type"], "completed")
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["input_sha256"]["commons"], sha256(self.source / "run.json"))
        for path, checksum in record["artifact_sha256"].items():
            self.assertEqual(sha256(root / path), checksum)

    def into_geo004(self, media, *flags, name=None, error=None):
        default = "metadata-only" if media is None else "review-" + media.name
        out = self.root / (name or default)
        args = ["--registry-run", self.parent, "--as-of", self.cutoff,
                "--commons-run", self.source, "--out", out, *flags]
        if media is not None:
            args.extend(["--media-manifest", media / "media.json",
                         "--media-root", media / "media"])
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            if error:
                with self.assertRaises(SystemExit) as failure:
                    review.main(list(map(str, args)))
                self.assertEqual(failure.exception.code, 1)
                record = read_json(out / "run.json")
                self.assertIn(error, record["error"])
                self.assertEqual(record["status"], "failed")
                events = (out / "events.jsonl").read_bytes().splitlines()
                self.assertEqual(json.loads(events[-1])["event_type"], "failed")
                for filename in ("observations.json", "pairs.json", "review.json", "summary.json"):
                    self.assertFalse((out / filename).exists())
                return out
            review.main(list(map(str, args)))
        self.assert_ledger(out)
        self.assertEqual(read_json(out / "run.json")["actual_http_requests"], 0)
        return out

    def mapillary_example(self, *, with_commons=False):
        buildings = {k: {"complete": True, "observations": []} for k in (CORNER, COURT, NEXT)}
        buildings[CORNER]["observations"].append({
            "id": "local-1", "captured_at": "2016-03-01T00:00:00Z",
            "available_at": "2017-01-01T00:00:00Z"})
        archive = self.root / "archive.json"
        write_json(archive, {
            "schema": "geo-003-archive-v1", "as_of": MEDIA_TIME, "source_sha256": "b" * 64,
            "registry_sha256": sha256(self.parent / "registry.json"),
            "snapshot_sha256": sha256(self.parent / "inputs/snapshot.json"),
            "buildings": buildings})
        out = self.root / "mapillary"
        args = ["--registry-run", self.parent, "--as-of", MEDIA_TIME, "--example",
                "--archive-summary", archive, "--out", out]
        if with_commons:
            args.extend(["--commons-run", self.source])
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            review.mp.main(list(map(str, args)))
        self.assertEqual(read_json(out / "run.json")["actual_http_requests"], 0)
        return out

    def review_sources(self, name, example, *, approved=True):
        inputs = (self.parent, self.source, example)
        before = [hashes(path) for path in inputs]
        local = self.media(name + "-import")
        frozen = hashes(local)
        self.assertEqual(read_json(local / "summary.json")["decision"],
                         "approved" if approved else "pending")
        out = self.into_geo004(local, "--mapillary-run", example)
        if approved:
            replay = self.media(name + "-replay", "--media-replay", local)
            self.assertEqual((local / "media.json").read_bytes(),
                             (replay / "media.json").read_bytes())
            saved = hashes(replay)
            again = self.into_geo004(replay, "--mapillary-run", example)
            for path in ("summary.json", "observations.json", "pairs.json", "review.json"):
                self.assertEqual((out / path).read_bytes(), (again / path).read_bytes())
            self.assertEqual(hashes(replay), saved)
        else:
            self.media(name + "-replay", "--media-replay", local,
                       error="Replay requires the same approved review")
        self.assertEqual(hashes(local), frozen)
        self.assertEqual([hashes(path) for path in inputs], before)
        page, = [o for o in read_json(out / "observations.json")
                 if o["group_id"] == "commons:" + self.selected["candidate_id"]]
        self.assertEqual(page["registry_ids"], [CORNER] if approved else [CORNER, NEXT])
        self.assertEqual(page["provenance"]["queries"], self.selected["reasons"])
        result = read_json(out / "summary.json")
        self.assertEqual(result["stages"]["approved_media"]["ids"], [CORNER] if approved else [])
        self.assertEqual(result["stages"]["confirmed"]["count"], 0)
        self.assertIsNone(result["verified_photo_coverage"])
        self.assertIsNone(result["verified_wall_coverage"])
        self.assertEqual(result["comparison"]["commons"]["input_sha256"],
                         sha256(self.source / "run.json"))
        return out

    def with_later_photo(self, media):
        folder = self.root / ("two-" + media.name)
        shutil.copytree(media / "media", folder / "media")
        doc = read_json(media / "media.json")
        path = folder / "media" / "2026-12-22-other.png"
        Image.new("RGB", (8, 6), (17, 23, 43)).save(path)
        doc["observations"].append(dict(
            image_id="local:later", group_id="local-pass", source_ref="fixture/later",
            registry_id=CORNER, side="courtyard", segment=[0, 1, 0],
            wall_candidate_id="wall-a", rights="approved", path=path.name,
            sha256=sha256(path), captured_at="2023-04-01T00:00:00Z",
            available_at="2023-04-02T00:00:00Z"))
        write_json(folder / "media.json", doc)
        return folder

    def assert_single_commons_view(self, media):
        single = self.into_geo004(media)
        report = read_json(single / "summary.json")
        self.assertEqual(report["pairs"], 0)
        approved = report["stages"]["approved_media"]
        self.assertEqual(approved["ids"], [CORNER])
        self.assertEqual(approved["courtyard"], [CORNER])
        obs, = [o for o in read_json(single / "observations.json")
                if o["group_id"] == "commons:" + self.selected["candidate_id"]]
        self.assertEqual(obs["registry_ids"], [CORNER])
        self.assertEqual(obs["provenance"]["queries"], self.selected["reasons"])
        self.assertEqual(obs["provenance"]["requests"], self.selected["metadata_requests"])
        frame, = obs["frames"]
        self.assertEqual(frame["source_ref"], sha256(self.source / "run.json"))
        self.assertEqual(frame["warnings"], self.selected["warnings"])
        self.assertNotIn("conflicting_metadata", obs["reasons"])

    def test_approved_media_replay_into_geo004(self):
        self.freeze()
        before = hashes(self.source), hashes(self.parent)
        with patch("http.client.HTTPSConnection") as http:
            conn = http.return_value
            conn.getresponse.return_value = response(self.data)
            first = self.media("fetch", "--fetch-media", "--user-agent", AGENT)
            http.assert_called_once_with("upload.wikimedia.org", timeout=15)
            conn.request.assert_called_once()
            self.assertEqual(conn.request.call_args.args, ("GET", commons.urlsplit(ORIGINAL).path))
            self.assertEqual(conn.request.call_args.kwargs["headers"]["User-Agent"], AGENT)
        frozen = hashes(first)
        with patch("http.client.HTTPSConnection", side_effect=AssertionError("HTTP fallback")):
            replay = self.media("replay", "--media-replay", first)
            local = self.media("local")
            outputs = [self.into_geo004(run) for run in (first, replay, local)]
        baseline = (first / "media.json").read_bytes()
        pairs = (outputs[0] / "pairs.json").read_bytes()
        image = "commons:" + self.selected["candidate_id"]
        self.assertTrue(image.startswith("commons:commons/101/"))
        for run, out, count in zip((first, replay, local), outputs, (1, 0, 0)):
            self.assertEqual((run / "media.json").read_bytes(), baseline)
            self.assertEqual((out / "pairs.json").read_bytes(), pairs)
            self.assertEqual(json.loads(pairs)["pairs"], [])
            item, = json.loads(baseline)["observations"]
            self.assertEqual(set(item), {"registry_id", "image_id", "source_ref", "side",
                                         "segment", "wall_candidate_id", "rights",
                                         "path", "sha256"})
            self.assertEqual(item["image_id"], image)
            self.assertEqual(item["source_ref"], sha256(self.source / "run.json"))
            self.assertEqual((run / "media" / item["path"]).read_bytes(), self.data)
            self.assertEqual(item["sha256"], sha256(self.file))
            provenance = read_json(run / "provenance.json")
            self.assertEqual(provenance["candidate"], self.selected)
            self.assertEqual(provenance["original"]["bytes"], len(self.data))
            self.assertEqual(provenance["original"]["native_pixels"], 48)
            summary = read_json(run / "summary.json")
            self.assertEqual(summary["actual_http_requests"], count)
            self.assertEqual([summary[k] for k in ("candidate_versions", "checked_revisions",
                                                   "unique_photos", "buildings", "distinct_dates",
                                                   "pairs", "public_display_approvals")],
                             [2, 1, 1, 1, 1, 0, 0])
            doc = read_json(out / "summary.json")
            self.assertEqual(doc["stages"]["approved_media"]["ids"], [CORNER])
            self.assertEqual(doc["stages"]["approved_media"]["courtyard"], [CORNER])
            self.assertEqual(doc["stages"]["confirmed"]["count"], 0)
            self.assertEqual(doc["actual_http_requests"], 0)
            for report in (summary, doc):
                self.assertIsNone(report["verified_photo_coverage"])
                self.assertIsNone(report["verified_wall_coverage"])
            obs = read_json(out / "observations.json")
            self.assertEqual(len(obs), 2)
            frame, = [f for o in obs for f in o["frames"] if f.get("rights") == "approved"]
            self.assertEqual(frame["image_id"], image)
            self.assertEqual(frame["sha256"], item["sha256"])
            self.assertEqual(frame["capture_precision"], "day")
            self.assertIn("one_year_only", frame["reasons"])
        self.assertEqual(len({read_json(p / "run.json")["run_id"]
                              for p in (self.source, first, replay, local, *outputs)}), 7)
        self.assertEqual((hashes(self.source), hashes(self.parent)), before)
        self.assertEqual(hashes(first), frozen)

    def test_media_requires_one_explicit_source_and_fresh_destination(self):
        base = ["--registry-run", str(self.parent), "--as-of", MEDIA_TIME]
        mode = ["--media-from", str(self.root / "commons"), "--media-review", "approved.json"]
        local = ["--media-file", "image.jpg"]
        cases = [mode, local, mode + local + local, mode[:2] + local, mode[2:] + local,
                 ["--fetch-media"],
                 ["--user-agent", AGENT], mode + local + ["--user-agent", AGENT]]
        for conflicting in (["--media-replay", "old"], ["--fetch-media"], ["--capture"],
                            ["--example"], ["--replay", "run"], ["--limit", "5"],
                            ["--hints", "file"]):
            cases.append(mode + local + conflicting)
        for i, flags in enumerate(cases):
            out = self.root / f"invalid-{i}"
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    commons.main([*base, "--out", str(out), *flags])
                self.assertEqual(exc.exception.code, 2)
                self.assertFalse(out.exists())
        for out in (self.parent, self.parent / "here", self.root / "commons" / "here"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                commons.main([*base, *mode, *local, "--out", str(out)])
        self.freeze()
        self.media("no-agent", "--fetch-media", error="User-Agent")
        self.media("bad-agent", "--fetch-media", "--user-agent", "anonymous", error="User-Agent")

    def test_separate_permissions_and_unknown_ownership(self):
        self.freeze()
        for i, (analysis, display, identity, reason) in enumerate((
                ("unknown", "unknown", {}, "analysis_unknown"),
                ("unknown", "approved", {}, "analysis_unknown"),
                ("denied", "approved", {}, "analysis_denied"),
                ("approved", "approved", {"registry_id": None, "side": "unknown",
                                          "wall_candidate_id": None, "segment": None},
                 "unresolved_building"))):
            with self.subTest(i=i):
                out = self.media(f"withheld-{i}", "--fetch-media", "--user-agent", AGENT,
                                 analysis=analysis, display=display, **identity)
                rights = read_json(out / "rights.json")
                decision = "excluded" if analysis == "denied" else "pending"
                self.assertEqual(rights["decision"], decision)
                self.assertIn(reason, rights["reasons"])
                self.assertFalse(rights["public_display"])
                self.assertEqual(read_json(out / "media.json")["observations"], [])
                self.assertEqual(read_json(out / "summary.json")["actual_http_requests"], 0)
                self.assertEqual(list((out / "media").iterdir()), [])
        for display, side in (("approved", "street"), ("denied", "unknown")):
            out = self.media(display, display=display, side=side, segment=[0, 0, 0])
            summary = read_json(out / "summary.json")
            self.assertEqual(summary["public_display_approvals"], int(display == "approved"))
            self.assertEqual(summary["sides"][side], 1)
            candidate = read_json(out / "provenance.json")["candidate"]
            self.assertEqual(candidate["author"], "<span>Author A</span>")
            self.assertEqual(candidate["credit"], "Synthetic credit")
            self.assertEqual(candidate["attribution"], "Example A")
            self.assertTrue(candidate["metadata_untrusted"])
        self.media("no-evidence", evidence="", error="evidence")
        self.media("wrong-purpose", purpose="other", error="purpose")

    def test_typed_owners_and_duplicate_originals(self):
        def ambiguous(transport):
            def respond(params, key, attempt):
                if params.get("srsearch") == "First St 3":
                    hit = {"pageid": 101, "title": "File:Synthetic A.png", "ns": 6}
                    return reply({"query": {"search": [hit]}})
                return transport(params, key, attempt)
            return respond

        self.freeze(transport=ambiguous)
        out = self.media("many", "--media-file", "never-open")
        self.assertIn("ambiguous_building", read_json(out / "rights.json")["reasons"])
        self.assertEqual(set(self.selected["reasons"]), {CORNER, NEXT})
        self.media("substituted", registry_id=COURT, error="Substituted")
        duplicate = {"timestamp": "2022-03-01T10:00:00Z"}
        self.freeze("two", extra=[duplicate])
        counted = self.media("one")
        summary = read_json(counted / "summary.json")
        self.assertEqual(summary["candidate_versions"], 3)
        self.assertEqual(summary["unique_photos"], 1)
        self.assertEqual(summary["distinct_dates"], 1)
        self.assertEqual(len(read_json(counted / "provenance.json")["copies"]), 2)
        self.assertEqual(read_json(self.into_geo004(counted) / "pairs.json")["pairs"], [])
        other, = [c for c in read_json(self.source / "candidates.json")
                  if c["version_timestamp"] == duplicate["timestamp"]]
        conflict = {"candidate_id": other["candidate_id"], "evidence": "Earlier view record",
                    "registry_id": CORNER, "side": "street", "segment": [0, 0, 1],
                    "wall_candidate_id": "wall-b"}
        out = self.media("sides", "--media-file", "never-open", other_views=[conflict])
        rights = read_json(out / "rights.json")
        self.assertEqual(rights["review"]["other_views"], [conflict])
        self.assertIn("conflicting_copy_view", rights["reasons"])
        self.assertEqual(rights["decision"], "pending")
        changed = {"extmetadata": {"DateTimeOriginal": {"value": "2017"}}}
        for name, revision, reason in (("copy", duplicate, "conflicting_copy_date"),
                                       ("same", {}, "conflicting_metadata")):
            self.freeze(name, extra=[{**revision, **changed}])
            out = self.media(name + "-pending", "--media-file", "never-open")
            self.assertIn(reason, read_json(out / "rights.json")["reasons"])
            self.assertEqual(read_json(out / "summary.json")["distinct_dates"], 0)

    def assert_complete_reach(self, source, raw, eligible, union, new):
        self.assertEqual(source["raw_ids"], raw)
        self.assertEqual(source["raw_count"], len(raw))
        self.assertEqual(source["eligible_ids"], eligible)
        self.assertEqual(source["observed_count"], len(eligible))
        self.assertEqual(source["fraction"], len(eligible) / 3)
        self.assertEqual(source["observed_union_ids"], union)
        self.assertEqual(source["observed_union_count"], len(union))
        self.assertEqual(source["union_fraction"], len(union) / 3)
        self.assertEqual(source["new_lower_bound_ids"], new)
        self.assertEqual(source["new_ids"], new)
        self.assertEqual(source["new_count"], len(new))
        self.assertEqual(source["incomplete_ids"], [])
        self.assertEqual(source["incomplete_count"], 0)

    def test_source_increments_at_commons_receipt_cutoff(self):
        example = self.mapillary_example()
        a, ab, abc = [CORNER], [CORNER, COURT], [CORNER, COURT, NEXT]
        for name, stamp, hit, raw, eligible, added, remaining in (
                ("control", LATE_HIT, None, ab, ab, [COURT], [NEXT]),
                ("before", "2026-12-20T23:59:59.999999Z", 101, abc, abc, [COURT, NEXT], []),
                ("exact", MEDIA_TIME, 101, abc, abc, [COURT, NEXT], []),
                ("late", LATE_HIT, 101, abc, ab, [COURT], [NEXT])):
            with self.subTest(name=name):
                self.freeze(name, transport=neighbour_search((stamp, hit)), capture=True)
                self.assertEqual(NEXT in self.selected["reasons"], hit is not None)
                out = self.review_sources(name, example, approved=name in ("control", "late"))
                summary = read_json(out / "summary.json")
                self.assertEqual(summary["buildings"], 3)
                self.assertFalse(summary["counts_are_lower_bounds"])
                result = summary["comparison"]
                self.assert_complete_reach(result["archive"], a, a, a, a)
                self.assert_complete_reach(result["commons"], raw, eligible, eligible, added)
                self.assert_complete_reach(result["mapillary"], [COURT, NEXT], [COURT, NEXT],
                                           abc, remaining)

    def test_commons_link_and_availability_must_share_a_page(self):
        example = self.mapillary_example()
        before = "2026-12-20T18:59:59.999999-05:00"
        after = "2026-12-21T03:00:00.000001+03:00"
        for number in (202, 303):
            with self.subTest(number=number):
                name = f"page-{number}"
                search = neighbour_search((before, number), (after, 101))
                self.freeze(name, transport=search, capture=True)
                out = self.review_sources(name, example)
                other, = [o for o in read_json(out / "observations.json")
                          if o["group_id"].startswith(f"commons:commons/{number}/")]
                self.assertIn(NEXT, other["registry_ids"])
                availability = other["frames"][0]["availability"]
                self.assertEqual(availability["eligible_by_cutoff"], number == 202)
                if number == 303:
                    self.assertEqual(availability["reason"], "first_evidence_after_cutoff")
                result = read_json(out / "summary.json")["comparison"]
                self.assertEqual(result["commons"]["raw_ids"], [CORNER, COURT, NEXT])
                self.assertEqual(result["commons"]["new_ids"],
                                 [COURT, NEXT] if number == 202 else [COURT])
                self.assertEqual(result["mapillary"]["new_ids"], [] if number == 202 else [NEXT])

    def test_media_comparison_preserves_frozen_mapillary_baseline(self):
        self.freeze(transport=neighbour_search((LATE_HIT, 101)), capture=True)
        example = self.mapillary_example(with_commons=True)
        original = read_json(example / "summary.json")["comparison"]
        self.assertEqual(original["commons"]["eligible_ids"], [CORNER, COURT, NEXT])
        self.assertEqual(original["mapillary"]["new_ids"], [])
        inputs = (self.parent, self.source, example)
        before = [hashes(path) for path in inputs]
        out = self.review_sources("bound", example)
        result = read_json(out / "summary.json")["comparison"]
        self.assertEqual(result["commons"]["eligible_ids"], [CORNER, COURT])
        self.assertEqual(result["mapillary"]["new_ids"], [NEXT])
        denied = self.media("denied", analysis="denied")
        frozen = hashes(denied)
        withheld = self.into_geo004(denied, "--mapillary-run", example)
        summary = read_json(withheld / "summary.json")
        self.assertEqual(summary["stages"]["approved_media"]["ids"], [])
        self.assertEqual(summary["comparison"], result)
        self.assertEqual(hashes(denied), frozen)
        metadata = self.into_geo004(None, "--mapillary-run", example)
        self.assertEqual(read_json(metadata / "summary.json")["comparison"], original)
        self.assertEqual([hashes(path) for path in inputs], before)

    def test_partial_commons_hit_keeps_increment_bounds(self):
        self.freeze(transport=neighbour_search((LATE_HIT, 101), partial=True), capture=True)
        out = self.review_sources("partial", self.mapillary_example())
        result = read_json(out / "summary.json")
        self.assertTrue(result["counts_are_lower_bounds"])
        neighbour, = [b for b in read_json(out / "review.json")["buildings"]
                      if b["registry_id"] == NEXT]
        self.assertEqual(neighbour["sources"]["commons"], "partial")
        source = result["comparison"]["commons"]
        self.assertEqual(source["raw_ids"], [CORNER, COURT, NEXT])
        self.assertEqual(source["eligible_ids"], [CORNER, COURT])
        self.assertEqual(source["incomplete_ids"], [NEXT])
        self.assertEqual(source["incomplete_count"], 1)
        self.assertIsNone(source["fraction"])
        self.assertEqual(source["new_lower_bound_ids"], [COURT])
        later = result["comparison"]["mapillary"]
        self.assertEqual(later["observed_union_ids"], [CORNER, COURT, NEXT])
        self.assertEqual(later["new_lower_bound_ids"], [])
        for entry in (source, later):
            self.assertIsNone(entry["union_fraction"])
            self.assertIsNone(entry["new_ids"])
            self.assertIsNone(entry["new_count"])

    def test_commons_historical_owners_and_conflicts_survive_media_replay(self):
        at = commons.EXAMPLE_TIME
        late = "2026-12-18T05:00:01-05:00"
        changed = {"extmetadata": {"DateTimeOriginal": {"value": "2012"}}}
        for kind, stamp, extra in (("control", at, ()), ("owner", late, ()),
                                   ("metadata", late, [changed]), ("repeat", at, ()),
                                   ("identical", at, [{}])):
            with self.subTest(kind=kind):
                self.freeze(kind, cutoff=at, transport=timed_page(kind, stamp),
                            capture=True, extra=extra)
                before = hashes(self.source), hashes(self.parent)
                media = self.media(kind + "-import")
                frozen = hashes(media)
                summary = read_json(media / "summary.json")
                self.assertEqual(summary["decision"], "approved")
                self.assertEqual(summary["pair_reasons"], ["one_year_only"])
                replay = self.media(kind + "-replay", "--media-replay", media)
                self.assertEqual((media / "media.json").read_bytes(),
                                 (replay / "media.json").read_bytes())
                if kind == "owner":
                    self.assertIn(NEXT, self.selected["reasons"])
                elif kind == "metadata":
                    self.assertIn("conflicting_metadata", self.selected["warnings"])
                elif kind == "identical":
                    self.assertEqual(len(self.selected["metadata_requests"]), 2)
                elif kind == "repeat":
                    query, = [q for q in read_json(self.source / "query_log.json")
                              if q["basis"] == "Second St 2"]
                    self.assertEqual(len(query["requests"]), 2)
                self.assert_single_commons_view(media)
                self.assert_single_commons_view(replay)
                two = self.with_later_photo(replay)
                out = self.into_geo004(two)
                result = read_json(out / "summary.json")
                self.assertEqual(result["stages"]["confirmed"]["count"], 0)
                self.assertIsNone(result["verified_photo_coverage"])
                self.assertIsNone(result["verified_wall_coverage"])
                pair, = read_json(out / "pairs.json")["pairs"]
                self.assertEqual(pair["source"]["image_id"], "local:later")
                context = read_json(out / "review.json")["pairs"][0]["review_context_sha256"]
                if kind == "control":
                    baseline = (out / "pairs.json").read_bytes()
                    proof = self.root / "proof.json"
                    entry = dict(pair_id=pair["pair_id"], review_context_sha256=context,
                                 reference_sha256=pair["reference"]["sha256"],
                                 source_sha256=pair["source"]["sha256"], independent=True,
                                 reviewer="fixture", basis="synthetic", building="rejected",
                                 wall="pending", common_region="pending")
                    write_json(proof, dict(schema="geo-004-reviews-v1", reviews=[entry],
                                           pairs_sha256=sha256(out / "pairs.json")))
                self.assertEqual((out / "pairs.json").read_bytes(), baseline)
                checked = self.into_geo004(two, "--reviews", proof, name=kind + "-checked")
                decision, = read_json(checked / "review.json")["pairs"]
                if kind == "control":
                    self.assertEqual(decision["decision"], "rejected")
                else:
                    self.assertNotEqual(context, entry["review_context_sha256"])
                    self.assertEqual((decision["decision"], decision["reason"]),
                                     ("pending", "review_context_mismatch"))
                self.assertEqual(hashes(media), frozen)
                self.assertEqual((hashes(self.source), hashes(self.parent)), before)

    def test_commons_conflict_at_or_before_cutoff_stays_pending(self):
        changed = {"extmetadata": {"DateTimeOriginal": {"value": "2012"}}}
        for kind, extra, reason in (("owner", (), "ambiguous_building"),
                                    ("metadata", [changed], "conflicting_metadata")):
            for seconds in (0, 1):
                name = kind + str(seconds)
                with self.subTest(kind=kind, seconds=seconds):
                    self.freeze(name, cutoff=f"2026-12-18T10:00:0{seconds}Z", capture=True,
                                transport=timed_page(kind, "2026-12-18T13:00:00+03:00"),
                                extra=extra)
                    media = self.media(name + "-held", "--media-file", "never-open")
                    summary = read_json(media / "summary.json")
                    self.assertEqual(summary["decision"], "pending")
                    self.assertIn(reason, summary["pair_reasons"])
                    self.assertEqual(read_json(media / "media.json")["observations"], [])
                    seen = read_json(self.into_geo004(media) / "summary.json")
                    self.assertEqual(seen["stages"]["approved_media"]["ids"], [])
                    out = self.into_geo004(self.with_later_photo(media))
                    self.assertEqual(read_json(out / "pairs.json")["pairs"], [])

    def test_late_only_owner_cannot_replace_reviewed_commons_building(self):
        self.freeze(cutoff=commons.EXAMPLE_TIME, capture=True,
                    transport=timed_page("owner", "2026-12-18T10:00:01Z"))
        before = hashes(self.source), hashes(self.parent)
        media = self.media("original")
        frozen = hashes(media)
        altered = self.root / "altered"
        shutil.copytree(media / "media", altered / "media")
        doc = read_json(media / "media.json")
        wrong = dict(registry_id=NEXT, side="street", segment=[0, 0, 0])
        doc["observations"][0].update(wrong)
        write_json(altered / "media.json", doc)
        self.into_geo004(altered, error="provider image and building")
        self.media("wrong-review", "--media-file", "never-open", error="Substituted", **wrong)
        self.assertEqual(hashes(media), frozen)
        self.assertEqual((hashes(self.source), hashes(self.parent)), before)

    def test_metadata_only_discovery_and_plan_keep_their_scope(self):
        self.freeze(cutoff=commons.EXAMPLE_TIME, capture=True,
                    transport=timed_page("owner", "2026-12-18T10:00:01Z"))
        out = self.into_geo004(None)
        obs, = [o for o in read_json(out / "observations.json")
                if o["group_id"] == "commons:" + self.selected["candidate_id"]]
        self.assertEqual(set(obs["provenance"]["queries"]), {CORNER, NEXT})
        self.assertEqual(read_json(out / "summary.json")["stages"]["approved_media"]["ids"], [])
        local = self.with_later_photo(self.media("held", analysis="unknown"))
        self.source = self.collect("plan", "--as-of", self.cutoff)
        self.assertEqual(read_json(self.source / "responses.json"), [])
        result = self.into_geo004(local)
        observation, = read_json(result / "observations.json")
        self.assertEqual(observation["provider"], "local")

    def test_receipt_cutoff_and_late_conflict_do_not_backdate_evidence(self):
        exact = "2026-12-18T13:00:00+03:00"
        after = "2026-12-18T10:00:01Z"

        def delayed(transport):
            def respond(params, key, attempt):
                result = transport(params, key, attempt)
                return commons.Reply(result.body, after) if "iicontinue" in params else result
            return respond

        self.freeze(cutoff=exact, changes={"timestamp": exact})
        control = self.media("boundary")
        expected, = read_json(control / "media.json")["observations"]
        self.assertEqual(read_json(control / "media.json")["as_of"], commons.EXAMPLE_TIME)
        late = {"extmetadata": {"DateTimeOriginal": {"value": "2012"}}}
        self.freeze("later", cutoff=exact, changes={"timestamp": exact},
                    extra=[late, {**late, "timestamp": after}], transport=delayed)
        out = self.media("early")
        item, = read_json(out / "media.json")["observations"]
        self.assertEqual(item, {**expected, "source_ref": sha256(self.source / "run.json")})
        self.assertEqual(read_json(out / "summary.json")["distinct_dates"], 1)
        self.assertEqual(self.selected["capture_date"]["raw"], "2018-03-05")
        self.freeze("late-only", cutoff="2026-12-18T09:59:59Z")
        result = self.media("late", "--media-file", "never-open")
        reasons = read_json(result / "rights.json")["reasons"]
        self.assertTrue({"metadata_after_cutoff", "availability_after_cutoff"} <= set(reasons))
        self.freeze("hint", cutoff=AS_OF, proof=AS_OF)
        self.assertTrue(self.selected["availability"]["eligible_by_cutoff"])
        out = self.media("late-metadata", "--media-file", "never-open")
        self.assertEqual(read_json(out / "rights.json")["reasons"], ["metadata_after_cutoff"])
        self.freeze("future", cutoff=exact, changes={"timestamp": after})
        result = self.media("upload", "--media-file", "never-open")
        self.assertIn("revision_after_cutoff", read_json(result / "rights.json")["reasons"])

    def test_coarse_and_unknown_capture_are_not_replaced_by_upload(self):
        for name, field in (("publication", "PublicationDate"), ("capture", "DateTimeOriginal")):
            self.freeze(name, changes={"extmetadata": {field: {"value": "2026-12"}}})
            result = self.media("month-" + name, "--media-file", "never-open")
            self.assertIn(name + "_after_cutoff", read_json(result / "rights.json")["reasons"])
        self.freeze("undated", changes={"extmetadata": {}})
        out = self.media("private")
        summary = read_json(out / "summary.json")
        self.assertEqual(summary["distinct_dates"], 0)
        self.assertIn("unknown_capture", summary["pair_reasons"])
        check = self.into_geo004(out)
        self.assertEqual(read_json(check / "summary.json")["stages"]["approved_media"]["count"], 0)
        obs = read_json(check / "observations.json")
        frame, = [f for o in obs for f in o["frames"] if f.get("rights") == "approved"]
        self.assertIsNone(frame["captured_at"])


    def test_revision_review_and_exact_metadata_run_are_inseparable(self):
        self.freeze()
        source = self.source
        before = hashes(source), hashes(self.parent)
        other = self.collect("another", "--as-of", MEDIA_TIME, "--replay", str(source))
        self.assertEqual(sha256(other / "candidates.json"), sha256(source / "candidates.json"))
        self.assertNotEqual(sha256(other / "run.json"), sha256(source / "run.json"))
        for i, (error, changes) in enumerate((
                ("source_ref", {"source_ref": sha256(other / "run.json")}),
                ("revision mismatch", {"page_id": 202}),
                ("revision mismatch", {"page_id": 101.0}),
                ("revision mismatch", {"candidate_id": "commons/101/substitute"}),
                ("revision mismatch", {"reported_sha1": "f" * 40}),
                ("revision mismatch", {"version_timestamp": "2021-05-01T08:00:01Z"}),
                ("Segment", {"segment": [0, 4, 0]}),
                ("Segment", {"side": "street"}),
                ("Invalid segment", {"segment": [0, True, 0]}))):
            with self.subTest(changes=changes):
                self.media(f"wrong-{i}", "--fetch-media", "--user-agent", AGENT,
                           error=error, **changes)
        self.source = other
        self.media("wrong-parent", error="source_ref")
        rebound = self.media("rebound", source_ref=sha256(other / "run.json"))
        self.assert_single_commons_view(rebound)
        self.into_geo004(rebound, "--commons-run", source, name="stale-source",
                         error="Provider provenance mismatch")
        self.assertEqual((hashes(source), hashes(self.parent)), before)

    def test_frozen_evidence_is_rebuilt_before_open_or_transfer(self):
        self.freeze()
        source = self.source
        before = hashes(source), hashes(self.parent)
        cases = [("candidates.json", "media_url", ORIGINAL.replace("A.png", "B.png")),
                 ("candidates.json", "reasons", {NEXT: ["substituted"]}),
                 ("responses.json", "received_at", "2026-12-01T00:00:00Z"),
                 ("query_log.json", "registry_ids", [NEXT]),
                 ("buildings.json", "links", [])]
        with patch.object(commons, "_local_original", side_effect=AssertionError("early read")):
            for i, (name, field, value) in enumerate(cases):
                self.source = shutil.copytree(source, self.root / f"changed-{i}")
                rows = read_json(self.source / name)
                rows[0][field] = value
                reindex(self.source, name, rows)
                error = "predates" if name == "responses.json" else "replay differs"
                self.media(f"forged-{i}", error=error,
                           source_ref=sha256(self.source / "run.json"))
            for name in ("raw", "ledger", "settings", "status"):
                self.source = shutil.copytree(source, self.root / (name + "-copy"))
                if name == "raw":
                    next((self.source / "raw").iterdir()).write_bytes(b"{}")
                    error = "Hash mismatch"
                elif name == "ledger":
                    (self.source / "events.jsonl").write_bytes(b"")
                    error = "Hash mismatch"
                elif name == "settings":
                    contract = read_json(self.source / "experiment_contract.json")
                    contract["settings"]["limit"] = 2
                    write_json(self.source / "experiment_contract.json", contract)
                    error = "Hash mismatch"
                else:
                    record = read_json(self.source / "run.json")
                    record["status"] = "failed"
                    write_json(self.source / "run.json", record)
                    error = "completed"
                self.media(name, "--fetch-media", "--user-agent", AGENT, error=error,
                           source_ref=sha256(self.source / "run.json"))
            self.source = source
            self.media("cutoff", "--as-of", AS_OF, "--media-file", self.file, error="cutoff")
            self.parent = shutil.copytree(self.parent, self.root / "broken-register")
            (self.parent / "inputs/snapshot.json").write_bytes(b"{}")
            self.media("bad-snapshot", error="Hash mismatch")
            self.parent = self.root / "register"
        self.assertEqual((hashes(source), hashes(self.parent)), before)

    def test_damaged_media_cache_never_falls_back(self):
        self.freeze()
        original = self.media("original")
        before = hashes(original), hashes(self.source)
        missing = self.root / "missing.png"
        self.media("no-original", "--media-file", missing, error="Missing")
        wrong = self.root / "wrong.png"
        wrong.write_bytes(self.data + b"x")
        self.media("other-bytes", "--media-file", wrong, error="SHA-1")
        with patch("http.client.HTTPSConnection", side_effect=AssertionError("HTTP fallback")):
            for i, (case, error) in enumerate((
                    ("missing", "regular file"), ("corrupt", "Hash mismatch"),
                    ("symlink", "escapes"), ("path", "replay path"),
                    ("source_ref", "replay differs"), ("rights", "replay differs"),
                    ("failed", "completed"), ("extra", "extra frozen"),
                    ("denied-event", "authorization"),
                    ("changed-review", "Different media review"))):
                with self.subTest(case=case):
                    old = shutil.copytree(original, self.root / f"snapshot-{i}")
                    doc = read_json(old / "media.json")
                    row, = doc["observations"]
                    path = old / "media" / row["path"]
                    changes = {}
                    if case == "missing":
                        path.rename(self.root / "removed.png")
                    elif case == "corrupt":
                        path.write_bytes(b"damaged")
                    elif case == "symlink":
                        path.rename(self.root / "moved.png")
                        path.symlink_to(self.file)
                    elif case in ("path", "source_ref"):
                        row[case] = "../original.png" if case == "path" else "e" * 64
                        reindex(old, "media.json", doc)
                    elif case == "rights":
                        rights = read_json(old / "rights.json")
                        rights["public_display"] = True
                        reindex(old, "rights.json", rights)
                    elif case == "failed":
                        record = read_json(old / "run.json")
                        write_json(old / "run.json", {**record, "status": "failed"})
                    elif case == "extra":
                        (old / "untracked").write_bytes(b"unexpected")
                    elif case == "denied-event":
                        log = old / "events.jsonl"
                        events = [json.loads(line) for line in log.read_text().splitlines()]
                        events[2]["decision"] = "denied"
                        log.write_text("".join(json.dumps(e) + "\n" for e in events))
                        record = read_json(old / "run.json")
                        record["artifact_sha256"]["events.jsonl"] = sha256(log)
                        write_json(old / "run.json", record)
                    else:
                        changes["display"] = "approved"
                    old_hashes = hashes(old)
                    self.media(f"reject-{i}", "--media-replay", old, error=error, **changes)
                    self.assertEqual(hashes(old), old_hashes)
            again = self.media("valid", "--media-replay", original)
            second = self.media("second", "--media-replay", again)
            self.assertEqual(sha256(second / "media.json"), sha256(original / "media.json"))
        self.assertEqual((hashes(original), hashes(self.source)), before)

    def test_only_the_recorded_wikimedia_original_is_eligible_for_fetch(self):
        for i, url in enumerate((
                ORIGINAL.replace("https:", "http:"),
                ORIGINAL.replace(".org/", ".org.attacker.invalid/"),
                ORIGINAL.replace("upload.", "user@upload."),
                ORIGINAL.replace("commons/", "commons/thumb/"),
                ORIGINAL.replace("a/ab/", "a/ab/%2e%2e%2f"),
                ORIGINAL + "?width=50", ORIGINAL + "#fragment", ORIGINAL + "\n")):
            with self.subTest(url=url):
                self.freeze(f"bad-url-{i}", changes={"url": url})
                self.media(f"blocked-{i}", "--fetch-media", "--user-agent", AGENT, error="URL")

    def test_http_limits_and_exact_native_decoding(self):
        self.freeze()
        before = hashes(self.source)
        for i, (fake, error) in enumerate((
                (response(self.data, 302, Location="https://example.invalid"), "HTTP 302"),
                (response(self.data, mime="text/html"), "HTTP media type"),
                (response(self.data, mime="image/jpeg"), "disagree"),
                (response(self.data, **{"Content-Length": str(2 ** 32)}), "excessive"),
                (response(self.data, **{"Content-Length": "7"}), "incomplete"),
                (response(self.data + b"changed"), "SHA-1"),
                (response(self.data, **{"Content-Encoding": "gzip"}), "encoding"))):
            with self.subTest(i=i), patch("http.client.HTTPSConnection") as http:
                conn = http.return_value
                conn.getresponse.return_value = fake
                out = self.media(f"bad-http-{i}", "--fetch-media", "--user-agent", AGENT,
                                 error=error)
                conn.request.assert_called_once()
                conn.close.assert_called_once()
                self.assertEqual(read_json(out / "run.json")["actual_http_requests"], 1)
        with patch("http.client.HTTPSConnection") as http:
            http.return_value.getresponse.side_effect = TimeoutError("request timeout")
            self.media("timeout", "--fetch-media", "--user-agent", AGENT, error="timeout")
            http.return_value.request.assert_called_once()
        with patch.dict(commons.MEDIA_POLICY, max_bytes=len(self.data)):
            with patch("http.client.HTTPSConnection") as http:
                http.return_value.getresponse.return_value = response(self.data + b"x")
                self.media("stream", "--fetch-media", "--user-agent", AGENT, error="Excessive")
        self.assertEqual(hashes(self.source), before)
        with patch.dict(commons.MEDIA_POLICY, max_pixels=47):
            self.media("pixels", error="pixels")
        self.freeze("invalid", data=b"not a PNG")
        with patch("http.client.HTTPSConnection") as http:
            http.return_value.getresponse.return_value = response(self.data)
            self.media("invalid-content", "--fetch-media", "--user-agent", AGENT, error="decode")
        self.freeze("truncated", data=original_png()[:45])
        self.media("truncated-file", error="decode")
        self.freeze("mismatch", changes={"width": 7})
        self.media("width", error="dimensions")
        self.freeze("bad-mime", changes={"mime": "text/html"})
        self.media("http-disabled", "--fetch-media", "--user-agent", AGENT, error="imageinfo")
        self.freeze("post-upload", changes={
            "extmetadata": {"DateTimeOriginal": {"value": "2022-02-08"}}})
        held = self.media("conflict", "--media-file", "never-open")
        self.assertIn("capture_after_revision", read_json(held / "rights.json")["reasons"])


    def test_capture_without_size_fields_preserves_native_jpeg(self):
        def without_optional_fields(transport):
            def respond(params, key, attempt):
                original = transport(params, key, attempt)
                if params.get("pageids") != 101 or "imageinfo" not in params.get("prop", ""):
                    return original
                data = json.loads(original.body)
                info = data["query"]["pages"][0]["imageinfo"][0]
                for field in ("width", "height", "mime", "size"):
                    del info[field]
                return reply(data)
            return respond

        stream = io.BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (8, 6), (70, 20, 30)).save(stream, format="JPEG", exif=exif)
        self.freeze(data=stream.getvalue(), capture=True, transport=without_optional_fields,
                    changes={"url": ORIGINAL.replace(".png", ".jpg"), "title": "File:A.jpg"})
        self.assertFalse((self.source / "media").exists())
        local = self.media("native")
        original = read_json(local / "provenance.json")["original"]
        self.assertEqual((original["width"], original["height"]), (8, 6))
        self.assertEqual(original["mime"], "image/jpeg")
        self.assertEqual((local / "media" / original["path"]).read_bytes(), self.data)
        self.assertEqual(read_json(local / "summary.json")["actual_http_requests"], 0)
        self.into_geo004(local)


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

    def test_invalid_cutoff_and_evidence_offsets_fail_before_collection(self):
        for index, (field, stamp) in enumerate((
                ("--as-of", "2026-12-17T23:59:59-10:60"),
                ("--as-of", "2026-12-17T23:59:59+00:60"),
                ("--as-of", "2026-12-17T23:59:59+24:00"),
                ("--as-of", "2026-12-17T23:59:59-24:00"),
                ("available_at", "2026-12-18T00:30:00+00:60"),
                ("version_timestamp", "2021-05-01T07:00:00-00:60"))):
            with self.subTest(field=field, stamp=stamp):
                flags = ["--as-of", stamp]
                if field != "--as-of":
                    hints = copy.deepcopy(commons.EXAMPLE_HINTS)
                    hints[CORNER]["availability"][0][field] = stamp
                    path = self.root / f"bad-{index}.json"
                    write_json(path, hints)
                    flags = ["--hints", str(path)]
                out = self.collect(f"bad-{index}", "--example", *flags, error="Invalid UTC offset")
                self.assertIn(field, read_json(out / "run.json")["error"])
                for name in (*commons.OUTPUTS, "raw"):
                    self.assertFalse((out / name).exists())

    def test_inclusive_cutoff_in_utc_and_signed_offsets(self):
        control = self.collect("control", "--example", "--as-of", "2026-12-17T23:59:59-10:00")
        summary = read_json(control / "summary.json")
        self.assertEqual(summary["available_by_cutoff_fraction"], 1 / 3)
        self.assertEqual(commons._utc("2026-12-18T23:58:59.125+23:59"),
                         "2026-12-17T23:59:59.125000Z")
        self.assertEqual(commons._utc("2026-12-17T00:00:59-23:59"), AS_OF)
        for index, (stamp, eligible) in enumerate((
                (AS_OF, True), ("2026-12-18T02:59:59+03:00", True),
                ("2026-12-17T23:59:59.000001Z", False), ("2026-12-18T00:00:00Z", False))):
            with self.subTest(stamp=stamp):
                hints = copy.deepcopy(commons.EXAMPLE_HINTS)
                hints[CORNER]["availability"][0]["available_at"] = stamp
                path = self.root / f"proof-{index}.json"
                write_json(path, hints)
                out = self.collect(f"boundary-{index}", "--example", "--hints", str(path))
                a = read_json(out / "candidates.json")[0]
                self.assertEqual(a["availability"]["eligible_by_cutoff"], eligible)
                self.assertEqual(read_json(out / "summary.json")["available_by_cutoff_fraction"],
                                 1 / 3 if eligible else 0)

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

    def test_equivalent_revisions_share_id_and_all_request_references(self):
        original = self.collect("standard", "--example")
        expected = read_json(original / "candidates.json")[0]
        for index, alternate in enumerate((
                {"timestamp": "2021-05-01T08:00:00+00:00"},
                {"sha1": "A" * 40},
                {"timestamp": "2021-05-01T11:00:00.000+03:00"})):
            with self.subTest(alternate=alternate):
                alone = self.collect(f"alone-{index}", "--example", fixture=continued_a(alternate))
                single = read_json(alone / "candidates.json")[0]
                self.assertEqual(single["candidate_id"], expected["candidate_id"])
                self.assertEqual(single["availability"], expected["availability"])
                self.assertEqual(single["version_timestamp"],
                                 alternate.get("timestamp", expected["version_timestamp"]))
                self.assertEqual(single["reported_sha1"], alternate.get("sha1", "a" * 40))
                first = self.collect(f"pair-{index}", "--example",
                                     fixture=continued_a({}, alternate))
                other = self.collect(f"reverse-{index}", "--example",
                                     fixture=continued_a(alternate, {}))
                for name in ("candidates.json", "buildings.json", "summary.json"):
                    self.assertEqual((first / name).read_bytes(), (other / name).read_bytes())
                files = read_json(first / "candidates.json")
                self.assertEqual([f["page_id"] for f in files], [101, 202])
                a = files[0]
                self.assertEqual(a["candidate_id"], expected["candidate_id"])
                self.assertEqual(a["availability"], expected["availability"])
                self.assertEqual(a["reasons"], expected["reasons"])
                self.assertEqual(len(a["reasons"][CORNER]), 4)
                self.assertNotIn("conflicting_metadata", a["warnings"])
                self.assertEqual(len(read_json(first / "buildings.json")[0]["links"]), 1)
                self.assertEqual(read_json(first / "summary.json")["candidate_versions"], 2)
                requests = [r for r in read_json(first / "responses.json")
                            if r["request_id"] in a["metadata_requests"]]
                self.assertEqual(len(requests), 2)
                for r in requests:
                    self.assertEqual(sha256(first / r["path"]), r["sha256"])
                raw = read_json(first / requests[1]["path"])["query"]["pages"][0]["imageinfo"][0]
                self.assertEqual({k: raw[k] for k in alternate}, alternate)

    def test_continued_aliases_and_missing_page_replay(self):
        alternate = {"title": "File:Another A.jpg", "timestamp": "2021-05-01T08:00:00+00:00",
                     "sha1": "A" * 40}
        for name, pages in (("entire", ({}, alternate)), ("interrupted", ({}, alternate, None))):
            with self.subTest(name=name):
                out = self.collect(name, "--example", fixture=continued_a(*pages))
                files = read_json(out / "candidates.json")
                self.assertEqual([f["page_id"] for f in files], [101, 202])
                a = files[0]
                self.assertEqual(a["aliases"], ["File:Another A.jpg", "File:Synthetic A.jpg"])
                self.assertEqual(len(a["metadata_requests"]), 2)
                summary = read_json(out / "summary.json")
                self.assertEqual(summary["buildings_with_candidates"], 2)
                self.assertEqual(summary["buildings_with_available_candidates"], 1)
                self.assertEqual(summary["incomplete"], name == "interrupted")
                if name == "interrupted":
                    self.assertIsNone(summary["discovery_fraction"])
                    self.assertIsNone(summary["available_by_cutoff_fraction"])
                    self.assertTrue(read_json(out / "buildings.json")[0]["incomplete"])
                replay = self.collect(f"{name}-replay", "--replay", str(out), fixture=None)
                for path in commons.OUTPUTS:
                    self.assertEqual((out / path).read_bytes(), (replay / path).read_bytes())
                self.assertEqual(hashes(out / "raw"), hashes(replay / "raw"))

    def test_reupload_with_same_hash_needs_its_own_evidence(self):
        later = "2021-05-01T08:00:00.000001Z"
        out = self.collect("reupload", "--example", fixture=continued_a({}, {"timestamp": later}))
        versions = [a for a in read_json(out / "candidates.json") if a["page_id"] == 101]
        self.assertEqual(len({a["candidate_id"] for a in versions}), 2)
        self.assertEqual({a["reported_sha1"] for a in versions}, {"a" * 40})
        self.assertEqual({a["version_timestamp"]: a["availability"]["eligible_by_cutoff"]
                          for a in versions}, {"2021-05-01T08:00:00Z": True, later: False})
        self.assertEqual(len(read_json(out / "buildings.json")[0]["links"]), 2)

    def test_invalid_remote_dates_keep_raw_values_and_unconfirmed_versions_separate(self):
        stamps = ("2021-05-01T09:00:00+00:60", "2021-05-01T07:00:00-00:60")
        fields = {"DateTimeOriginal": {"value": stamps[0]},
                  "PublicationDate": {"value": stamps[1]}}
        fixture = continued_a(*({"timestamp": stamp, "extmetadata": fields} for stamp in stamps))
        out = self.collect("invalid-dates", "--example", fixture=fixture)
        rows = [a for a in read_json(out / "candidates.json") if a["page_id"] == 101]
        self.assertEqual({a["version_timestamp"] for a in rows}, set(stamps))
        self.assertEqual(len({a["candidate_id"] for a in rows}), 2)
        for a in rows:
            self.assertFalse(a["availability"]["eligible_by_cutoff"])
            self.assertIn("unconfirmed_file_version", a["warnings"])
            for field, stamp in zip(("capture_date", "publication_date"), stamps):
                self.assertEqual(a[field]["raw"], stamp)
                self.assertEqual(a[field]["precision"], "unknown")
                self.assertIn("unsupported_date:" + a[field]["source"], a["warnings"])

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
