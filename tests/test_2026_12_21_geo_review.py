"""GEO-004 controls. Only procedural files and the offline GEO-003 fixtures."""
import importlib
import io
import json
import shutil
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from facade_change.io import read_json, sha256, write_json
from tests import test_2026_12_21_geo_mapillary as upstream

review = importlib.import_module("facade_change.2026-12-21_geo_review")
A, B, C, CUTOFF = upstream.A, upstream.B, upstream.C, upstream.CUTOFF
EARLY, LATE = "2019-01-01T00:00:00Z", "2023-01-01T00:00:00Z"
BACK = [[1, 0, -3], [0, 1, -2], [0, 0, 1]]


def make_control(root):
    """Create the private p1 input for either side of the GEO/CD exchange."""
    root = Path(root)
    root.mkdir()
    registry, media = root / "registry", root / "media"
    review.geo.run(registry, {}, example=True)
    media.mkdir()
    rng = np.random.default_rng(4)
    blocks = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
    early = blocks.repeat(2, axis=0).repeat(2, axis=1)
    late = np.zeros_like(early)
    late[2:, 3:] = early[:-2, :-3]
    rows = []

    def add(name, pixels, captured, **fields):
        path = media / (name + ".png")
        Image.fromarray(pixels).save(path)
        row = {"registry_id": B, "image_id": "local:" + name, "source_ref": "fixture/" + name,
               "rights": "approved", "group_id": name, "wall_candidate_id": "wall-a",
               "segment": [0, 0, 0], "side": "courtyard", "path": path.name,
               "sha256": sha256(path), "captured_at": captured, "available_at": captured}
        rows.append({**row, **fields})

    add("early", early, EARLY)
    add("late", late, LATE)
    add("z-copy", early, EARLY)
    add("other", early[::-1], LATE, wall_candidate_id="wall-b", segment=[0, 0, 1], side="street")
    add("uncertain", late[::-1], {"start": "2017-01-01T00:00:00Z", "end": EARLY},
        available_at=LATE)
    add("delayed", early[:, ::-1], LATE, available_at="2026-12-21T00:00:01Z")
    doc = {"schema": "geo-004-media-v1", "approved": True, "as_of": CUTOFF,
           "registry_sha256": sha256(registry / "registry.json"),
           "snapshot_sha256": sha256(registry / "inputs/snapshot.json"), "observations": rows}
    write_json(root / "media.json", doc)
    return doc


def registration(pairs):
    row = {"pair_id": "p1", "method": "fixture", "status": "completed", "reason": None,
           "quality_passed": True, "source_to_reference": BACK, "overlap_pixels": 253 * 190,
           "reference_pixels": 256 * 192, "source_inlier_hull_fraction": .81,
           "reference_inlier_hull_fraction": .82}
    return {"schema": "geo-cd-registration-v1", "pairs_sha256": sha256(pairs), "results": [row]}


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.t = upstream.MapillaryTests()
        self.t.setUp()
        self.addCleanup(self.t.doCleanups)
        self.root = self.t.root
        self.fixture = self.root / "control"
        with redirect_stdout(io.StringIO()):
            self.media = make_control(self.fixture)
        self.manifest = self.fixture / "media.json"
        self.files = self.fixture / "media"
        self.flags = ["--media-manifest", self.manifest, "--media-root", self.files]
        self.registry = self.fixture / "registry"

    def collect(self, name, *flags, error=None, registry=None, cutoff=CUTOFF):
        out = self.root / name
        argv = ["--registry-run", str(registry or self.registry), "--as-of", cutoff,
                "--out", str(out), *map(str, flags)]
        err, stdout = io.StringIO(), io.StringIO()
        with redirect_stderr(err), redirect_stdout(stdout), patch.object(review.mp, "Capture"), \
                patch.object(review.commons, "Capture"):
            if error:
                with self.assertRaises(SystemExit) as exc:
                    review.main(argv)
                self.assertNotEqual(exc.exception.code, 0)
                self.assertRegex(err.getvalue(), error)
                self.assertFalse((out / "pairs.json").exists())
                self.assertFalse((out / "summary.json").exists())
            else:
                review.main(argv)
                self.assertEqual(json.loads(stdout.getvalue()), read_json(out / "summary.json"))
        record = read_json(out / "run.json")
        events = (out / "events.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(events[-1])["event_type"], record["status"])
        self.assertEqual(record["status"], "failed" if error else "completed")
        self.assertEqual(record["actual_http_requests"], 0)
        for path, checksum in record["artifact_sha256"].items():
            self.assertEqual(sha256(out / path), checksum)
        return out

    def cd(self, name, doc):
        root = self.root / name
        root.mkdir()
        path = root / "registration.json"
        write_json(path, doc)
        write_json(root / "run.json", {"status": "completed",
                                       "artifact_sha256": {path.name: sha256(path)}})
        return ["--cd-results", path, "--cd-manifest", root / "run.json"]

    def test_frozen_three_source_replay_without_media(self):
        archive, commons = self.t.baselines()
        example = self.t.collect("example", "--example")
        run = self.t.collect("map", "--replay", example, "--archive-summary", archive,
                             "--commons-run", commons)
        inputs = [self.t.registry, commons, run, example]
        before = [upstream.hashes(p) for p in inputs]
        flags = ["--mapillary-run", run, "--commons-run", commons]
        out = self.collect("offline", *flags, registry=self.t.registry)
        summary = read_json(out / "summary.json")
        self.assertEqual(summary["comparison"], read_json(run / "summary.json")["comparison"])
        self.assertEqual([v["new_ids"] for v in summary["comparison"].values()], [[A], [B], [C]])
        self.assertEqual(summary["buildings"], 3)
        self.assertEqual(summary["pairs"], 0)
        self.assertEqual(read_json(out / "pairs.json")["pairs"], [])
        self.assertIsNone(summary["verified_wall_coverage"])
        self.assertIsNone(summary["verified_photo_coverage"])
        a, b, c = read_json(out / "review.json")["buildings"]
        self.assertIn("archive_summary_only", a["reasons"])
        self.assertTrue(b["addressless"])
        self.assertIn("metadata_only", c["reasons"])
        obs = read_json(out / "observations.json")
        self.assertEqual(len(obs), 3)
        common, = [o for o in obs if o["provider"] == "commons"]
        self.assertEqual(common["frames"][0]["capture_precision"], "year")
        self.assertEqual(common["frames"][0]["captured_at"]["end"], "2019-12-31T23:59:59.999999Z")
        nested, = [o for o in obs if o["side"] == "courtyard"]
        self.assertEqual(nested["registry_ids"], [B])
        self.assertEqual(nested["frames"][0]["hint"]["courtyard"]["registry_id"], A)
        street, = [o for o in obs if o["side"] == "street"]
        self.assertEqual([f["image_id"] for f in street["frames"]],
                         ["mapillary:201", "mapillary:202"])
        self.assertEqual(street["provenance"]["original_group"]["image_ids"], ["201", "202"])
        self.assertEqual(before, [upstream.hashes(p) for p in inputs])
        self.collect("wrong-year", *flags, registry=self.t.registry, cutoff=LATE, error="cutoff")
        self.collect("wrong-parent", *flags, error="registry")
        changed = shutil.copytree(run, self.root / "altered-source")
        with (changed / "observations.json").open("ab") as stream:
            stream.write(b" ")
        self.collect("changed-artifact", "--mapillary-run", changed, registry=self.t.registry,
                     error="Hash mismatch")
        self.assertEqual(before, [upstream.hashes(p) for p in inputs])

    def test_partial_unavailable_and_missing_sources(self):
        partial = self.t.capture("partial", [upstream.page(), upstream.page(),
                                            upstream.page(upstream.frame(1), url=upstream.NEXT),
                                            (500, {})])
        failed = self.t.capture("unavailable", [(429, {})])
        for name, path, expected in (
                ("partial-review", partial, ["searched_no_matches"] * 2 + ["partial"]),
                ("failed-review", failed, ["source_unavailable", "not_searched", "not_searched"])):
            out = self.collect(name, "--mapillary-run", path, registry=self.t.registry)
            statuses = read_json(out / "review.json")["buildings"]
            self.assertEqual([b["sources"]["mapillary"] for b in statuses], expected)
            s = read_json(out / "summary.json")
            self.assertTrue(s["counts_are_lower_bounds"])
            self.assertIsNone(s["comparison"]["archive"])
            self.assertIsNone(s["comparison"]["commons"])
            self.assertIsNone(s["comparison"]["mapillary"]["union_fraction"])
        result = self.collect("empty")
        self.assertEqual(read_json(result / "summary.json")["stages"]["observed"]["excluded"],
                         [A, B, C])


    def test_p1_deduplication_order_and_review(self):
        out = self.collect("prep", *self.flags)
        pairs = out / "pairs.json"
        pair, = read_json(pairs)["pairs"]
        self.assertEqual((pair["pair_id"], pair["registry_id"], pair["wall_candidate_id"]),
                         ("p1", B, "wall-a"))
        self.assertEqual(set(pair), {"pair_id", "registry_id", "wall_candidate_id",
                                     "reference", "source"})
        for role, name, stamp in (("reference", "early", EARLY), ("source", "late", LATE)):
            path = self.files / (name + ".png")
            self.assertEqual(pair[role], {"image_id": "local:" + name, "path": path.name,
                                          "captured_at": stamp, "available_at": stamp,
                                          "sha256": sha256(path)})
        with Image.open(self.files / "early.png") as ref, \
                Image.open(self.files / "late.png") as src:
            np.testing.assert_array_equal(np.asarray(ref)[:-2, :-3], np.asarray(src)[2:, 3:])
        reasons = read_json(out / "review.json")["buildings"][1]["reasons"]
        for why in ("duplicate_bytes", "one_year_only", "uncertain_year",
                    "availability_after_cutoff"):
            self.assertIn(why, reasons)
        stages = read_json(out / "summary.json")["stages"]
        self.assertEqual(stages["approved_media"]["both"], [B])
        self.assertEqual(stages["paired"]["courtyard"], [B])
        for stage in stages.values():
            self.assertEqual(stage["count"] + len(stage["excluded"]), 3)
        self.media["observations"].reverse()
        write_json(self.manifest, self.media)
        cd = self.cd("producer", registration(pairs))
        flags = [*self.flags, *cd, "--method", "absent"]
        before = upstream.hashes(cd[1].parent)
        replay = self.collect("geometry", *flags)
        self.assertEqual((replay / "pairs.json").read_bytes(), pairs.read_bytes())
        result, = read_json(replay / "review.json")["pairs"]
        self.assertEqual(result["decision"], "pending")
        self.assertTrue(result["potential_overlap"])
        self.assertEqual((result["side"], result["segment"]), ("courtyard", [0, 0, 0]))
        self.assertEqual(result["groups"], {"reference": "local:early", "source": "local:late"})
        missing, measured = result["methods"]
        self.assertEqual(missing["status"], "pending")
        self.assertEqual(measured, registration(pairs)["results"][0])
        self.assertEqual(measured["source_to_reference"], BACK)
        self.assertEqual(read_json(replay / "summary.json")["stages"]["confirmed"]["count"], 0)
        self.assertEqual(read_json(replay / "run.json")["input_sha256"]["cd_results"],
                         sha256(cd[1]))

        evidence = {"pair_id": "p1", "reviewer": "synthetic", "independent": True,
                    "reference_sha256": pair["reference"]["sha256"],
                    "source_sha256": pair["source"]["sha256"], "basis": "controlled source views",
                    "building": "confirmed", "wall": "confirmed", "common_region": "confirmed",
                    "region": "central pier between the openings"}
        for name, change, expected in (
                ("accepted", {}, "confirmed"),
                ("repeated", {"wall": "rejected", "risks": ["repeated_bays"]}, "rejected"),
                ("cluster", {"risks": ["window_cluster"]}, "pending"),
                ("unsupported", {"independent": False}, "pending"),
                ("no-region", {"region": ""}, "pending")):
            path = self.root / (name + ".json")
            write_json(path, {"schema": "geo-004-reviews-v1", "pairs_sha256": sha256(pairs),
                              "reviews": [{**evidence, **change}]})
            run = self.collect(name, *flags, "--reviews", path)
            row, = read_json(run / "review.json")["pairs"]
            self.assertEqual(row["decision"], expected)
            self.assertEqual(row["methods"], result["methods"])
            ids = read_json(run / "summary.json")["stages"]["confirmed"]["ids"]
            self.assertEqual(ids, [B] if expected == "confirmed" else [])
        self.assertEqual(upstream.hashes(cd[1].parent), before)

    def test_year_intervals_cutoff_and_independent_passes(self):
        early, late, _, alternative = self.media["observations"][:4]
        year = {"start": "2019-01-01T00:00:00Z", "end": "2019-12-31T23:59:59.999999Z"}
        early = dict(early, captured_at=year, available_at="2020-01-01T00:00:00Z")
        late = dict(late, available_at=CUTOFF)
        other = dict(alternative, side=early["side"], wall_candidate_id="wall-a",
                     segment=early["segment"], captured_at=EARLY, available_at=EARLY)
        for name, change, why in (
                ("interval", {}, None),
                ("future-publication", {"published_at": "2027-01-01T00:00:00Z"},
                 "publication_after_cutoff"),
                ("availability", {"available_at": {"start": CUTOFF,
                                                   "end": "2026-12-22T00:00:00Z"}},
                 "availability_after_cutoff"),
                ("same-pass", {"group_id": early["group_id"]}, "same_pass"),
                ("unknown", {"captured_at": None}, "unknown_capture"),
                ("rights", {"rights": "unknown"}, "rights_not_approved"),
                ("different", {"side": "street"}, "one_year_only")):
            with self.subTest(case=name):
                rows = [early, dict(late, **change), other, early]
                write_json(self.manifest, {**self.media, "observations": rows})
                out = self.collect(name, *self.flags)
                pairs = read_json(out / "pairs.json")["pairs"]
                reasons = read_json(out / "review.json")["buildings"][1]["reasons"]
                if why:
                    self.assertEqual(pairs, [])
                    self.assertIn(why, reasons)
                else:
                    pair, = pairs
                    self.assertEqual(pair["reference"]["captured_at"], year)
                    self.assertEqual(pair["source"]["available_at"], CUTOFF)
                    self.assertIn("same_year_alternative", reasons)

    def test_media_and_identity_tampering(self):
        early, late = self.media["observations"][:2]
        (self.files / "escape").symlink_to(self.manifest)
        for name, updates, error in (
                ("escape", {"path": "../media.json"}, "escapes"),
                ("symlink", {"path": "escape"}, "escapes"),
                ("absolute", {"path": str(self.files / "early.png")}, "relative"),
                ("id", {"image_id": early["image_id"]}, "Conflicting image ID"),
                ("typed", {"registry_id": "osm/relation/11"}, "registry ID"),
                ("different-owner", {"registry_id": C, "sha256": early["sha256"],
                                     "path": early["path"]}, "Conflicting registry"),
                ("segment", {"segment": [0, 0, 99]}, "Segment"),
                ("provider", {"image_id": "mapillary:101"}, "provider image")):
            with self.subTest(case=name):
                rows = [early, {**late, **updates}]
                write_json(self.manifest, {**self.media, "observations": rows})
                self.collect(name, *self.flags, error=error)
        write_json(self.manifest, self.media)
        self.collect("cutoff", *self.flags, cutoff=LATE, error="cutoff")
        (self.files / "late.png").write_bytes(b"substitution")
        self.collect("changed", *self.flags, error="Hash mismatch")

    def test_registration_contract_and_review_bindings(self):
        pairs = self.collect("prepared", *self.flags) / "pairs.json"
        doc = registration(pairs)
        row, = doc["results"]
        for name, change, error in (
                ("shape", {"source_to_reference": [[1]]}, "3x3"),
                ("singular", {"source_to_reference": [[1, 0, 0]] * 3}, "singular"),
                ("boolean", {"source_to_reference": [[True, 0, 0], *BACK[1:]]}, "3x3"),
                ("quality", {"quality_passed": 1}, "quality"),
                ("hull", {"reference_inlier_hull_fraction": 2}, "hull"),
                ("pixels", {"overlap_pixels": 100000}, "overlap"),
                ("enlarged", {"reference_pixels": 100000}, "native reference"),
                ("horizon", {"source_to_reference": [[1, 0, 0], [0, 1, 0], [1, 0, -30]]},
                 "horizon"),
                ("extra-pair", {"pair_id": "no-such-pair"}, "Unknown")):
            with self.subTest(case=name):
                flags = self.cd("cd-" + name, {**doc, "results": [{**row, **change}]})
                self.collect(name, *self.flags, *flags, error=error)
        for name, change, error in (
                ("duplicate", {"results": [row, row]}, "duplicate"),
                ("bad-list", {"pairs_sha256": "a" * 64}, "digest")):
            flags = self.cd("cd-" + name, {**doc, **change})
            self.collect(name, *self.flags, *flags, error=error)
        others = [{"pair_id": "p1", "status": status, "method": method, "reason": reason,
                   **dict.fromkeys(review.MEASURES)}
                  for status, method, reason in (("failed", "a", "no_fit"),
                                                 ("unavailable", "b", "no_weights"))]
        flags = self.cd("cd-incomplete", {**doc, "results": others})
        pending = self.collect("no-fit", *self.flags, *flags)
        result, = read_json(pending / "review.json")["pairs"]
        self.assertEqual(result["methods"], others)
        self.assertFalse(result["potential_overlap"])
        self.assertEqual(result["decision"], "pending")
        flags = self.cd("cd", doc)
        flags[1].write_bytes(b"not even JSON")
        self.collect("tamper", *self.flags, *flags, error="Hash mismatch")
        item = {"pair_id": "p1", "reference_sha256": "0" * 64, "source_sha256": "1" * 64,
                "building": "confirmed", "wall": "confirmed", "common_region": "confirmed"}
        path = self.root / "reviews.json"
        write_json(path, {"schema": "geo-004-reviews-v1", "pairs_sha256": sha256(pairs),
                          "reviews": [item]})
        self.collect("swapped", *self.flags, "--reviews", path, error="substitution")


    def test_provider_media_cannot_split_or_reassign_a_pass(self):
        source = self.t.collect("frozen", "--example")
        manifest = self.root / "linked.json"
        flags = ["--media-manifest", manifest, "--media-root", self.files,
                 "--mapillary-run", source]
        early, late, _, extra = self.media["observations"][:4]
        anchor = dict(early, registry_id=C, side="street")
        frames = []
        for number, item in zip(("201", "202"), (late, extra)):
            frame = dict(item, image_id="mapillary:" + number, registry_id=C, side="street",
                         source_ref=sha256(source / "run.json"), segment=[0, 0, 0],
                         wall_candidate_id="wall-a")
            for name in ("group_id", "captured_at", "available_at"):
                del frame[name]
            frames.append(frame)
        data = {**self.media, "observations": [anchor, *frames]}
        write_json(manifest, data)
        out = self.collect("linked", *flags, registry=self.t.registry)
        pair, = read_json(out / "pairs.json")["pairs"]
        self.assertEqual(pair["source"]["image_id"], "mapillary:201")
        self.assertEqual(pair["reference"]["image_id"], "local:early")
        self.assertIn("same_pass", read_json(out / "review.json")["buildings"][2]["reasons"])
        for name, update, error in (
                ("pass", {"group_id": "another"}, "provenance"),
                ("origin", {"source_ref": "a" * 64}, "provenance"),
                ("date", {"captured_at": EARLY}, "date mismatch"),
                ("view", {"segment": [0, 0, 2]}, "segment"),
                ("spoof", {"registry_id": B}, "provider image")):
            altered = dict(data, observations=[anchor, {**frames[0], **update}])
            write_json(manifest, altered)
            self.collect(name, *flags, registry=self.t.registry, error=error)
