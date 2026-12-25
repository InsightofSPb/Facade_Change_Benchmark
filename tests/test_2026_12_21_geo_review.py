"""GEO-004 controls. Only procedural files and the offline GEO-003 fixtures."""
import importlib
import io
import json
import shutil
import subprocess
import sys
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
AFTER = "2026-12-21T00:00:01Z"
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
    add("delayed", early[:, ::-1], LATE, available_at=AFTER)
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


def write_cd_fixture(root, doc, context, **overrides):
    """Create a fresh synthetic CD-009 batch without importing the sibling checkout."""
    root.mkdir()
    path = root / "registration.json"
    write_json(path, doc)
    fingerprint = sha256(path)
    config = {"pairs_sha256": doc["pairs_sha256"], "registry_sha256": context["registry_sha256"],
              "as_of": context["as_of"], "methods": sorted({r["method"] for r in doc["results"]})}
    config.update(overrides.pop("config", {}))
    write_json(root / "run.json", {"kind": "diagnostic_registration_batch",
                                   "status": "diagnostic_completed_needs_review",
                                   "config": config, "registration_sha256": fingerprint,
                                   "artifact_sha256": {path.name: fingerprint}, **overrides})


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
                for artifact in ("observations.json", "pairs.json", "review.json", "summary.json"):
                    self.assertFalse((out / artifact).exists())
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

    def cd(self, name, doc, **overrides):
        root = self.root / name
        write_cd_fixture(root, doc, self.media, **overrides)
        return ["--cd-results", root / "registration.json", "--cd-manifest", root / "run.json"]

    def test_frozen_three_source_replay_without_media(self):
        archive, commons = self.t.baselines()
        example = self.t.collect("example", "--example")
        run = self.t.collect("map", "--replay", example, "--archive-summary", archive,
                             "--commons-run", commons)
        inputs = [self.t.registry, commons, run, example]
        before = [upstream.hashes(p) for p in inputs]
        flags = ["--mapillary-run", run, "--commons-run", commons]
        out = self.collect("offline", *flags, registry=self.t.registry)
        hashes = read_json(out / "run.json")["input_sha256"]
        self.assertEqual(hashes, {**read_json(run / "run.json")["input_sha256"],
                                  "mapillary": sha256(run / "run.json")})
        self.assertEqual(hashes["archive"], sha256(archive))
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

    def _courtyard_boundary(self):
        # Move the south edge of A's courtyard between the cameras, just south of B.
        inputs = self.registry / "inputs"
        buildings = read_json(inputs / "buildings.geojson")
        owner, = [f for f in buildings["features"] if f["properties"]["osm_type"] == "relation"]
        for point in owner["geometry"]["coordinates"][1]:
            if point[1] == .002:
                point[1] = .00295
        paths = {"area": inputs / "area.geojson",
                 "buildings": self.root / "2026-12-21-buildings.geojson",
                 "snapshot": self.root / "2026-12-21-snapshot.json"}
        write_json(paths["buildings"], buildings)
        snapshot = read_json(inputs / "snapshot.json")
        write_json(paths["snapshot"], dict(snapshot, buildings_sha256=sha256(paths["buildings"])))
        self.registry = self.t.registry = self.root / "district"
        with redirect_stdout(io.StringIO()):
            review.geo.run(self.registry, paths)
        self.media.update(registry_sha256=sha256(self.registry / "registry.json"),
                          snapshot_sha256=sha256(self.registry / "inputs/snapshot.json"))
        return upstream.frame(101, .0035, .00296), upstream.frame(102, .0035, .00294, ms=1000)

    def _boundary_pass(self, name, first, second, received):
        make_page = upstream.m._page
        stamps = iter(["2026-12-20T23:59:57Z", "2026-12-20T23:59:58Z", received, AFTER])

        def stamped(outcome, status=None, received=None):
            return make_page(outcome, status, next(stamps))

        page = upstream.page
        with patch.object(upstream.m, "_page", side_effect=stamped):
            saved = self.t.capture("mp-" + name, [page(), page(first, url=upstream.NEXT),
                                                  second, page()])
        frozen = self.t.unchanged_replay(saved, "replay-" + name)
        before = upstream.hashes(frozen)
        self.addCleanup(lambda: self.assertEqual(upstream.hashes(frozen), before))
        return frozen

    def _boundary_media(self, source, number, side):
        early, media = self.media["observations"][:2]
        frame = dict(image_id="mapillary:" + number, registry_id=B, side=side, segment=[0, 0, 0],
                     source_ref=sha256(source / "run.json"), wall_candidate_id="wall-a",
                     rights="approved", path=media["path"], sha256=media["sha256"])
        write_json(self.manifest, dict(self.media, observations=[early, frame]))
        return frame

    def test_mapillary_pass_side_uses_all_and_only_eligible_hints(self):
        inside, outside = self._courtyard_boundary()
        page = upstream.page
        for name, first, second, received, eligible, side in (
                ("control", inside, page(), AFTER, ["101"], "courtyard"),
                ("at", inside, page(outside), CUTOFF, ["101", "102"], "unknown"),
                ("later", inside, page(outside), AFTER, ["101"], "courtyard"),
                ("reverse", outside, page(inside), AFTER, ["102"], "unknown")):
            with self.subTest(case=name):
                source = self._boundary_pass(name, first, second, received)
                group, = read_json(source / "observations.json")
                self.assertEqual(group["eligible_image_ids"], eligible)
                self.assertEqual(group["side"], "courtyard" if name == "control" else "unknown")
                flags = ["--mapillary-run", source]
                meta = self.collect("meta-" + name, *flags)
                obs, = read_json(meta / "observations.json")
                self.assertEqual(obs["provenance"], {"original_group": group,
                                                     "run_sha256": sha256(source / "run.json")})
                self.assertEqual(obs["group_id"], "mapillary:" + review.digest(group))
                self.assertEqual(obs["segment"], group["segment"])
                self.assertEqual([f["image_id"] for f in obs["frames"]],
                                 ["mapillary:" + n for n in group["image_ids"]])
                hits = {c["image_id"]: c for c in read_json(source / "candidates.json")}
                for frame in obs["frames"]:
                    hit = hits[frame["hint"]["image_id"]]
                    self.assertEqual(frame["links"], hit["links"])
                    self.assertEqual(frame["camera"]["camera_position"], hit["camera_position"])
                    self.assertEqual(frame["reason"], hit["reason"])
                    withheld = hit["image_id"] not in eligible
                    self.assertEqual(frame["eligible_by_time"], not withheld)
                    self.assertEqual("availability_after_cutoff" in frame["reasons"], withheld)
                dated = read_json(meta / "summary.json")["stages"]["dated"]
                self.assertEqual(dated["courtyard"], [B] if side == "courtyard" else [])
                self.assertEqual(dated["unknown_only"], [B] if side == "unknown" else [])
                self.assertEqual(obs["side"], side)

                self._boundary_media(source, first["id"], side)
                out = self.collect("media-" + name, *flags, *self.flags)
                pairs = read_json(out / "pairs.json")["pairs"]
                self.assertEqual(len(pairs), int(side == "courtyard"))
                for claim in sorted({"courtyard", "street", "unknown"} - {side}):
                    self._boundary_media(source, first["id"], claim)
                    self.collect(name + "-" + claim, *flags, *self.flags,
                                 error="side substitution")

    def test_withheld_mapillary_media_is_checked_but_cannot_supply_a_pair(self):
        inside, outside = self._courtyard_boundary()
        source = self._boundary_pass("mixed", inside, upstream.page(outside), AFTER)
        late = self._boundary_media(source, "102", "courtyard")
        flags = ["--mapillary-run", source, *self.flags]
        out = self.collect("withheld", *flags)
        self.assertEqual(read_json(out / "pairs.json")["pairs"], [])
        group, = [o for o in read_json(out / "observations.json") if o["provider"] == "mapillary"]
        first, second = group["frames"]
        self.assertIn("metadata_only", first["reasons"])
        self.assertIn("availability_after_cutoff", second["reasons"])
        for name, change, error in (
                ("date", {"available_at": CUTOFF}, "date mismatch"),
                ("owner", {"registry_id": C}, "provider image"),
                ("hash", {"sha256": "a" * 64}, "Hash mismatch")):
            write_json(self.manifest, dict(self.media, observations=[dict(late, **change)]))
            self.collect("withheld-" + name, *flags, error=error)

    def test_later_mapillary_page_keeps_exchange_but_changes_review_source(self):
        inside, outside = self._courtyard_boundary()
        control = self._boundary_pass("control", inside, upstream.page(), AFTER)
        media = self._boundary_media(control, "101", "courtyard")
        prep = self.collect("prep", "--mapillary-run", control, *self.flags)
        pairs = prep / "pairs.json"
        row, = read_json(prep / "review.json")["pairs"]
        proof = self.root / "proof.json"
        item = dict(pair_id="p1", reviewer="synthetic", independent=True, basis="courtyard",
                    region="central pier", building="confirmed", wall="confirmed",
                    common_region="confirmed", review_context_sha256=row["review_context_sha256"],
                    reference_sha256=self.media["observations"][0]["sha256"],
                    source_sha256=media["sha256"])
        write_json(proof, dict(schema="geo-004-reviews-v1", pairs_sha256=sha256(pairs),
                               reviews=[item]))
        flags = [*self.flags, *self.cd("stub", registration(pairs)), "--reviews", proof]
        verified = self.collect("verified", "--mapillary-run", control, *flags)
        self.assertEqual(read_json(verified / "review.json")["pairs"][0]["decision"], "confirmed")
        later = self._boundary_pass("later", inside, upstream.page(outside), AFTER)
        self._boundary_media(later, "101", "courtyard")
        out = self.collect("later", "--mapillary-run", later, *flags)
        self.assertEqual((out / "pairs.json").read_bytes(), pairs.read_bytes())
        result, = read_json(out / "review.json")["pairs"]
        self.assertEqual(result["side"], "courtyard")
        self.assertTrue(result["potential_overlap"])
        self.assertNotEqual(result["review_context_sha256"], row["review_context_sha256"])
        self.assertEqual((result["decision"], result["reason"]),
                         ("pending", "review_context_mismatch"))
        self.assertEqual(read_json(out / "summary.json")["stages"]["confirmed"]["ids"], [])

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
        prepared, = read_json(out / "review.json")["pairs"]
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
        self.assertEqual(result["review_context_sha256"], prepared["review_context_sha256"])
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
                    "review_context_sha256": prepared["review_context_sha256"],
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

    def test_diagnostic_batches_preserve_method_outcomes(self):
        pairs = self.collect("prepared", *self.flags) / "pairs.json"
        doc = registration(pairs)
        sift = dict(doc["results"][0], method="sift")
        cascade = dict(sift, method="cascade")
        rejected = dict(sift, quality_passed=False, reason="too few inliers")
        missing = dict(pair_id="p1", method="superpoint_lightglue", status="unavailable",
                       reason="no configuration", **dict.fromkeys(review.MEASURES))
        clean = "diagnostic_completed_needs_review"
        issues = "diagnostic_completed_with_issues"
        for name, status, rows, potential in (
                ("single", clean, [sift], True),
                ("both", clean, [sift, cascade], True),
                ("mixed", issues, [sift, missing], True),
                ("rejected", issues, [rejected], False)):
            with self.subTest(case=name):
                cd = self.cd("cd-" + name, dict(doc, results=rows), status=status)
                before = upstream.hashes(cd[1].parent)
                out = self.collect(name, *self.flags, *cd, "--method", "absent")
                self.assertEqual(upstream.hashes(cd[1].parent), before)
                inputs = read_json(out / "run.json")["input_sha256"]
                self.assertEqual(inputs["cd_manifest"], sha256(cd[3]))
                self.assertEqual(inputs["cd_results"], sha256(cd[1]))
                self.assertEqual((out / "pairs.json").read_bytes(), pairs.read_bytes())
                result, = read_json(out / "review.json")["pairs"]
                methods = {r["method"]: r for r in result["methods"]}
                self.assertEqual(methods.pop("absent")["status"], "pending")
                self.assertEqual(methods, {r["method"]: r for r in rows})
                self.assertIs(result["potential_overlap"], potential)
                for field in (*review.AXES, "decision"):
                    self.assertEqual(result[field], "pending")
                summary = read_json(out / "summary.json")
                self.assertEqual(summary["stages"]["confirmed"]["count"], 0)
                self.assertIsNone(summary["verified_photo_coverage"])
                self.assertIsNone(summary["verified_wall_coverage"])

    def test_only_terminal_diagnostic_batches_can_publish_a_review(self):
        doc = registration(self.collect("prepared", *self.flags) / "pairs.json")
        for status in ("completed", "verifying", "diagnostic_interrupted", "interrupted",
                       "failed", "completed_with_issues", "diagnostic_unknown"):
            with self.subTest(status=status):
                cd = self.cd("cd-" + status, doc, status=status)
                self.collect(status, *self.flags, *cd, error="CD batch status")
        for status in ("completed", "diagnostic_completed_needs_review",
                       "diagnostic_completed_with_issues"):
            with self.subTest(wrong_kind=status):
                cd = self.cd("other-" + status, doc, kind="alignment_and_data_batch",
                             status=status)
                self.collect("wrong-" + status, *self.flags, *cd, error="CD batch kind")

    def test_cd_batch_and_registration_digests_are_independent(self):
        pairs = self.collect("prepared", *self.flags) / "pairs.json"
        doc = registration(pairs)
        stale = "0" * 64
        for name, result, overrides, error in (
                ("index", doc, {"artifact_sha256": {"registration.json": stale}}, "Hash mismatch"),
                ("path", doc, {"artifact_sha256": {"elsewhere/registration.json": stale}},
                 "Missing CD artifact digest"),
                ("top", doc, {"registration_sha256": stale}, "registration_sha256"),
                ("config", doc, {"config": {"pairs_sha256": stale}}, "config.pairs_sha256"),
                ("document", dict(doc, pairs_sha256=stale),
                 {"config": {"pairs_sha256": sha256(pairs)}}, "pair digest"),
                ("registry", doc, {"config": {"registry_sha256": stale}}, "CD registry mismatch"),
                ("cutoff", doc, {"config": {"as_of": EARLY}}, "CD cutoff mismatch"),
                ("method", doc, {"config": {"methods": ["other"]}}, "Undeclared CD method"),
                ("repeated", doc, {"config": {"methods": ["fixture"] * 2}}, "CD method list")):
            with self.subTest(case=name):
                cd = self.cd("cd-" + name, result, **overrides)
                before = upstream.hashes(cd[1].parent)
                self.collect("read-" + name, *self.flags, *cd, error=error)
                self.assertEqual(upstream.hashes(cd[1].parent), before)

    def test_registration_contract_and_review_bindings(self):
        pairs = self.collect("prepared", *self.flags) / "pairs.json"
        doc = registration(pairs)
        row, = doc["results"]
        for name, change, error in (
                ("shape", {"source_to_reference": [[1]]}, "3x3"),
                ("singular", {"source_to_reference": [[1, 0, 0]] * 3}, "singular"),
                ("boolean", {"source_to_reference": [[True, 0, 0], *BACK[1:]]}, "3x3"),
                ("quality", {"quality_passed": 1}, "quality"),
                ("unmeasured", {"quality_passed": None}, "quality"),
                ("unexplained", {"quality_passed": False}, "reason"),
                ("failed-metrics", {"status": "failed", "reason": "no fit",
                                    "quality_passed": None}, "measurements"),
                ("unavailable-gate", {"status": "unavailable", "reason": "no config"},
                 "measurements"),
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
        flags = self.cd("cd-incomplete", {**doc, "results": others},
                        status="diagnostic_completed_with_issues")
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
        hit = next(h for h in read_json(source / "candidates.json") if h["image_id"] == "201")
        before = upstream.hashes(source)
        for tag in ("a", "z"):
            with self.subTest(copy=tag):
                path = self.files / (tag + "-copy.png")
                shutil.copyfile(self.files / late["path"], path)
                alias = dict(anchor, image_id="local:copy", source_ref="copied-201",
                             group_id="copy", path=path.name, sha256=late["sha256"],
                             captured_at=hit["captured_at"],
                             available_at=hit["first_known_available_at"])
                rows = [alias, *reversed(data["observations"])]
                write_json(manifest, dict(data, observations=rows))
                run = self.collect("linked-" + tag, *flags, registry=self.t.registry)
                pairs = read_json(run / "pairs.json")["pairs"]
                self.assertEqual([p["source"]["sha256"] for p in pairs], [late["sha256"]])
                reasons = read_json(run / "review.json")["buildings"][2]["reasons"]
                self.assertIn("duplicate_bytes", reasons)
                self.assertIn("same_pass", reasons)
        self.assertEqual(upstream.hashes(source), before)
        for name, update, error in (
                ("pass", {"group_id": "another"}, "provenance"),
                ("origin", {"source_ref": "a" * 64}, "provenance"),
                ("date", {"captured_at": EARLY}, "date mismatch"),
                ("view", {"segment": [0, 0, 2]}, "segment"),
                ("spoof", {"registry_id": B}, "provider image")):
            altered = dict(data, observations=[anchor, {**frames[0], **update}])
            write_json(manifest, altered)
            self.collect(name, *flags, registry=self.t.registry, error=error)

    def test_local_copy_connects_passes_without_losing_independent_dates(self):
        early, late, _, other, _, delayed = self.media["observations"]
        copy = self.files / "a-copy.png"
        shutil.copyfile(self.files / late["path"], copy)
        alias = dict(late, image_id="local:alias", source_ref="alias", group_id="alias",
                     path=copy.name)
        sibling = dict(other, group_id=late["group_id"], wall_candidate_id="wall-a",
                       side=late["side"], segment=late["segment"])
        independent = dict(delayed, image_id="local:independent", available_at=CUTOFF)
        for extra in ([], [independent]):
            rows = [early, late, sibling, alias, *extra]
            expected = {late["sha256"]} | {f["sha256"] for f in extra}
            for reverse in (False, True):
                with self.subTest(extra=bool(extra), reverse=reverse):
                    ordered = rows[::-1] if reverse else rows
                    write_json(self.manifest, dict(self.media, observations=ordered))
                    run = self.collect(f"copies-{len(extra)}-{reverse}", *self.flags)
                    pairs = read_json(run / "pairs.json")["pairs"]
                    self.assertEqual(len(pairs), len(expected))
                    self.assertEqual({p["source"]["sha256"] for p in pairs}, expected)
                    self.assertEqual({p["reference"]["image_id"] for p in pairs}, {"local:early"})

    def test_only_evidence_available_by_cutoff_can_veto_a_pair(self):
        early, late, _, other, _, delayed = self.media["observations"]
        base = [early, late]
        write_json(self.manifest, dict(self.media, observations=base))
        prep = self.collect("original", *self.flags)
        original, = read_json(prep / "review.json")["pairs"]
        alias = dict(delayed, path=late["path"], sha256=late["sha256"], wall_candidate_id="wall-x")
        sibling = dict(other, group_id=late["group_id"], captured_at="2023-01-01T00:00:01Z",
                       available_at=delayed["available_at"])
        for kind, conflict, why in (
                ("copy", alias, "conflicting_copy_metadata"),
                ("wall", dict(sibling, side=late["side"], segment=late["segment"]),
                 "ambiguous_wall"),
                ("side", dict(sibling, wall_candidate_id="wall-a"), "ambiguous_view")):
            for reverse in (False, True):
                for when in ("after", "at"):
                    with self.subTest(kind=kind, reverse=reverse, when=when):
                        extra = dict(conflict)
                        if when == "at":
                            extra["available_at"] = CUTOFF
                        entries = [*base, extra]
                        if reverse:
                            entries.reverse()
                        write_json(self.manifest, dict(self.media, observations=entries))
                        run = self.collect(f"{kind}-{when}-{reverse}", *self.flags)
                        report = read_json(run / "review.json")
                        if when == "at":
                            self.assertEqual(report["pairs"], [])
                            self.assertIn(why, report["buildings"][1]["reasons"])
                            continue
                        obs = read_json(run / "observations.json")
                        withheld, = [f for o in obs for f in o["frames"]
                                     if f["image_id"] == extra["image_id"]]
                        self.assertFalse(withheld["eligible_by_time"])
                        self.assertIn("availability_after_cutoff", withheld["reasons"])
                        self.assertEqual((run / "pairs.json").read_bytes(),
                                         (prep / "pairs.json").read_bytes())
                        self.assertEqual(report["pairs"], [original])
                        self.assertNotIn(why, report["buildings"][1]["reasons"])
        for flag, change, error in (("owner", {"registry_id": C}, "Conflicting registry"),
                                    ("hash", {"sha256": "a" * 64}, "Hash mismatch")):
            write_json(self.manifest, dict(self.media, observations=[*base, {**alias, **change}]))
            self.collect("invalid-late-" + flag, *self.flags, error=error)

    def test_independent_review_binds_the_exact_view_and_source(self):
        early, late = self.media["observations"][:2]
        base = [early, late]
        write_json(self.manifest, dict(self.media, observations=base))
        prep = self.collect("prep", *self.flags)
        pair, = read_json(prep / "review.json")["pairs"]
        binding = pair["review_context_sha256"]
        pairs = prep / "pairs.json"
        cd = self.cd("producer", registration(pairs))
        proof = self.root / "proof.json"
        item = {"pair_id": "p1", "reviewer": "synthetic", "independent": True,
                "reference_sha256": early["sha256"], "source_sha256": late["sha256"],
                "building": "confirmed", "wall": "confirmed", "common_region": "confirmed",
                "basis": "courtyard edge 0 only", "region": "central pier"}
        for name, rows, verdict in (
                ("reordered", base[::-1], "confirmed"),
                ("edge", [dict(f, segment=[0, 0, 1]) for f in base], "confirmed"),
                ("side", [dict(f, side="street") for f in base], "confirmed"),
                ("pass", [dict(early, group_id="another"), late], "confirmed"),
                ("origin", [early, dict(late, source_ref="another")], "confirmed"),
                ("stale-rejection", [early, dict(late, group_id="another")], "rejected"),
                ("missing", base, "confirmed")):
            with self.subTest(case=name):
                evidence = dict(item, wall=verdict)
                if name != "missing":
                    evidence["review_context_sha256"] = binding
                write_json(proof, {"schema": "geo-004-reviews-v1", "pairs_sha256": sha256(pairs),
                                   "reviews": [evidence]})
                write_json(self.manifest, dict(self.media, observations=rows))
                run = self.collect(name, *self.flags, *cd, "--reviews", proof)
                self.assertEqual((run / "pairs.json").read_bytes(), pairs.read_bytes())
                result, = read_json(run / "review.json")["pairs"]
                self.assertTrue(result["potential_overlap"])
                ids = read_json(run / "summary.json")["stages"]["confirmed"]["ids"]
                if name == "reordered":
                    self.assertEqual((result["decision"], ids), ("confirmed", [B]))
                    self.assertEqual(result["review_context_sha256"], binding)
                else:
                    self.assertEqual((result["decision"], ids), ("pending", []))
                    self.assertTrue(all(result[k] == "pending" for k in review.AXES))
                    self.assertIsNone(result["evidence"])
                    if name == "missing":
                        self.assertEqual(result["reason"], "missing_review_context")
                    else:
                        self.assertEqual(result["reason"], "review_context_mismatch")
                        self.assertNotEqual(result["review_context_sha256"], binding)
        self.assertRegex(binding, "^[0-9a-f]{64}$")
        write_json(proof, {"schema": "geo-004-reviews-v1", "pairs_sha256": sha256(pairs),
                           "reviews": [dict(item, review_context_sha256="bad")]})
        self.collect("invalid-binding", *self.flags, *cd, "--reviews", proof,
                     error="Invalid review_context_sha256")


def make_exchange_control(root):
    """Only for make_control's procedural media. Never infer real grants from a file."""
    root = Path(root)
    doc = make_control(root)
    grants = [{"image_id": row["image_id"], "analysis": "approved", "display": "unknown",
               "decided_at": CUTOFF, "reviewer": "fixture", "evidence": "Synthetic CPU control"}
              for row in doc["observations"]]
    write_json(root / "permissions.json", {
        "schema": "geo-007-permissions-v1", "media_sha256": sha256(root / "media.json"),
        "decisions": grants})


class ExchangeTests(unittest.TestCase):
    def setUp(self):
        self.t = upstream.MapillaryTests()
        self.t.setUp()
        self.addCleanup(self.t.doCleanups)
        self.root = self.t.root
        self.src = self.root / "control"
        with redirect_stdout(io.StringIO()):
            make_exchange_control(self.src)
        self.module = importlib.import_module("facade_change.2026-12-25_geo_exchange")
        self.manifest = self.src / "media.json"
        self.permissions = self.src / "permissions.json"
        self.media = read_json(self.manifest)
        self.grants = read_json(self.permissions)

    def save(self, rows, grants):
        write_json(self.manifest, dict(self.media, observations=rows))
        write_json(self.permissions, dict(self.grants, media_sha256=sha256(self.manifest),
                                          decisions=grants))

    def exchange(self, name, *flags, image="local:early", registry=None, error=None):
        out = self.root / name
        args = ["--registry-run", registry or self.src / "registry",
                "--media-root", self.src / "media",
                "--media-manifest", self.manifest, "--permissions", self.permissions,
                "--as-of", CUTOFF, "--image-id", image, *flags, "--out", out]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            if error:
                with self.assertRaises(SystemExit) as exc:
                    self.module.main(list(map(str, args)))
                self.assertEqual(exc.exception.code, 1)
                self.assertRegex(err.getvalue(), error)
                self.assertFalse((out / "geo/pairs.json").exists())
            else:
                self.module.main(list(map(str, args)))
        run = read_json(out / "run.json")
        last = json.loads((out / "events.jsonl").read_text().splitlines()[-1])
        self.assertEqual(run["status"], "failed" if error else "completed")
        self.assertEqual(last["event_type"], run["status"])
        self.assertEqual(run["actual_http_requests"], 0)
        for path, checksum in run["artifact_sha256"].items():
            self.assertEqual(sha256(out / path), checksum)
        return out

    def test_native_frame_and_cd_round_trip(self):
        before = upstream.hashes(self.src)
        prep = self.exchange("prep", "--procedural")
        pairs = prep / "geo/pairs.json"
        pair, = read_json(pairs)["pairs"]
        self.assertEqual([pair[r]["image_id"] for r in ("reference", "source")],
                         ["local:early", "local:late"])
        self.assertEqual((pair["registry_id"], pair["wall_candidate_id"]), (B, "wall-a"))
        binding = read_json(prep / "frame.json")
        self.assertEqual(binding["image_id"], "local:early")
        self.assertIsNone(binding["split"])
        self.assertIsNone(binding["building_id"])
        self.assertEqual(binding["available_at"], EARLY)
        self.assertEqual(binding["sha256"], sha256(self.src / "media/early.png"))
        self.assertEqual(binding["known_pixels"], 0)
        self.assertEqual(binding["shape"], [192, 256, 3])
        with np.load(prep / "frame.npz", allow_pickle=False) as data:
            self.assertFalse(data["valid"].any())
            self.assertEqual(self.module.s1.hash_array(data["rgb"]), binding["rgb_sha256"])
        self.assertEqual(binding["category_to_channel"],
                         [{"category_id": 17, "channel": 0}, {"category_id": 42, "channel": 1}])
        with np.load(prep / "prediction.npz", allow_pickle=False) as data:
            self.assertEqual(data["scores"].shape, (2, 192, 256))
        cd = self.root / "cd"
        subprocess.run([sys.executable, "-s", "-B", "-m", "facade_change", "batch",
                        "--geo-pairs", pairs, "--media-root", self.src / "media",
                        "--methods", "sift", "--device", "cpu", "--limit", "0", "--out", cd],
                       check=True, stdout=subprocess.PIPE)
        manifest, result = cd / "run.json", cd / "registration.json"
        flags = ["--prepared", prep, "--cd-manifest", manifest, "--cd-results", result,
                 "--cd-sha256", sha256(manifest), sha256(result)]
        frozen = upstream.hashes(prep), upstream.hashes(cd)
        checked = self.exchange("checked", *flags)
        self.assertEqual(pairs.read_bytes(), (checked / "geo/pairs.json").read_bytes())
        review_row, = read_json(checked / "geo/review.json")["pairs"]
        self.assertEqual((review_row["side"], review_row["segment"]), ("courtyard", [0, 0, 0]))
        self.assertEqual(review_row["decision"], "pending")
        row, = review_row["methods"]
        self.assertTrue(row["quality_passed"])
        self.assertEqual((row["overlap_pixels"], row["reference_pixels"]), (48070, 49152))
        transform = np.asarray(row["source_to_reference"])
        self.assertLess(np.linalg.norm(transform[:2, 2] - [-3, -2]), .05)
        summary = read_json(checked / "summary.json")
        self.assertTrue(summary["cd_ready"])
        self.assertEqual(summary["stages"]["confirmed"]["count"], 0)
        self.assertEqual(summary["stages"]["registered"]["ids"], [B])
        self.assertEqual(summary["inspect"], [B])
        self.assertEqual(summary["needs_another_image"], [])
        self.assertIsNone(summary["verified_wall_coverage"])
        self.assertEqual(summary["prediction_sha256"], sha256(prep / "prediction.npz"))
        counts = read_json(checked / "audit.json")["counts"]
        self.assertEqual(counts, dict(discovered=1, eligible_media=1, independent_dates=1,
                                      paired=1, assessed=1, pending=1, confirmed=0, rejected=0))
        for i in (-2, -1):
            stale = flags.copy()
            stale[i] = "0" * 64
            self.exchange(f"wrong-{i}", *stale, error="Hash mismatch")
        damaged = shutil.copytree(cd, self.root / "damaged")
        doc = read_json(result)
        doc["results"][0]["source_to_reference"][0][2] = 3
        write_json(damaged / result.name, doc)
        changed = ["--prepared", prep, "--cd-manifest", damaged / manifest.name,
                   "--cd-results", damaged / result.name, "--cd-sha256"]
        self.exchange("changed", *changed, *flags[-2:], error="Hash mismatch")
        # Even a new pair of matching file hashes cannot reverse the child transform.
        index = read_json(manifest)
        checksum = sha256(damaged / result.name)
        index["registration_sha256"] = index["artifact_sha256"][result.name] = checksum
        write_json(damaged / manifest.name, index)
        self.exchange("reversed", *changed, sha256(damaged / manifest.name), checksum,
                      error="CD projection mismatch")
        self.exchange("retry", *flags)
        self.assertEqual(frozen, (upstream.hashes(prep), upstream.hashes(cd)))
        self.assertEqual(before, upstream.hashes(self.src))

    def test_single_frame_permissions_and_one_pass(self):
        early, late = self.media["observations"][:2]
        first, second = self.grants["decisions"][:2]
        future = dict(first, decided_at="2026-12-21T00:00:00.000001Z", display="approved")
        # No pixel file is available. Even hashing it before checking rights would fail.
        for mode, decisions, reason in (
                ("missing", [], "missing_permission"),
                ("late", [future], "permission_after_cutoff"),
                ("denied", [dict(first, analysis="denied", display="approved")], "analysis_denied"),
                ("unknown", [dict(first, analysis="unknown", display="approved")],
                 "analysis_unknown")):
            with self.subTest(mode=mode), patch.object(self.module.s1, "state") as predict:
                self.save([dict(early, path="absent.png")], decisions)
                out = self.exchange(mode, "--procedural")
                predict.assert_not_called()
                self.assertIsNone(read_json(out / "frame.json"))
                self.assertFalse((out / "prediction.npz").exists())
                self.assertEqual(read_json(out / "geo/pairs.json")["pairs"], [])
                permission = read_json(out / "audit.json")["permissions"]["local:early"]
                self.assertEqual(permission["reason"], reason)
        # Later evidence must not displace a timely independent decision.
        self.save([early], [dict(future, analysis="denied"), first])
        out = self.exchange("single", "--procedural")
        summary = read_json(out / "summary.json")
        self.assertTrue(summary["s1_frame"])
        self.assertFalse(summary["cd_ready"])
        self.assertEqual(summary["needs_another_image"], [B])
        self.assertEqual(summary["pairs"], 0)
        self.assertEqual(read_json(out / "frame.json")["permission"]["display"], "unknown")
        self.save([early, dict(late, path="absent.png")],
                  [first, dict(second, display="approved", decided_at=AFTER)])
        withheld = self.exchange("withheld", "--procedural")
        self.assertTrue(read_json(withheld / "summary.json")["s1_frame"])
        self.assertEqual(read_json(withheld / "geo/pairs.json")["pairs"], [])
        self.save([early, dict(late, group_id=early["group_id"])], [first, second])
        one = self.exchange("same-pass", "--procedural")
        summary = read_json(one / "summary.json")
        self.assertEqual((summary["independent_dates"], summary["pairs"]), (0, 0))

    def test_rgb_prediction_and_region_integrity(self):
        from tests.test_2026_12_18_geo_commons import reindex

        row, grant = self.media["observations"][0], self.grants["decisions"][0]
        self.save([dict(row, sha256="0" * 64)], [grant])
        self.exchange("bad-rgb", "--procedural", error="Hash mismatch")
        self.save([row], [grant])
        first = self.exchange("first", "--procedural")
        before = upstream.hashes(first)
        repeat = self.exchange("repeat", "--procedural")
        self.assertEqual(sha256(first / "prediction.npz"), sha256(repeat / "prediction.npz"))
        with np.load(first / "prediction.npz", allow_pickle=False) as arrays:
            wrong = dict(arrays, scores=arrays["scores"][:, :-1])
        broken = self.root / "wrong-grid"
        checksum = self.module.atomic_npz(broken / "prediction.npz", wrong)
        with self.assertRaisesRegex(ValueError, "native-grid"):
            self.module._prediction(broken, read_json(first / "frame.json"), checksum,
                                    self.module.s1.synthetic_config(), review.Fingerprints())
        copy = shutil.copytree(first, self.root / "copy")
        with (copy / "prediction.npz").open("ab") as stream:
            stream.write(b"changed")
        self.exchange("bad-prediction", "--prepared", copy, error="Hash mismatch")
        for key, value in (("rgb_sha256", "0" * 64), ("category_to_channel", [
                {"category_id": 17, "channel": 1}, {"category_id": 42, "channel": 0}])):
            altered = shutil.copytree(first, self.root / key)
            frame = read_json(altered / "frame.json")
            frame[key] = value
            reindex(altered, "frame.json", frame)
            self.exchange("bad-" + key, "--prepared", altered, error="Changed frame or region")
        self.save([dict(row, segment=[0, 0, 1])], [grant])
        other = self.exchange("other", "--procedural")
        self.assertEqual(read_json(first / "frame.json")["rgb_sha256"],
                         read_json(other / "frame.json")["rgb_sha256"])
        self.exchange("bad-region", "--prepared", first, error="Changed frame or region")
        with self.assertRaisesRegex(ValueError, "prediction binding"):
            self.module._prediction(other, read_json(first / "frame.json"),
                                     sha256(other / "prediction.npz"),
                                     self.module.s1.synthetic_config(), review.Fingerprints())
        self.save([row], [grant])
        self.exchange("retry", "--prepared", first)
        self.assertEqual(upstream.hashes(first), before)

    def test_stale_review_remains_pending(self):
        prep = self.exchange("prep", "--procedural")
        pair, = read_json(prep / "geo/pairs.json")["pairs"]
        stale = {"pair_id": "p1", "review_context_sha256": "0" * 64,
                 "reference_sha256": pair["reference"]["sha256"],
                 "source_sha256": pair["source"]["sha256"],
                 "building": "confirmed", "wall": "confirmed", "common_region": "confirmed",
                 "reviewer": "fixture", "basis": "old view", "independent": True, "region": "pier"}
        proof = self.root / "stale.json"
        write_json(proof, dict(schema="geo-004-reviews-v1", reviews=[stale],
                               pairs_sha256=sha256(prep / "geo/pairs.json")))
        checked = self.exchange("checked", "--prepared", prep, "--reviews", proof)
        item, = read_json(checked / "geo/review.json")["pairs"]
        self.assertEqual((item["decision"], item["reason"]), ("pending", "review_context_mismatch"))
        self.assertTrue(all(item[k] == "pending" for k in review.AXES))

    def test_existing_split_and_preflight(self):
        frozen = self.src / "registry/inputs"
        buildings = read_json(frozen / "buildings.geojson")
        target, = [f for f in buildings["features"] if f["properties"]["osm_id"] == 11]
        target["properties"]["project_link"] = dict(
            building_id="house-b", metadata_status="reviewed", reviewer="fixture",
            match_basis="footprint_review", evidence="Synthetic block B")
        # A separate synthetic registry with an existing assignment. Never edit make_control.
        self.src = self.root / "linked"
        self.src.mkdir()
        shutil.copytree(self.root / "control/media", self.src / "media")
        paths = {k: self.src / name for k, name in (("buildings", "buildings.geojson"),
                 ("split", "split.json"), ("snapshot", "snapshot.json"))}
        paths["area"] = frozen / "area.geojson"
        write_json(paths["buildings"], buildings)
        write_json(paths["split"], dict(mode="reviewed", development_only=False,
                                        building_assignments={"house-b": "val"}))
        write_json(paths["snapshot"], dict(
            read_json(frozen / "snapshot.json"), buildings_sha256=sha256(paths["buildings"]),
            split_sha256=sha256(paths["split"])))
        registry = self.src / "registry"
        with redirect_stdout(io.StringIO()):
            review.geo.run(registry, paths)
        self.media.update(registry_sha256=sha256(registry / "registry.json"),
                          snapshot_sha256=sha256(registry / "inputs/snapshot.json"))
        self.manifest, self.permissions = self.src / "media.json", self.src / "permissions.json"
        self.save(self.media["observations"][:2], self.grants["decisions"][:2])
        ontology = self.root / "ontology.json"
        write_json(ontology, self.module.s1.synthetic_config())
        with patch.object(self.module.s1, "state") as predict:
            out = self.exchange("preflight", "--ontology", ontology)
            predict.assert_not_called()
        data = self.module.s1.PreparedData(out / "dataset", splits=("val",))
        self.assertEqual(data.image_ids("val"), ["local:early"])
        self.assertEqual(data.images["local:early"]["building_id"], "house-b")
        rgb, packed, _ = data.load_image("local:early")
        self.assertFalse(packed.any())
        self.assertEqual(self.module.s1.hash_array(rgb),
                         read_json(out / "frame.json")["rgb_sha256"])
        self.assertFalse((out / "prediction.npz").exists())
        self.assertTrue(read_json(out / "summary.json")["cd_ready"])

    def mapillary_fixture(self):
        fixture = upstream.MapillaryMediaTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        return fixture

    def mapillary_input(self, root, analysis="approved"):
        self.src = root
        self.manifest = root / "media.json"
        self.permissions = self.root / (root.name + "-" + analysis + ".json")
        if self.permissions.exists():
            return
        display = "approved" if analysis == "denied" else "unknown"
        decisions = [dict(self.grants["decisions"][0], image_id=row["image_id"],
                          analysis=analysis, display=display)
                     for row in read_json(self.manifest)["observations"]]
        write_json(self.permissions, dict(self.grants, media_sha256=sha256(self.manifest),
                                          decisions=decisions))

    def test_mapillary_receipt_cutoff_and_readback(self):
        fixture = self.mapillary_fixture()
        stamps = ("2026-12-20T23:59:59.999999Z", CUTOFF, "2026-12-21T00:00:00.000001Z")
        runs = [fixture.collect(f"import-{i}", item=dict(
            fixture.item, receipt=dict(fixture.item["receipt"], received_at=stamp)))
            for i, stamp in enumerate(stamps)]
        original = upstream.hashes(fixture.root)
        self.assertEqual(sha256(runs[0] / "media.json"), sha256(runs[1] / "media.json"))
        common = dict(image="mapillary:201", registry=fixture.registry)
        flags = ["--mapillary-run", fixture.source]
        self.mapillary_input(runs[0])
        missing = self.exchange("no-receipt", "--procedural", *flags, **common)
        self.assertFalse(read_json(missing / "summary.json")["s1_frame"])
        reason = read_json(missing / "audit.json")["permissions"]["mapillary:201"]["reason"]
        self.assertEqual(reason, "missing_mapillary_receipt")

        prepared, bindings = [], []
        for i, root in enumerate(runs[:2]):
            self.mapillary_input(root)
            evidence = ["--mapillary-receipt", root, fixture.root / f"import-{i}-review.json"]
            out = self.exchange(f"prep-{i}", "--procedural", *flags, *evidence, **common)
            prepared.append(out)
            frame = read_json(out / "frame.json")
            proof = read_json(root / "provenance.json")
            self.assertEqual(frame["available_at"], upstream.m.EXAMPLE_TIME)
            self.assertEqual(frame["metadata_available_at"], proof["metadata_available_at"])
            self.assertEqual(frame["file_received_at"], stamps[i])
            self.assertEqual(frame["permission"]["decided_at"], CUTOFF)
            entry = read_json(out / "audit.json")["mapillary_receipts"]["mapillary:201"]
            self.assertEqual(entry["file_received_at"], proof["receipt"]["received_at"])
            self.assertEqual(entry["media_run_sha256"], sha256(root / "run.json"))
            self.assertEqual(entry["receipt_sha256"], review.digest(proof["receipt"]))
            with np.load(out / "prediction.npz", allow_pickle=False) as data:
                bindings.append(data["binding"].tobytes())
                self.assertEqual(bindings[-1].hex(), review.digest(frame))
        self.assertNotEqual(*bindings)
        for i, root in enumerate(runs[:2]):
            self.mapillary_input(root)
            evidence = ["--mapillary-receipt", root, fixture.root / f"import-{i}-review.json"]
            self.exchange(f"cross-{i}", "--prepared", prepared[1 - i], *flags, *evidence,
                          error="Changed frame or region", **common)
            retry = self.exchange(f"retry-{i}", "--prepared", prepared[i], *flags,
                                  *evidence, **common)
            self.assertEqual(read_json(retry / "frame.json")["file_received_at"], stamps[i])
        self.mapillary_input(runs[2])
        self.assertEqual(read_json(self.manifest)["observations"], [])
        self.assertIn("file_after_cutoff", read_json(self.src / "summary.json")["reasons"])
        late = self.exchange("late", "--procedural", *flags, "--mapillary-receipt", runs[2],
                             fixture.root / "import-2-review.json", **common)
        self.assertEqual(read_json(late / "summary.json")["reason"], "no_approved_media")
        self.assertIsNone(read_json(late / "frame.json"))
        self.assertFalse((late / "prediction.npz").exists())
        self.assertEqual(read_json(late / "geo/pairs.json")["pairs"], [])
        self.assertEqual(upstream.hashes(fixture.root), original)

    def test_mapillary_receipt_evidence_and_permissions(self):
        from tests.test_2026_12_18_geo_commons import reindex

        fixture = self.mapillary_fixture()
        local = fixture.collect("file")
        replay = fixture.collect("replay", "--media-replay", local)
        original = upstream.hashes(fixture.root)
        decision = fixture.root / "file-review.json"
        flags = ["--procedural", "--mapillary-run", fixture.source, "--mapillary-receipt"]
        common = dict(image="mapillary:201", registry=fixture.registry)
        self.mapillary_input(local, "denied")
        with patch.object(upstream.media, "run") as verify:
            out = self.exchange("denied", *flags, local, decision, **common)
            verify.assert_not_called()
        permission = read_json(out / "audit.json")["permissions"]["mapillary:201"]
        self.assertEqual((permission["display"], permission["reason"]),
                         ("approved", "analysis_denied"))
        self.assertFalse((out / "prediction.npz").exists())

        self.mapillary_input(local)
        self.exchange("wrong-run", *flags, replay, decision, error="producer mismatch", **common)
        self.exchange("conflict", *flags, local, decision, "--mapillary-receipt", local, decision,
                      error="conflicting Mapillary receipt", **common)
        for field, value in (("received_at", "2026-12-20T23:59:59Z"),
                             ("image_id", "mapillary:202"), ("representation", "thumb_256_url"),
                             ("sha256", "0" * 64)):
            # Keep the artifact index and artifact_saved event valid on a disposable copy.
            copy = shutil.copytree(local, self.root / ("copy-" + field))
            proof = read_json(copy / "provenance.json")
            proof["receipt"][field] = value
            reindex(copy, "provenance.json", proof)
            self.mapillary_input(copy)
            self.exchange("bad-" + field, *flags, copy, decision,
                          error="receipt|file_mismatch", **common)
        changed = shutil.copytree(local, self.root / "changed")
        record = read_json(changed / "run.json")
        record["input_sha256"]["mapillary"] = "0" * 64
        write_json(changed / "run.json", record)
        self.mapillary_input(changed)
        self.exchange("bad-source", *flags, changed, decision,
                      error="replay_contract_mismatch", **common)
        events = shutil.copytree(local, self.root / "events")
        log = events / "events.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        verified, = [e for e in rows if e["event_type"] == "file_verified"]
        verified["received_at"] = upstream.m.EXAMPLE_TIME
        log.write_text("".join(json.dumps(e) + "\n" for e in rows))
        record = read_json(events / "run.json")
        record["artifact_sha256"]["events.jsonl"] = sha256(log)
        write_json(events / "run.json", record)
        self.mapillary_input(events)
        self.exchange("bad-event", *flags, events, decision,
                      error="invalid_replay_receipt_event", **common)

        self.mapillary_input(replay)
        out = self.exchange("fresh", *flags, replay, decision, **common)
        entry = read_json(out / "audit.json")["mapillary_receipts"]["mapillary:201"]
        self.assertEqual(entry["file_received_at"], CUTOFF)
        self.assertEqual(entry["replayed_at"], read_json(replay / "run.json")["replayed_at"])
        self.assertEqual(upstream.hashes(fixture.root), original)

    def test_mapillary_receipt_for_other_cd_role(self):
        fixture = self.mapillary_fixture()
        first = fixture.collect("first")
        second = fixture.collect("second", item=dict(fixture.item, receipt=dict(
            fixture.item["receipt"], received_at="2026-12-20T23:59:59.999999Z")))
        original = upstream.hashes(fixture.root)
        combined = self.root / "combined"
        shutil.copytree(first / "media", combined / "media")
        shutil.copyfile(self.src / "media/early.png", combined / "media/early.png")
        local = dict(self.media["observations"][0], registry_id=C, side="street")
        doc = read_json(first / "media.json")
        doc["observations"].append(local)
        write_json(combined / "media.json", doc)
        self.mapillary_input(combined)
        before = upstream.hashes(combined)
        common = dict(registry=fixture.registry)
        flags = ["--mapillary-run", fixture.source]
        solo = self.exchange("only-local", "--procedural", *flags, **common)
        self.assertTrue(read_json(solo / "summary.json")["s1_frame"])
        self.assertEqual(read_json(solo / "geo/pairs.json")["pairs"], [])

        flags.append("--mapillary-receipt")
        out = self.exchange("both", "--procedural", *flags, first,
                            fixture.root / "first-review.json", **common)
        pair, = read_json(out / "geo/pairs.json")["pairs"]
        self.assertEqual(pair["reference"]["image_id"], "local:early")
        self.assertEqual(pair["source"]["image_id"], "mapillary:201")
        self.assertEqual(pair["source"]["available_at"], upstream.m.EXAMPLE_TIME)
        self.assertEqual(set(pair["source"]), set(review.FRAME))
        frame = read_json(out / "frame.json")
        self.assertEqual(frame["image_id"], "local:early")
        self.assertNotIn("file_received_at", frame)
        receipts = read_json(out / "audit.json")["mapillary_receipts"]
        self.assertEqual(receipts["mapillary:201"]["file_received_at"], CUTOFF)
        self.assertEqual(frame["mapillary_receipts"], receipts)
        self.exchange("cross-role", "--prepared", out, *flags, second,
                      fixture.root / "second-review.json", error="Changed frame or region",
                      **common)
        self.assertEqual(before, upstream.hashes(combined))
        self.assertEqual(original, upstream.hashes(fixture.root))

    def test_mapillary_local_receipt_is_one_native_frame(self):
        fixture = self.mapillary_fixture()
        with patch.object(upstream.media.http.client, "HTTPSConnection") as http:
            self.mapillary_input(fixture.collect("local"))
            out = self.exchange("mapillary", "--procedural", "--mapillary-run", fixture.source,
                                "--mapillary-receipt", self.src, fixture.root / "local-review.json",
                                registry=fixture.registry, image="mapillary:201")
            http.assert_not_called()
        frame = read_json(out / "frame.json")
        self.assertEqual(frame["shape"], [18, 32, 3])
        self.assertEqual(frame["source_ref"], sha256(fixture.source / "run.json"))
        self.assertEqual(frame["sha256"], sha256(fixture.photo))
        self.assertEqual((frame["registry_id"], frame["side"]), (C, "street"))
        self.assertEqual(read_json(out / "summary.json")["needs_another_image"], [C])
