"""Procedural CPU controls. All learned components here are test doubles."""
import copy
import importlib
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from itertools import cycle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from facade_change import batch, pipeline
from facade_change.alignment import align, make_proxy, opencv
from facade_change.batch import run_batch
from facade_change.cli import main, parser
from facade_change.geometry import transform_points
from facade_change.io import read_json, sha256, write_json
from facade_change.pipeline import run_pair

try:
    import torch
except ImportError:
    torch = None


lg = importlib.import_module("facade_change.2026-12-21_lightglue")
exchange = importlib.import_module("facade_change.2026-12-21_registration")
evaluation = importlib.import_module("facade_change.2026-12-21_alignment_evaluation")
METHOD = "superpoint_lightglue"


def scripted(source, reference, scores=None, indices=None):
    """Exercise the real adapter, replacing only the two neural components."""
    points = cycle((source, reference[::-1]))
    n = len(source)

    class DetectorDouble:
        def extract(self, image, *, resize):
            assert resize is None and image.shape[:2] == (1, 1)
            return {"keypoints": torch.tensor(next(points).copy())[None]}

    def matcher_double(features):
        assert set(features) == {"image0", "image1"}
        order = torch.arange(n)
        pairs = torch.stack([order, order.flip(0)], dim=1)
        return {"matches": [pairs if indices is None else indices],
                "scores": [torch.full((n,), .9) if scores is None else scores]}

    parts = DetectorDouble(), matcher_double, {"id": "TEST DOUBLE scripted", "device": "cpu"}
    with patch.object(lg, "_load_components", return_value=parts):
        return lg.SuperPointLightGlue(None)


@unittest.skipUnless(torch, "CPU torch required for learned component doubles")
class AdapterTests(unittest.TestCase):
    def test_local_constructor_binding_and_strict_legacy_keys(self):
        probe = torch.zeros(1)

        class DetectorDouble(torch.nn.Module):
            def __init__(self, **options):
                super().__init__()
                self.conf = SimpleNamespace(**options)
                self.register_buffer("probe", probe)
                self.load_state_dict(torch.hub.load_state_dict_from_url("TEST DOUBLE"))

        class GlueDouble(torch.nn.Module):
            def __init__(self, features, **options):
                super().__init__()
                assert features is None and options["weights"] is None
                self.conf = SimpleNamespace(**options)
                self.register_buffer("confidence_thresholds", torch.zeros(1))

            def load_state_dict(self, data, strict):
                assert strict and set(data) == {
                    "transformers.0.self_attn.weight", "confidence_thresholds"}

        with tempfile.TemporaryDirectory() as temp, patch.object(
                lg, "_classes", return_value=(DetectorDouble, GlueDouble)), patch.object(
                torch.hub, "load_state_dict_from_url",
                side_effect=AssertionError("forbidden download")) as url:
            root = Path(temp)
            config = {"revision": lg.REVISION}
            for name, key in (("detector", "probe"), ("matcher", "self_attn.0.weight")):
                path = root / name
                torch.save({key: torch.ones(1)}, path)
                config[name] = {"path": str(path), "sha256": sha256(path)}
            write_json(root / "config.json", config)
            adapter = lg.SuperPointLightGlue(root / "config.json")
            self.assertEqual(adapter.detector.probe.item(), 1)
            self.assertEqual(adapter.metadata["matcher"], config["matcher"])
            self.assertIs(torch.hub.load_state_dict_from_url, url)
            url.assert_not_called()

    def test_unused_assignment_keys_are_excluded_only_for_verified_release(self):
        class TinyGlue(torch.nn.Module):
            def __init__(self, **options):
                super().__init__()
                self.conf = SimpleNamespace(**options)
                self.register_buffer("confidence_thresholds", torch.zeros(1))
                self.weight = torch.nn.Parameter(torch.zeros(1))

        legacy = [f"log_assignment.{i}.r" for i in range(9)]
        state = {key: torch.ones(1) for key in legacy}
        state["weight"] = torch.tensor([2.])
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(lg, "_classes", return_value=(None, TinyGlue)), \
                patch.object(lg, "_detector", return_value=TinyGlue()):
            root = Path(temp)
            path = root / "config.json"
            torch.save(state, root / "matcher")
            torch.save({"probe": torch.ones(1)}, root / "detector")
            config = {k: {"path": str(root / k), "sha256": sha256(root / k)}
                      for k in ("detector", "matcher")}
            write_json(path, dict(config, revision=lg.REVISION))
            with self.assertRaisesRegex(RuntimeError, "Unexpected key"):
                lg.SuperPointLightGlue(path)
            with patch.object(lg, "ARXIV_MATCHER_SHA256", config["matcher"]["sha256"]):
                loaded = lg.SuperPointLightGlue(path)
                self.assertEqual(loaded.metadata["ignored_matcher_keys"], legacy)
                self.assertEqual(loaded.matcher.weight.item(), 2.)

    def test_asymmetric_proxy_indices_confidence_and_support(self):
        ref = np.zeros((167, 229, 3), np.uint8)
        src = np.zeros((181, 277, 3), np.uint8)
        mr, ms = np.ones(ref.shape[:2], bool), np.ones(src.shape[:2], bool)
        ms[16:26, 18:28] = False
        mr[15:25, 54:66] = False
        points = np.mgrid[20:145:30, 20:210:40].reshape(2, -1).T[:, ::-1]
        ps = make_proxy(src, ms, 131)[2]
        pr = make_proxy(ref, mr, 131)[2]
        scores = torch.full((len(points),), .8)
        scores[2] = .1
        matcher = scripted(transform_points(points + (3, 2), ps),
                           transform_points(points, pr), scores)
        result = align(ref, mr, src, ms, matcher, max_side=131)
        np.testing.assert_allclose(result.matches.reference, points[3:])
        np.testing.assert_allclose(result.matches.source, points[3:] + (3, 2))
        self.assertEqual(result.matches.metadata["raw_matches"], len(points))
        for bad in (-1, len(points)):
            with self.assertRaises(ValueError):
                scripted(points, points, torch.ones(1), torch.tensor([[bad, 0]])).match(
                    src[..., 0], ref[..., 0], ms, mr)

    def test_missing_corrupt_and_absent_package_never_download(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(
                torch.hub, "load_state_dict_from_url",
                side_effect=AssertionError("network forbidden")) as url:
            root = Path(temp)
            config = {"revision": lg.REVISION}
            for name in ("detector", "matcher"):
                file = root / name
                file.write_bytes(name.encode())
                config[name] = {"path": str(file), "sha256": sha256(file)}
            path = root / "config.json"
            write_json(path, config)
            for name in ("detector", "matcher"):
                file = root / name
                file.unlink()
                with self.assertRaises(FileNotFoundError):
                    lg.SuperPointLightGlue(path)
                file.write_bytes(b"substitution")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    lg.SuperPointLightGlue(path)
                file.write_bytes(name.encode())
            with patch.dict("sys.modules", {"lightglue": None}):
                with self.assertRaises(ImportError):
                    lg.SuperPointLightGlue(path)
            config["test_double"] = True
            write_json(path, config)
            with self.assertRaises(ValueError):
                lg.SuperPointLightGlue(path)
            url.assert_not_called()


GRID = np.mgrid[16:175:24, 15:213:29].reshape(2, -1).T[:, ::-1]
PROBES = np.array([[22., 25.], [207., 41.], [126., 155.], [41., 134.]])


def make_p1(root):
    """Shared synthetic GEO control. Return paths for a real CLI round-trip."""
    media = root / "media"
    media.mkdir()
    rng = np.random.default_rng(20261221)
    early = rng.integers(0, 256, size=(192, 256, 3), dtype=np.uint8)
    late = np.zeros_like(early)
    late[2:, 3:] = early[:-2, :-3]
    registry = root / "registry.json"
    write_json(registry, {"synthetic": "osm/way/11"})
    pair = {"pair_id": "p1", "registry_id": "osm/way/11", "wall_candidate_id": "wall-a"}
    for role, name, year, rgb in (("reference", "early", 2019, early),
                                  ("source", "late", 2023, late)):
        path = media / (name + ".png")
        Image.fromarray(rgb).save(path)
        stamp = f"{year}-01-01T00:00:00Z"
        pair[role] = {"image_id": "local:" + name, "captured_at": stamp,
                      "available_at": stamp, "path": path.name, "sha256": sha256(path)}
    path = root / "pairs.json"
    write_json(path, {"schema": "geo-cd-pairs-v1", "registry_sha256": sha256(registry),
                      "as_of": "2026-12-21T00:00:00Z", "pairs": [pair]})
    return path, media


@unittest.skipUnless(torch, "CPU torch required for learned component doubles")
class RegistrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path, self.media = make_p1(self.root)

    def test_candidate_contract_before_matching(self):
        data = read_json(self.path)
        row = data["pairs"][0]
        row["reference"].update(
            captured_at={"start": "2019-01-01T00:00:00Z", "end": "2019-12-31T23:59:59Z"},
            available_at="2020-01-01T00:00:00Z")
        coarse = self.root / "coarse.json"
        write_json(coarse, data)
        pairs, _ = exchange.read_candidates(coarse, self.media)
        self.assertEqual(pairs[0]["reference"]["captured_at"], row["reference"]["captured_at"])
        conflict = copy.deepcopy(row)
        conflict.update(pair_id="p2")
        conflict["source"]["available_at"] = "2025-01-01T00:00:00Z"
        (self.media / "escape").symlink_to(self.path)
        cases = [[row, row], [row, conflict], [dict(row, pair_id="p2"), row],
                 [dict(row, answer=True)], [dict(row, wall_candidate_id=" ")]]
        for replacement in (
                {"sha256": "0" * 64}, {"image_id": "late"}, {"image_id": "local:early"},
                {"path": "escape", "sha256": sha256(self.path)},
                {"path": "../pairs.json", "sha256": sha256(self.path)},
                {"captured_at": "2020-01-01"}, {"available_at": "2023-01-01T00:00:00"},
                {"captured_at": "2019-12-31T23:59:59Z"},
                {"captured_at": {"start": "2022-12-31T00:00:00Z",
                                 "end": "2023-01-01T00:00:01Z"}},
                {"available_at": {"start": "2023-01-01T00:00:00Z",
                                  "end": "2026-12-21T00:00:00.001Z"}}):
            cases.append([dict(row, source={**row["source"], **replacement})])
        with patch("facade_change.batch.run_pair") as run:
            for i, rows in enumerate(cases):
                path = self.root / f"invalid-{i}.json"
                write_json(path, dict(data, pairs=rows))
                with self.subTest(i=i), self.assertRaises(ValueError):
                    run_batch(None, self.root / f"bad-{i}", geo_pairs=path,
                              media_root=self.media, methods=["sift"])
            run.assert_not_called()

    def test_p1_sift_scripted_and_unavailable(self):
        out = self.root / "batch"
        args = ["batch", "--geo-pairs", str(self.path), "--media-root", str(self.media),
                "--limit", "0", "--out", str(out), "--methods", "sift", "loftr",
                "cascade", METHOD]
        double = scripted(GRID + (3, 2), GRID)
        reason = "LoFTR requires torch and kornia in the selected environment"
        with patch.object(
                lg, "SuperPointLightGlue", return_value=double), patch.object(
                pipeline, "LoFTRMatcher",
                side_effect=pipeline.MatcherUnavailable(reason)):
            self.assertEqual(main(args), 2)
        # The batch may have imported OpenCV for the first time.
        self.assertIsNotNone(opencv().SIFT_create())
        reg = read_json(out / "registration.json")
        run = read_json(out / "run.json")
        self.assertEqual(run["artifact_sha256"]["registration.json"],
                         sha256(out / "registration.json"))
        pairs = read_json(out / "selected_pairs.json")
        methods = run["config"]["methods"]
        self.assertFalse(exchange.validate_registration(reg, sha256(self.path), pairs, methods))
        self.assertEqual(run["summary"]["eligible_pairs"], 1)
        self.assertEqual(run["summary"]["attempted_runs"], 4)
        scores = read_json(out / "rgb_diff.json")[0]
        self.assertEqual(scores["common_pixels"], 253 * 190)
        self.assertEqual(scores["reference_pixels"], 256 * 192)
        self.assertEqual(set(scores["mean"]), {"sift", "cascade", METHOD})
        self.assertEqual(scores["mean"][METHOD], 0)
        report = read_json(out / "evaluation.json")["by_building"]["osm/way/11"]
        for counts in report.values():
            self.assertEqual(counts["unresolved"], 1)
            self.assertIsNone(counts["positive_acceptance"])
            self.assertIsNone(counts["negative_acceptance"])
        self.assertEqual(report["loftr"]["unavailable"], 1)
        sift, missing, cascade, exact = reg["results"]
        self.assertTrue(sift["quality_passed"])
        self.assertEqual(missing["status"], "unavailable")
        self.assertEqual(missing["reason"], f"MatcherUnavailable: {reason}")
        self.assertIsNone(missing["source_to_reference"])
        self.assertEqual(cascade["method"], "cascade")
        self.assertTrue(exact["quality_passed"])
        self.assertEqual(exact["overlap_pixels"], (256 - 3) * (192 - 2))
        self.assertEqual(exact["reference_pixels"], 256 * 192)
        error = transform_points(PROBES + (3, 2), exact["source_to_reference"]) - PROBES
        self.assertLessEqual(np.linalg.norm(error, axis=1).max(), .01)
        self.assertEqual(read_json(out / "results.json")[2]["diagnostics"]["selected_method"],
                         "sift")
        for mutation in [dict(reg, pairs_sha256="f" * 64), dict(reg, results=[exact, exact])] + [
                dict(reg, results=[{**exact, key: value}]) for key, value in (
                    ("pair_id", "unknown"), ("method", "unknown"), ("overlap_pixels", 999999),
                    ("quality_passed", 1), ("source_inlier_hull_fraction", -1),
                    ("source_to_reference", [[0] * 3] * 3))]:
            with self.assertRaises(ValueError):
                exchange.validate_registration(mutation, sha256(self.path), pairs, methods)
        self.assertEqual(exchange.validate_registration(
            dict(reg, results=[exact]), sha256(self.path), pairs, methods),
            {("p1", method) for method in methods if method != METHOD})

    def batch(self, name, double, **options):
        out = self.root / name
        with patch.object(lg, "SuperPointLightGlue", return_value=double):
            run_batch(None, out, geo_pairs=self.path, media_root=self.media,
                      methods=[METHOD], limit=0, **options)
        return out

    def test_identity_degenerate_concentrated_and_zero_overlap(self):
        bay = np.mgrid[10:30:3, 10:30:3].reshape(2, -1).T
        line = np.tile(np.arange(40)[:, None], (1, 2))
        for name, points, status in (("identity", GRID, "passed"),
                                     ("bay", bay, "rejected"),
                                     ("line", line, "failed"),
                                     ("few", GRID[:7], "failed")):
            with self.subTest(name=name):
                out = self.batch(name, scripted(points, points))
                row = read_json(out / "results.json")[0]
                self.assertEqual(row["status"], status)
                entry = read_json(out / "registration.json")["results"][0]
                if status == "passed":
                    np.testing.assert_allclose(entry["source_to_reference"], np.eye(3),
                                               atol=1e-6)
                    self.assertEqual(entry["overlap_pixels"], 256 * 192)
                elif status == "rejected":
                    self.assertFalse(entry["quality_passed"])
                    self.assertIn("hull_fraction", entry["reason"])
                    self.assertEqual(entry["status"], "completed")
                else:
                    self.assertEqual(row["attempts"][0]["diagnostics"]["raw_matches"],
                                     len(points))
                    self.assertIsNone(entry["quality_passed"])
        # Valid nearest centres, but no fully opaque bilinear footprint.
        data = read_json(self.path)
        for role, offset in (("reference", (0, 0)), ("source", (3, 2))):
            frame = data["pairs"][0][role]
            path = self.media / frame["path"]
            with Image.open(path) as image:
                rgba = np.array(image.convert("RGBA"))
            rgba[..., 3] = 0
            x, y = (GRID + offset).T
            rgba[y, x, 3] = 255
            Image.fromarray(rgba).save(path)
            frame["sha256"] = sha256(path)
        masked = self.root / "masked.json"
        write_json(masked, data)
        self.path = masked
        out = self.batch("empty", scripted(GRID + (3.4, 2.4), GRID))
        row = read_json(out / "results.json")[0]
        self.assertEqual(row["status"], "failed")
        self.assertEqual(row["attempts"][0]["overlap_pixels"], 0)

    def test_repeated_window_review_only_changes_evaluation(self):
        data = read_json(self.path)
        pair = data["pairs"][0]
        tile = np.random.default_rng(2718).integers(
            0, 256, size=(192, 32, 3), dtype=np.uint8)
        early = np.tile(tile, (1, 8, 1))
        late = np.zeros_like(early)
        late[2:, 3:] = early[:-2, :-3]
        for role, rgb in (("reference", early), ("source", late)):
            path = self.media / (role + ".png")
            Image.fromarray(rgb).save(path)
            pair[role].update(path=path.name, sha256=sha256(path))
        # Synthetic hypotheses only. The repeated bays differ by 32 native pixels.
        cases = ("different_bay", "same_house", "similar_neighbour")
        data["pairs"] = [dict(pair, pair_id=f"p{i + 1}", wall_candidate_id=f"wall-{i}")
                         for i in range(len(cases))]
        self.path = self.root / "repeated.json"
        write_json(self.path, data)
        labels = {"schema": "cd-registration-review-v1", "pairs_sha256": sha256(self.path),
                  "reviews": [{"pair_id": f"p{i + 1}", "identity": "negative",
                               "case": case} for i, case in enumerate(cases)]}
        labels["reviews"][0]["landmarks"] = [
            {"source": (p + (3, 2)).tolist(), "reference": p.tolist()} for p in PROBES]
        before = None
        for identity, negatives in (("negative", 3), ("positive", 2)):
            review = self.root / f"{identity}.json"
            labels["reviews"][0]["identity"] = identity
            write_json(review, labels)
            out = self.batch(identity, scripted(GRID + (35, 2), GRID), judgments=review)
            result = read_json(out / "results.json")[0]
            self.assertEqual(result["diagnostics"]["inlier_ratio"], 1)
            self.assertLess(result["diagnostics"]["inlier_reprojection_median_px"], .01)
            geometry = (sha256(out / "registration.json"),
                        sha256(out / result["path"] / "geometry.json"))
            if before is not None:
                self.assertEqual(before, geometry)
            before = geometry
            report = read_json(out / "evaluation.json")
            stats = report["by_building"]["osm/way/11"][METHOD]
            self.assertEqual(stats["accepted_negatives"], negatives)
            self.assertEqual(stats["reviewed_negatives"], negatives)
            self.assertEqual(stats["accepted_positives"], 3 - negatives)
            self.assertAlmostEqual(report["cases"][0]["landmark_max_px"], 32, places=3)

    def test_opt_in_only_and_missing_model_preserves_sift(self):
        defaults = parser().parse_args(["batch", "--manifest", "m", "--out", "out"])
        self.assertEqual(defaults.methods, ["sift", "loftr", "cascade"])
        self.assertEqual(parser().parse_args([
            "align", "--manifest", "m", "--out", "out", "--reference-id", "0",
            "--source-id", "1"]).method, "sift")
        with self.assertRaises(ValueError):
            run_batch(None, self.root / "no-crops", geo_pairs=self.path,
                      media_root=self.media, methods=["sift"], crops=True)
        out = self.root / "unavailable"
        with patch.object(torch.hub, "load_state_dict_from_url",
                          side_effect=AssertionError("download forbidden")) as url:
            summary = run_batch(None, out, geo_pairs=self.path, media_root=self.media,
                                methods=[METHOD, "sift", "cascade"])
            url.assert_not_called()
        self.assertEqual(summary["method_counts"][METHOD]["unavailable"], 1)
        self.assertEqual(summary["passed_routing_gate"], 2)
        self.assertEqual(summary["attempted_runs"], 3)
        self.assertEqual(summary["eligible_pairs"], 1)
        self.assertIsNone(read_json(out / "registration.json")["results"][0]["quality_passed"])

    def test_explicit_temporal_method_still_requires_reviewed_same_view_and_building(self):
        images = []
        for i, name in enumerate(("early", "late")):
            image = self.media / f"{name}.png"
            images.append({"image_id": i, "image_path": str(image), "sha256": sha256(image),
                           "width": 256, "height": 192, "year": 2019 + 4 * i,
                           "image_status": "ready", "metadata_status": "reviewed",
                           "building_id": "house", "view_id": "wall"})
        path = self.root / "manifest.json"
        write_json(path, {"images": images})
        double = scripted(GRID + (3, 2), GRID)
        with patch.object(lg, "SuperPointLightGlue", return_value=double) as factory:
            run_pair(path, 0, 1, self.root / "default")
            factory.assert_not_called()
            result = run_pair(path, 0, 1, self.root / "opt-in",
                              method=METHOD, lightglue_config="test-double.json")
            self.assertEqual(result["selected_method"], METHOD)
            for field in ("view_id", "building_id", "metadata_status"):
                changed = self.root / f"{field}.json"
                write_json(changed, {"images": [images[0], {**images[1], field: "other"}]})
                with self.assertRaises(ValueError):
                    run_pair(changed, 0, 1, self.root / field, method=METHOD)
            factory.assert_called_once_with("test-double.json", "cpu")

    def test_common_pixels_with_different_canvases_and_partial_review(self):
        # Two different canvas origins. Reusing either raw canvas grid would
        # compare different reference pixels, even with identical array shapes.
        first = scripted(GRID + (15, 4), GRID)
        second = scripted(GRID, GRID + (10, 5))
        data = read_json(self.path)
        data["pairs"].append(dict(data["pairs"][0], pair_id="p2", registry_id="osm/way/12",
                                  wall_candidate_id="wall-b"))
        path = self.root / "two.json"
        write_json(path, data)
        review = self.root / "held-out.json"
        write_json(review, {
            "schema": "cd-registration-review-v1", "pairs_sha256": sha256(path),
            "reviews": [{"pair_id": "p1", "identity": "positive"}]})
        out = self.root / "compare"
        with patch.object(lg, "SuperPointLightGlue", return_value=first), patch(
                "facade_change.pipeline.LoFTRMatcher", return_value=second):
            run_batch(None, out, geo_pairs=path, media_root=self.media,
                      methods=[METHOD, "loftr"], judgments=review)
        score = read_json(out / "rgb_diff.json")[0]
        with Image.open(out / score["support"]) as image:
            support = np.array(image, dtype=bool)
        expected = np.zeros((192, 256), bool)
        expected[5:-4, 10:-15] = True
        np.testing.assert_array_equal(support, expected)
        self.assertEqual(score["common_pixels"], int(expected.sum()))
        self.assertAlmostEqual(score["coverage"], float(expected.mean()))
        with Image.open(self.media / "early.png") as image:
            early = np.array(image, dtype=float)
        with Image.open(self.media / "late.png") as image:
            late = np.array(image, dtype=float)
        y, x = np.nonzero(expected)
        for method, dx, dy in ((METHOD, 15, 4), ("loftr", -10, -5)):
            mean = np.abs(early[y, x] - late[y + dy, x + dx]).mean() / 255
            self.assertAlmostEqual(score["mean"][method], mean, places=6)
        groups = read_json(out / "evaluation.json")["by_building"]
        self.assertEqual(groups["osm/way/11"][METHOD]["positive_acceptance"], 1)
        self.assertIsNone(groups["osm/way/12"][METHOD]["positive_acceptance"])
        self.assertEqual(groups["osm/way/12"][METHOD]["unresolved"], 1)

    def _assert_integrity_failure(self, out, args, path):
        errors = io.StringIO()
        with redirect_stderr(errors), redirect_stdout(io.StringIO()):
            rc = main(["batch", "--out", str(out), "--limit", "0", *args])
        run = read_json(out / "run.json")
        self.assertEqual(rc, 1)
        self.assertEqual(run["status"], "failed")
        self.assertIn(path, run["error"])
        self.assertIn(path, errors.getvalue())
        self.assertFalse((out / "evaluation.json").exists())
        return run

    def test_temporal_binding_restored_single_and_changed_child(self):
        pair = read_json(self.path)["pairs"][0]
        frames = [
            dict(image_id=i, image_path=str(self.media / pair[role]["path"]),
                 sha256=pair[role]["sha256"], width=256, height=192, year=2019 + 4 * i,
                 image_status="ready", metadata_status="reviewed", split="val",
                 building_id="b1", view_id="w1")
            for i, role in enumerate(("reference", "source"))]
        data = {"preparation": {}, "images": frames,
                "pairs": [{"reference_id": 0, "source_id": 1}]}
        for case in ("restored", "single", "changed-child"):
            out = self.root / case
            path = self.root / f"{case}-manifest.json"
            write_json(path, data)
            original = path.read_bytes()
            review = self.root / f"{case}-review.json"
            write_json(review, {
                "schema": "cd-registration-review-v1", "pairs_sha256": sha256(path),
                "reviews": [{"pair_id": "0-1", "identity": "positive"}]})
            child = out / "sift/pair-0-1"
            methods = ["sift", "cascade"] if case == "restored" else ["sift"]

            def swap(*args, **kwargs):
                try:
                    result = run_pair(*args, **kwargs)
                finally:
                    if kwargs["method"] == "cascade":
                        path.write_bytes(original)
                if case == "changed-child":
                    record = read_json(child / "run.json")
                    record["observations"]["source"]["sha256"] = "0" * 64
                    write_json(child / "run.json", record)
                elif kwargs["method"] == "sift":
                    changed = copy.deepcopy(data)
                    for frame in changed["images"]:
                        frame.update(split="dev", building_id="b2", view_id="w2")
                    write_json(path, changed)
                return result

            args = ["--manifest", str(path), "--split", "val", "--judgments", str(review), "--methods", *methods]
            name = "sift/pair-0-1/run.json" if case == "changed-child" else path.name
            # The public batch command no longer exports crops. Exercise the internal derivative guard too.
            with self.subTest(case=case), patch.object(batch, "run_batch", partial(run_batch, crops=True)), \
                    patch.object(batch, "run_pair", swap), patch.object(
                    pipeline, "align", wraps=align) as matcher, patch(
                    "facade_change.derived.build_crops") as crops, patch.object(
                    evaluation, "evaluate", wraps=evaluation.evaluate) as evaluate:
                run = self._assert_integrity_failure(out, args, name)
                self.assertIn("0-1", run["error"])
                self.assertTrue((child / "geometry.json").is_file())
                self.assertEqual(matcher.call_count, 1)
                crops.assert_not_called()
                evaluate.assert_not_called()
                if case == "restored":
                    self.assertEqual(path.read_bytes(), original)

    def test_one_method_geo_rejects_late_changes_before_publication(self):
        evaluate = evaluation.evaluate
        for name, change in (("registration.json", "shift"),
                             ("registration.json", "whitespace"),
                             ("registration.json", "remove"),
                             ("selected_pairs.json", "whitespace"),
                             ("results.json", "whitespace"),
                             ("rgb_diff.json", "remove"),
                             ("sift/pair-000001/geometry.json", "shift"),
                             ("sift/pair-000001/overlap.png", "remove"),
                             ("sift/pair-000001/run.json", "whitespace"),
                             ("pairs.json", "whitespace")):
            out = self.root / (name.replace("/", "-") + change)
            target = self.path if name == "pairs.json" else out / name

            def corrupt(*args, **kwargs):
                report = evaluate(*args, **kwargs)
                if change == "remove":
                    target.unlink()
                elif change == "whitespace":
                    target.write_bytes(target.read_bytes() + b" ")
                else:
                    doc = read_json(target)
                    row = doc["results"][0] if name == "registration.json" else doc
                    row["source_to_reference"][0][2] += 32
                    write_json(target, doc)
                return report

            with self.subTest(name=name, change=change), patch.object(
                    evaluation, "evaluate", corrupt):
                run = self._assert_integrity_failure(out, [
                    "--geo-pairs", str(self.path), "--media-root", str(self.media),
                    "--methods", "sift"], name)
                self.assertTrue((out / "sift/pair-000001/matches.csv").is_file())
                if change == "remove":
                    self.assertFalse(target.exists())
                if name == "registration.json" and change != "remove":
                    self.assertNotEqual(run["registration_sha256"], sha256(target))

    def test_earlier_child_cannot_be_reindexed_during_later_pair(self):
        data = read_json(self.path)
        data["pairs"].append(dict(data["pairs"][0], pair_id="p2", wall_candidate_id="b"))
        path = self.root / "two.json"
        write_json(path, data)
        out = self.root / "later"
        first = out / "sift/pair-000001"

        def replace_first(*args, **kwargs):
            result = run_pair(*args, **kwargs)
            if kwargs["_candidate"]["pair_id"] == "p2":
                image = first / "overlap.png"
                image.write_bytes(b"substitute")
                child = read_json(first / "run.json")
                child["artifact_sha256"][image.name] = sha256(image)
                write_json(first / "run.json", child)
            return result

        with patch.object(batch, "run_pair", replace_first):
            self._assert_integrity_failure(out, [
                "--geo-pairs", str(path), "--media-root", str(self.media),
                "--methods", "sift"], "sift/pair-000001/")
        self.assertTrue((out / "sift/pair-000002/geometry.json").is_file())

    def test_child_removed_during_final_indexing_has_no_metric_credit(self):
        out = self.root / "indexing"
        filename = "sift/pair-000001/geometry.json"
        finish = batch.finish_record

        def remove_indexed_geometry(folder, record, status, *args, **kwargs):
            finish(folder, record, status, *args, **kwargs)
            if status != "failed":
                (folder / filename).unlink()

        with patch.object(batch, "finish_record", remove_indexed_geometry):
            self._assert_integrity_failure(out, [
                "--geo-pairs", str(self.path), "--media-root", str(self.media),
                "--methods", "sift"], filename)
        self.assertTrue((out / "registration.json").is_file())

    def test_common_mask_is_bound_before_rgb_scoring(self):
        out = self.root / "changed-mask"
        name = "common-000001.png"
        scorer = evaluation.RGBScorer

        def replace_mask(method):
            Image.new("1", (256, 192), 0).save(out / name)
            return scorer(method)

        with patch.object(evaluation, "RGBScorer", replace_mask):
            self._assert_integrity_failure(out, [
                "--geo-pairs", str(self.path), "--media-root", str(self.media),
                "--methods", "sift", "cascade"], name)
        score = read_json(out / "rgb_diff.json")[0]
        self.assertEqual(score["common_pixels"], 253 * 190)

    def test_later_pair_cannot_hide_missing_batch_evidence(self):
        data = read_json(self.path)
        data["pairs"].append(dict(data["pairs"][0], pair_id="p2",
                                  wall_candidate_id="b"))
        path = self.root / "two.json"
        write_json(path, data)
        for name in ("results.json", "rgb_diff.json", "common-000001.png"):
            out = self.root / ("missing-" + name)

            def remove_first(*args, **kwargs):
                result = run_pair(*args, **kwargs)
                if (kwargs["_candidate"]["pair_id"] == "p2"
                        and kwargs["method"] == "sift"):
                    (out / name).unlink()
                return result

            with self.subTest(name=name), patch.object(
                    batch, "run_pair", remove_first):
                self._assert_integrity_failure(out, [
                    "--geo-pairs", str(path), "--media-root", str(self.media),
                    "--methods", "sift", "cascade"], name)
                self.assertFalse((out / name).exists())
                child = out / "sift/pair-000001"
                self.assertTrue((child / "geometry.json").is_file())

    def test_unavailable_method_needs_no_common_mask(self):
        out = self.root / "no-mask"
        with redirect_stdout(io.StringIO()):
            rc = main(["batch", "--out", str(out),
                       "--geo-pairs", str(self.path),
                       "--media-root", str(self.media),
                       "--methods", "sift", METHOD])
        run = read_json(out / "run.json")
        self.assertEqual(rc, 2)
        self.assertEqual(run["status"], "diagnostic_completed_with_issues")
        self.assertNotIn("support", read_json(out / "rgb_diff.json")[0])
        self.assertNotIn("common-000001.png", run["artifact_sha256"])
        for name in ("selected_pairs.json", "results.json", "rgb_diff.json",
                     "evaluation.json"):
            self.assertEqual(run["artifact_sha256"][name], sha256(out / name))

    def test_changed_val_result_fails_before_crop_export(self):
        from facade_change.crop_dataset import prepare_crop_dataset
        from tests import test_crop_dataset

        fixture = test_crop_dataset.CropDatasetTests()
        with patch.object(test_crop_dataset, "run_batch"):
            fixture.setUp()
        self.addCleanup(fixture.tearDown)
        args = ["--manifest", str(fixture.manifest), "--split", "val",
                "--methods", "sift"]
        intact = self.root / "intact"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["batch", "--out", str(intact), *args]), 0)
        summary = prepare_crop_dataset(
            intact, self.root / "crops", methods=["sift"],
            tile_size=128, stride=128, min_valid_fraction=1.)
        self.assertEqual(summary["exported_pair_count"], 1)
        self.assertEqual(summary["crop_count"], 9)

        out = self.root / "changed-result"
        path = out / "results.json"
        evaluate = evaluation.evaluate

        def reject(*args, **kwargs):
            report = evaluate(*args, **kwargs)
            rows = read_json(path)
            self.assertEqual(rows[0]["status"], "passed")
            rows[0]["status"] = "rejected"
            write_json(path, rows)
            return report

        with patch.object(evaluation, "evaluate", reject):
            self._assert_integrity_failure(out, args, path.name)
        self.assertEqual(read_json(path)[0]["status"], "rejected")
