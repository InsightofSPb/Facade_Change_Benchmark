"""Procedural CPU controls. All learned components here are test doubles."""
import copy
import importlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from facade_change.alignment import align, make_proxy
from facade_change.batch import run_batch
from facade_change.cli import main, parser
from facade_change.geometry import transform_points
from facade_change.io import read_json, sha256, write_json


lg = importlib.import_module("facade_change.2026-12-21_lightglue")
exchange = importlib.import_module("facade_change.2026-12-21_registration")
METHOD = "superpoint_lightglue"


def scripted(source, reference, scores=None, indices=None):
    """Exercise the real adapter, replacing only the two neural components."""
    points = iter((source, reference[::-1]))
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

    parts = DetectorDouble(), matcher_double, {"id": "TEST DOUBLE scripted"}
    with patch.object(lg, "_load_components", return_value=parts):
        return lg.SuperPointLightGlue(None)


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
        with patch.object(lg, "SuperPointLightGlue", return_value=double), patch.dict(
                "sys.modules", {"kornia": None}):
            self.assertEqual(main(args), 2)
        reg = read_json(out / "registration.json")
        run = read_json(out / "run.json")
        self.assertEqual(run["artifact_sha256"]["registration.json"],
                         sha256(out / "registration.json"))
        pairs = read_json(out / "selected_pairs.json")
        methods = run["config"]["methods"]
        self.assertFalse(exchange.validate_registration(reg, sha256(self.path), pairs, methods))
        self.assertEqual(run["summary"]["eligible_pairs"], 1)
        self.assertEqual(run["summary"]["attempted_runs"], 4)
        sift, missing, cascade, exact = reg["results"]
        self.assertTrue(sift["quality_passed"])
        self.assertEqual(missing["status"], "unavailable")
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
