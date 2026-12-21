"""Procedural CPU controls. All learned components here are test doubles."""
import importlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from facade_change.alignment import align, make_proxy
from facade_change.geometry import transform_points
from facade_change.io import sha256, write_json


lg = importlib.import_module("facade_change.2026-12-21_lightglue")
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
