"""Residual representation and actual codec-score contracts, independent of GT."""
import builtins
import hashlib
import importlib.util
import json
import lzma
import unittest
from unittest.mock import patch

import numpy as np

from facade_change.methods import compression as c25
from facade_change.scorers import make_scorer, rgb_residual, score_change, scorer_metadata


class ResidualRepresentationTests(unittest.TestCase):
    def test_signed_subtraction_and_modulo_reconstruction_cover_byte_extremes(self):
        reference = np.array([0, 255, 100, 100, 0, 255], np.uint8).reshape(1, 2, 3)
        source = np.array([255, 0, 110, 90, 0, 255], np.uint8).reshape(1, 2, 3)
        absolute = rgb_residual(reference, source, "abs")
        modular = rgb_residual(reference, source, "mod256")
        np.testing.assert_array_equal(absolute.ravel(), [255, 255, 10, 10, 0, 0])
        np.testing.assert_array_equal(modular.ravel(), [255, 1, 10, 246, 0, 0])
        restored = (reference.astype(np.int16) + modular.astype(np.int16)) % 256
        np.testing.assert_array_equal(restored.astype(np.uint8), source)
        self.assertEqual(absolute.dtype, np.uint8)
        self.assertEqual(modular.dtype, np.uint8)

    def test_all_rgb_byte_values_roundtrip_and_layout_is_interleaved(self):
        reference = np.arange(256, dtype=np.uint8)[None, :, None].repeat(3, axis=2)
        source = reference[:, ::-1].copy()
        modular = rgb_residual(reference, source, "mod256")
        restored = np.remainder(reference.astype(np.int16) + modular, 256).astype(np.uint8)
        np.testing.assert_array_equal(restored, source)
        np.testing.assert_array_equal(np.frombuffer(modular.tobytes(order="C"), np.uint8).reshape(modular.shape), modular)
        with self.assertRaisesRegex(ValueError, "representation"):
            rgb_residual(reference, source, "signed")
        with self.assertRaisesRegex(ValueError, "uint8"):
            rgb_residual(reference.astype(float), source, "abs")


class LZMAScorerTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(941)
        self.reference = rng.integers(0, 256, (11, 13, 3), dtype=np.uint8)
        self.source = self.reference.copy()
        self.source[2:8, 4:10] = [24, 80, 172]
        self.support = np.ones(self.reference.shape[:2], bool)
        self.support[:3, :2] = False

    def test_codec_roundtrip_preserves_both_residual_byte_streams(self):
        for representation in ("abs", "mod256"):
            scorer = make_scorer(f"lzma_{representation}")
            payload = rgb_residual(self.reference, self.source, representation).tobytes(order="C")
            self.assertEqual(lzma.decompress(scorer.compress(payload)), payload)

    def test_support_neutralization_is_independent_of_invalid_rgb(self):
        scorer = make_scorer("lzma_abs", compression_tile_size=8, compression_stride=4)
        scores = scorer(self.reference, self.source, self.support)
        native = scorer.raw_scores.copy()
        reference, source = self.reference.copy(), self.source.copy()
        reference[~self.support] = [255, 0, 180]
        source[~self.support] = [0, 255, 255]
        reference.flags.writeable = source.flags.writeable = self.support.flags.writeable = False
        second = scorer(reference, source, self.support)
        np.testing.assert_array_equal(scores, second)
        np.testing.assert_array_equal(native, scorer.raw_scores)
        self.assertEqual(second.shape, self.support.shape)
        self.assertEqual(second.dtype, np.float32)
        self.assertEqual(scorer.raw_scores.dtype, np.float32)
        self.assertTrue(np.isnan(second[~self.support]).all())
        self.assertTrue(np.isfinite(second[self.support]).all())
        self.assertTrue((second[self.support] >= 0).all() and (second[self.support] <= 1).all())

    def test_overlap_header_and_padding_match_independent_stream_length(self):
        reference = np.zeros((3, 3, 3), np.uint8)
        source = np.array([[[10, 246, 0], [10, 246, 0], [30, 20, 70]],
                           [[10, 246, 0], [10, 246, 0], [30, 20, 70]],
                           [[40, 50, 90], [40, 50, 90], [30, 20, 70]]], np.uint8)
        support = np.ones((3, 3), bool)
        support[0, 0] = False
        residual = source.copy()
        residual[~support] = 0
        total, count = np.zeros((3, 3)), np.zeros((3, 3))
        for row in (0, 1, 2):
            for col in (0, 1, 2):
                tile = np.zeros((2, 2, 3), np.uint8)
                block = residual[row:row + 2, col:col + 2]
                tile[:block.shape[0], :block.shape[1]] = block
                stream = lzma.compress(tile.tobytes(), format=lzma.FORMAT_XZ,
                                       check=lzma.CHECK_CRC64, preset=3)
                total[row:row + 2, col:col + 2] += len(stream) * 8 / 12
                count[row:row + 2, col:col + 2] += 1
        expected = total / count
        scorer = make_scorer("lzma_mod256", compression_tile_size=2, compression_stride=1)
        scores = scorer(reference, source, support)
        np.testing.assert_allclose(scorer.raw_scores[support], expected[support], rtol=1e-7)
        np.testing.assert_allclose(scores[support], -np.expm1(-expected[support] / 8), rtol=1e-7)
        self.assertTrue((scorer.raw_scores[support] > 8).all())

    def test_identical_black_rgb_keeps_codec_overhead_and_deterministic_scores(self):
        reference = np.zeros((7, 9, 3), np.uint8)
        support = np.ones((7, 9), bool)
        scorer = make_scorer("lzma_abs", compression_tile_size=8, compression_stride=4)
        first = scorer(reference, reference.copy(), support)
        second = scorer(reference, reference.copy(), support)
        np.testing.assert_array_equal(first, second)
        self.assertTrue((first > 0).all())
        self.assertTrue((scorer.raw_scores > 0).all())
        np.testing.assert_array_equal(first, score_change(reference, reference, support, "lzma_abs",
                                                         compression_tile_size=8, compression_stride=4))

    def test_native_scale_does_not_change_unaffected_tile_after_distant_edit(self):
        reference = np.zeros((16, 16, 3), np.uint8)
        support = np.ones((16, 16), bool)
        source = reference.copy()
        scorer = make_scorer("lzma_abs", compression_tile_size=4, compression_stride=4)
        first = scorer(reference, source, support).copy()
        source[12:] = np.random.default_rng(4).integers(0, 256, (4, 16, 3), dtype=np.uint8)
        second = scorer(reference, source, support)
        np.testing.assert_array_equal(first[:12], second[:12])
        self.assertGreater(float(second[-1, -1]), float(first[-1, -1]))

    def test_metadata_and_options_are_explicit_serializable_and_validated(self):
        metadata = scorer_metadata("lzma_mod256", compression_tile_size=8, compression_stride=3)
        self.assertEqual(metadata["representation"], "mod256")
        self.assertEqual(metadata["codec_options"]["format"], "XZ")
        self.assertIn("header", metadata["native_units"])
        self.assertIn("no per-map", metadata["score_formula"])
        self.assertEqual(metadata["stride"], 3)
        json.dumps(metadata, allow_nan=False)
        metadata["codec_options"]["preset"] = 0
        self.assertEqual(scorer_metadata("lzma_mod256")["codec_options"]["preset"], 3)
        for options in ({"compression_stride": 33}, {"compression_tile_size": True},
                        {"lzma_preset": 10}, {"compression_stride": 0}, {"edit_mask": None}):
            with self.assertRaises(ValueError):
                make_scorer("lzma_abs", **options)
        with self.assertRaises(ValueError):
            score_change(self.reference[:, :-1], self.source, self.support, "lzma_abs")


class ZstdScorerTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("zstandard"), "Optional zstandard not installed")
    def test_codec_roundtrip_and_score_determinism(self):
        import zstandard
        reference = np.zeros((9, 12, 3), np.uint8)
        source = np.random.default_rng(2).integers(0, 256, reference.shape, dtype=np.uint8)
        support = np.ones(reference.shape[:2], bool)
        for representation in ("abs", "mod256"):
            scorer = make_scorer(f"zstd_{representation}", compression_tile_size=8, compression_stride=4)
            residual = rgb_residual(reference, source, representation)
            stream = scorer.compress(residual.tobytes(order="C"))
            self.assertEqual(zstandard.ZstdDecompressor().decompress(stream), residual.tobytes(order="C"))
            first = scorer(reference, source, support).copy()
            np.testing.assert_array_equal(first, scorer(reference, source, support))

    def test_missing_optional_zstandard_raises_actionable_error(self):
        original_import = builtins.__import__

        def unavailable(name, *args, **kwargs):
            if name == "zstandard":
                raise ImportError("test unavailable codec")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=unavailable):
            with self.assertRaisesRegex(RuntimeError, "pip install zstandard"):
                make_scorer("zstd_abs")


class FrozenWindowTests(unittest.TestCase):
    def setUp(self):
        self.tile = np.random.default_rng(42).integers(
            0, 256, (32, 32, 3), dtype=np.uint8)
        self.specs, self.codecs = c25.window_codecs()
        self.window = dict(window_id="test", xywh=[0, 0, 32, 32],
                           pad_right=0, pad_bottom=0)

    def measure(self, tile, mask):
        rows = []
        maps, counts = c25.compression_maps(
            np.zeros_like(tile), tile, mask, [self.window],
            self.specs, self.codecs, rows.append)
        return maps, counts, rows[0]

    def test_exact_denominators_expansion_and_corruption(self):
        sample = self.tile.tobytes()
        fixed = (lambda b: b"f" * 384, lambda frame: sample)
        result = c25.measure_stream(sample, fixed)
        self.assertEqual(result["bits_per_input_byte"], 1)
        self.assertEqual(result["bits_per_rgb_pixel"], 3)
        actual = c25.measure_stream(sample, self.codecs["xz"])
        self.assertGreater(actual["bits_per_input_byte"], 8)
        for name, (encode, decode) in self.codecs.items():
            with self.subTest(codec=name):
                stream = encode(sample)
                self.assertEqual(decode(stream), sample)
                for bad in (stream[:-8], stream + b"extra"):
                    with self.assertRaisesRegex(ValueError, "decoding failed"):
                        c25.measure_stream(sample, (lambda b: bad, decode))
        with self.assertRaisesRegex(ValueError, "round trip"):
            c25.measure_stream(sample, (lzma.compress, lambda frame: b"bad"))

    @unittest.skipUnless(importlib.util.find_spec("openzl"),
                         "Optional OpenZL unavailable")
    def test_openzl_real_graphs(self):
        if not self.specs["openzl_joint"]["available"]:
            self.skipTest(self.specs["openzl_joint"]["reason"])
        from openzl import ext

        for name, n in (("openzl_joint", 1), ("openzl_separate", 3)):
            self.assertIn(name, self.codecs, self.specs[name])
            encode, _ = self.codecs[name]
            frame = encode(self.tile.tobytes())
            decoded = ext.DCtx().decompress(frame)
            self.assertEqual(len(decoded), n)
            self.assertEqual([o.content_size for o in decoded],
                             [3072 // n] * n)
            data = b"".join(o.content.as_bytes() for o in decoded)
            self.assertEqual(data, self.tile.tobytes())

    def test_crop_openzl_unavailable_never_substitutes_another_stream(self):
        crop = importlib.import_module("facade_change.2026-12-28_crop_compression")
        with patch.object(crop, "window_codecs", return_value=({"openzl_joint": {"reason": "missing"}}, {})):
            with self.assertRaisesRegex(RuntimeError, "openzl==0.3.0"):
                crop.OpenZLScorer("openzl_joint")

    @unittest.skipUnless(importlib.util.find_spec("openzl"), "Optional OpenZL unavailable")
    def test_crop_openzl_matches_diagnostic_grid_with_partial_support(self):
        crop = importlib.import_module("facade_change.2026-12-28_crop_compression")
        if not self.specs["openzl_joint"]["available"]:
            self.skipTest(self.specs["openzl_joint"]["reason"])
        ref = np.tile(self.tile, (2, 2, 1))[:53, :48]
        src = ref[::-1].copy()
        support = np.ones(ref.shape[:2], bool)
        support[:32, :32] = False
        masks = dict(support=support, synthetic_occlusion=~support, evaluable=support)
        windows = crop._window_grid("id", "clean", None, masks, dict(size=32, stride=16))["windows"]
        self.assertEqual(len(windows), 6)
        specs = {k: self.specs[k] for k in crop.CODECS}
        codecs = {k: self.codecs[k] for k in crop.CODECS}
        expected, _ = c25.compression_maps(ref, src, support, windows, specs, codecs, lambda row: None)
        for name in crop.CODECS:
            scorer = crop.OpenZLScorer(name)
            with patch.object(c25, "permute_rgb", side_effect=AssertionError("unexpected control")):
                scores = scorer(ref, src, support)
            np.testing.assert_array_equal(scorer.raw_scores, expected[name])
            np.testing.assert_array_equal(scores, -np.expm1(-expected[name] / 8))
            self.assertTrue(np.isnan(scores[~support]).all())

    def test_triples_one_order_for_every_representation(self):
        mask = np.ones((32, 32), bool)
        _, _, row = self.measure(self.tile, mask)
        _, _, again = self.measure(self.tile, mask)
        permuted, identity = c25.permute_rgb(self.tile, "test")
        self.assertEqual(identity, row["permutation_sha256"])
        self.assertEqual(identity, again["permutation_sha256"])
        self.assertFalse(np.array_equal(permuted, self.tile))
        self.assertEqual(sorted(map(tuple, self.tile.reshape(-1, 3))),
                         sorted(map(tuple, permuted.reshape(-1, 3))))
        self.assertEqual(permuted.mean(), self.tile.mean())
        for a, b in zip(self.tile.T, permuted.T):
            np.testing.assert_array_equal(np.bincount(a.ravel()),
                                          np.bincount(b.ravel()))
            self.assertEqual(c25._entropy(a.ravel()), c25._entropy(b.ravel()))
        for name in self.codecs:
            item = row["measurements"][name]
            other = again["measurements"][name]
            for key, rgb in (("original", self.tile), ("permuted", permuted)):
                if name in ("zstd_planar", "openzl_separate"):
                    rgb = rgb.transpose(2, 0, 1)
                self.assertEqual(item[key]["input_sha256"],
                                 hashlib.sha256(rgb.tobytes()).hexdigest())
                self.assertEqual(item[key]["frame_sha256"],
                                 other[key]["frame_sha256"])
            delta = item["permuted"]["bytes"] - item["original"]["bytes"]
            self.assertEqual(item["delta_bytes"], delta)
            self.assertEqual(item["delta_bits_per_rgb_pixel"],
                             8 * delta / 1024)

    def test_empty_partial_and_zero_are_distinct(self):
        mask = np.zeros((32, 32), bool)
        zero = np.zeros_like(self.tile)
        maps, counts, row = self.measure(zero, mask)
        self.assertEqual(row["permutation_exclusion"], "empty_visible_support")
        self.assertTrue(all(np.isnan(v).all() for v in maps.values()))
        self.assertFalse(counts.any())
        self.assertEqual(row["measurements"]["xz"]["status"], "excluded")
        mask[0, 0] = True
        maps, counts, single = self.measure(zero, mask)
        self.assertEqual(single["input_sha256"], row["input_sha256"])
        self.assertNotEqual(single["mask_sha256"], row["mask_sha256"])
        self.assertEqual(single["permutation_exclusion"],
                         "partial_visible_support")
        self.assertEqual(single["visible_fraction"], 1 / 1024)
        self.assertEqual(maps["mean_abs"][0, 0], 0)
        self.assertEqual(maps["entropy"][0, 0], 0)
        self.assertGreater(maps["xz"][0, 0], 0)
        np.testing.assert_array_equal(counts, mask)

    def test_unavailable_never_becomes_a_zero_score(self):
        with patch.object(c25, "_openzl", side_effect=ImportError("absent")):
            self.specs, self.codecs = c25.window_codecs()
        maps, _, row = self.measure(self.tile, np.ones((32, 32), bool))
        for name in ("openzl_joint", "openzl_separate"):
            self.assertNotIn(name, maps)
            self.assertEqual(row["measurements"][name]["status"],
                             "unavailable")
            self.assertIn("absent", row["measurements"][name]["reason"])


if __name__ == "__main__":
    unittest.main()
