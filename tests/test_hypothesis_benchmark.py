import importlib.util
import importlib
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from facade_change.hypothesis_benchmark import (
    THRESHOLDS, _building_macro, _calibrate, _case_metrics, _counts, run_hypothesis_benchmark,
)
from facade_change import crop_benchmark as benchmark
from facade_change.io import finish_record, read_json, run_record, sha256, write_json


class BenchmarkMetricTests(unittest.TestCase):
    def test_strict_grid_counts_match_prediction_at_float32_boundary(self):
        middle = np.float32(.2)
        scores = np.array([middle, np.nextafter(middle, np.float32(np.inf)),
                           np.nextafter(middle, np.float32(-np.inf)), np.nan], np.float32)
        labels = np.array([1, 0, 1, 255], np.uint8)
        tp, fp, fn, tn = _counts(scores, labels, THRESHOLDS)
        for i, threshold in enumerate(THRESHOLDS):
            prediction = scores > threshold
            self.assertEqual((int(tp[i]), int(fp[i]), int(fn[i]), int(tn[i])),
                             (int((prediction & (labels == 1)).sum()), int((prediction & (labels == 0)).sum()),
                              int((~prediction & (labels == 1)).sum()), int((~prediction & (labels == 0)).sum())))

    def test_macro_weights_buildings_equally_after_within_building_case_means(self):
        rows = [{"building_id": "many", "h0_pixel_fpr": 1., "fp": 10000, "tn": 0} for _ in range(10)]
        rows.append({"building_id": "one", "h0_pixel_fpr": 0., "fp": 0, "tn": 1})
        result = _building_macro(rows)
        self.assertEqual(result["means"]["h0_pixel_fpr"], .5)
        self.assertEqual(result["metric_building_counts"]["h0_pixel_fpr"], 2)
        self.assertNotEqual(result["means"]["h0_pixel_fpr"], 10 / 11)
        self.assertIsNone(result["means"]["f1"])

    def test_calibration_excludes_sham_and_selects_highest_exact_tie(self):
        positive = np.array([.6], np.float32)
        negative = np.array([.1], np.float32)
        h1_counts = _counts(np.concatenate([positive, negative]), np.array([1, 0]), THRESHOLDS)
        h0_counts = _counts(negative, np.array([0]), THRESHOLDS)
        rows = [({"building_id": "val", "hypothesis": "H1", "sham_self_paste": False}, h1_counts),
                ({"building_id": "val", "hypothesis": "H0", "sham_self_paste": False}, h0_counts)]
        chosen = _calibrate(rows)
        self.assertAlmostEqual(chosen["threshold"], .59, places=6)
        sham_counts = _counts(np.array([.99], np.float32), np.array([0]), THRESHOLDS)
        rows += [({"building_id": "extra-sham", "hypothesis": "H0", "sham_self_paste": True}, sham_counts)] * 100
        self.assertEqual(_calibrate(rows), chosen)

    def test_ignored_labels_never_become_false_positives(self):
        case = {"hypothesis": "H0"}
        metrics = _case_metrics(case, np.array([1., .1, .9], np.float32), np.array([255, 0, 255]), .2)
        self.assertEqual((metrics["fp"], metrics["tn"], metrics["ignored_pixel_count"]), (0, 1, 2))
        self.assertEqual(metrics["h0_pixel_fpr"], 0.)
        self.assertIsNone(metrics["f1"])


@unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV required for the existing H0/H1 fixture")
class HypothesisBenchmarkTests(unittest.TestCase):
    def setUp(self):
        # Established exporter fixture is the parent; no original images/models are reread.
        from test_hypothesis_dataset import HypothesisDatasetTests
        self.fixture = HypothesisDatasetTests("test_h0_uses_reference_and_sham_is_identical_with_matching_nuisance")
        self.fixture.setUp()
        self.root = self.fixture.root
        self.dataset, _, self.index = self.fixture._export("hypotheses")

    def tearDown(self):
        self.fixture.tearDown()

    def _run(self, name="smoke", methods=None, limit=1, **options):
        out = self.root / name
        summary = run_hypothesis_benchmark(self.dataset, out, methods=methods, max_bases_per_split=limit, **options)
        return out, summary, read_json(out / "metrics.json")

    def _rewrite_parent(self):
        write_json(self.dataset / "index.json", self.index)
        parent = read_json(self.dataset / "run.json")
        finish_record(self.dataset, parent, "completed_needs_review")

    def _save_case_array(self, case, key, array):
        path = self.dataset / case[key]
        Image.fromarray(array).save(path)
        case["artifact_sha256"][key] = sha256(path)

    def test_quick_ten_distinct_buildings_calibrate_before_test_and_save_live_metrics(self):
        for part, count, anchor in (("val", 2, 90), ("test", 6, 150)):
            for i in range(count):
                building = f"extra_{part}_{i}"
                self.fixture.split["building_assignments"][building] = part
                self.fixture._add_crop(building, part, "view", anchor + i, "only")
        write_json(self.fixture.parent / "split.json", self.fixture.split)
        self.fixture._finish_parent()
        dataset, _, _ = self.fixture._export("larger-hypotheses")
        from facade_change.hypothesis_benchmark import _case_inputs
        out = self.root / "quick-ten"
        phase_order = []

        def checked_inputs(root, parent, base, case, checked):
            phase_order.append(case["split"])
            if case["split"] == "test":
                self.assertTrue((out / "threshold_selection.json").is_file())
                choice = read_json(out / "threshold_selection.json")
                self.assertEqual(choice["methods"]["rgb_diff"]["h1_building_count"], 3)
            return _case_inputs(root, parent, base, case, checked)

        output = io.StringIO()
        with contextlib.redirect_stdout(output), patch("facade_change.benchmark_progress._load_tqdm", return_value=None), \
                patch("facade_change.hypothesis_benchmark._case_inputs", side_effect=checked_inputs):
            summary = run_hypothesis_benchmark(dataset, out, methods=["rgb_diff"], quick_bases=10, selection_seed=42)
        self.assertEqual((summary["selected_base_count"], summary["selected_case_count"], summary["scored_case_method_count"]), (10, 60, 60))
        self.assertEqual(summary["buildings_by_split"], {"train": 0, "val": 3, "test": 7})
        selection = read_json(out / "selection.json")
        self.assertEqual(len({base["building_id"] for base in selection["bases"]}), 10)
        self.assertEqual(selection["quick_selection"]["selected_case_count"], 60)
        self.assertEqual(set(selection["quick_selection"]["states"]), {"unchanged", "crack", "paint_patch"})
        live = read_json(out / "live_metrics.json")
        self.assertTrue(live["thresholds_frozen"])
        self.assertEqual(live["thresholds"], summary["thresholds"])
        self.assertEqual(live["completed_base_count"], 10)
        self.assertEqual(live["primary"]["rgb_diff"]["by_split"]["test"]["means"], summary["primary"]["rgb_diff"]["test"]["means"])
        self.assertIn("предварительные пороги", output.getvalue())
        self.assertIn("Накопленный TEST", output.getvalue())
        self.assertEqual((out / "progress.txt").read_text().count("Каждая выбранная пара:"), 10)

    def test_quick_interruption_preserves_completed_validation_and_frozen_threshold(self):
        from facade_change.hypothesis_benchmark import _case_inputs
        out = self.root / "quick-interrupted"

        def interrupted_inputs(root, parent, base, case, checked):
            if case["split"] == "test":
                self.assertTrue((out / "threshold_selection.json").is_file())
                raise KeyboardInterrupt("stop before test")
            return _case_inputs(root, parent, base, case, checked)

        with contextlib.redirect_stdout(io.StringIO()), patch("facade_change.benchmark_progress._load_tqdm", return_value=None), \
                patch("facade_change.hypothesis_benchmark._case_inputs", side_effect=interrupted_inputs):
            with self.assertRaises(KeyboardInterrupt):
                run_hypothesis_benchmark(self.dataset, out, methods=["rgb_diff"], quick_bases=10)
        self.assertEqual(read_json(out / "run.json")["status"], "interrupted")
        live = read_json(out / "live_metrics.json")
        self.assertEqual(live["completed_base_count"], 1)
        self.assertTrue(live["thresholds_frozen"])
        self.assertEqual(len(live["cases"]), 6)
        self.assertTrue((out / "progress.txt").is_file())

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("zstandard"), "PyTorch/zstandard required")
    def test_quick_all_eight_methods_use_existing_checkpoints_and_identical_cases(self):
        import importlib
        import torch
        msdzip = importlib.import_module("facade_change.2026-10-04_msdzip_h0")
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                fit = msdzip.train_msdzip_h0(self.dataset, self.root / "quick-fit", epochs=1,
                    max_train_bytes=32, max_val_bytes=16, model_batch_size=4, timesteps=2,
                    hidden_dim=4, ffn_dim=8, vocab_dim=2, window_groups=2)
                checkpoints = {rep: self.root / "quick-fit" / fit["results"][rep]["checkpoint_path"] for rep in ("abs", "mod256")}
                before = {rep: sha256(path) for rep, path in checkpoints.items()}
                methods = ["rgb_diff", "ssim", "zstd_abs", "zstd_mod256", "lzma_abs", "lzma_mod256", "msdzip_abs", "msdzip_mod256"]
                with patch("facade_change.benchmark_progress._load_tqdm", return_value=None):
                    out, summary, metrics = self._run("quick-eight", methods=methods, quick_bases=10,
                        msdzip_abs_checkpoint=checkpoints["abs"], msdzip_mod256_checkpoint=checkpoints["mod256"],
                        compression_tile_size=16, compression_stride=8)
            self.assertEqual(summary["selected_case_count"], 12)
            self.assertEqual(summary["scored_case_method_count"], 96)
            expected = set(read_json(out / "selection.json")["case_ids"])
            for method in methods:
                rows = [row for row in metrics["cases"] if row["method"] == method]
                self.assertEqual({row["case_id"] for row in rows}, expected)
                self.assertEqual({row["threshold"] for row in rows}, {summary["thresholds"][method]})
            self.assertEqual({rep: sha256(path) for rep, path in checkpoints.items()}, before)
            self.assertEqual(read_json(out / "live_metrics.json")["completed_case_method_count"], 96)
        finally:
            torch.set_num_threads(old_threads)

    def test_end_to_end_frozen_selection_primary_vs_sham_and_standalone_gallery(self):
        before = {path: sha256(path) for path in self.dataset.rglob("*") if path.is_file()}
        out, summary, metrics = self._run()
        self.assertEqual((summary["selected_base_count"], summary["selected_case_count"], summary["scored_case_method_count"]), (3, 36, 72))
        self.assertEqual(summary["buildings_by_split"], {"train": 1, "val": 1, "test": 1})
        self.assertEqual(read_json(out / "run.json")["status"], "completed_exploratory")
        self.assertEqual((out / "split.json").read_bytes(), (self.dataset / "split.json").read_bytes())
        for method in ("rgb_diff", "ssim"):
            for part in ("train", "val", "test"):
                primary, sham = metrics["primary"][method]["by_split"][part], metrics["sham_controls"][method]["by_split"][part]
                self.assertEqual((primary["case_count"], sham["case_count"]), (9, 3))
                self.assertEqual((primary["building_count"], sham["building_count"]), (1, 1))
            thresholds = {row["threshold"] for row in metrics["cases"] if row["method"] == method}
            self.assertEqual(thresholds, {summary["thresholds"][method]})
        calibration = read_json(out / "threshold_selection.json")
        self.assertTrue(calibration["exclude_self_paste"])
        self.assertTrue(all(len(record["curve"]) == 101 for record in calibration["methods"].values()))
        text = (out / "summary.txt").read_text()
        self.assertIn("TEST rgb_diff: f1=", text)
        self.assertIn("h0_pixel_fpr=", text)
        self.assertIn("EXPLORATORY", text)
        gallery = (out / "gallery.html").read_text()
        self.assertIn("gallery_inputs/", gallery)
        self.assertNotIn("../hypotheses", gallery)
        self.assertTrue(list(out.glob("gallery_inputs/**/reference_rgb.png")))
        self.assertEqual({path: sha256(path) for path in before}, before)

    def test_scorer_receives_only_base_support_even_when_source_is_fully_occluded(self):
        from facade_change.scorers import score_change
        calls = []
        def audited(reference, source, geometric_support, method="rgb_diff"):
            self.assertEqual(geometric_support.dtype, bool)
            self.assertFalse(geometric_support[0].any())
            self.assertTrue(geometric_support[1:].all())
            calls.append(geometric_support.copy())
            return score_change(reference, source, geometric_support, method=method)
        with patch("facade_change.scorers.score_change", side_effect=audited):
            out, _, metrics = self._run(methods=["rgb_diff"])
        self.assertEqual(len(calls), 36)
        occluded = [row for row in metrics["cases"] if row["scenario_id"] == "occluded"]
        self.assertTrue(all(row["evaluated_pixel_count"] == 0 and row["fp"] == 0 for row in occluded))
        for row in occluded:
            scores = np.load(out / row["score_path"], allow_pickle=False)
            self.assertTrue(np.isfinite(scores[1:]).all())
            self.assertTrue(np.isnan(scores[0]).all())
        self.assertTrue(any(np.asarray(Image.open(out / row["prediction_path"]))[1:].any() for row in occluded))

    @unittest.skipUnless(importlib.util.find_spec("zstandard"), "Optional zstandard codec required")
    def test_compression_uses_existing_protocol_and_preserves_native_bpb(self):
        methods = ["rgb_diff", "ssim", "zstd_abs", "zstd_mod256", "lzma_abs", "lzma_mod256"]
        out, summary, metrics = self._run("compression", methods=methods, compression_tile_size=16, compression_stride=8)
        self.assertEqual(summary["scored_case_method_count"], 36 * len(methods))
        selection = read_json(out / "threshold_selection.json")
        self.assertEqual(set(selection["methods"]), set(methods))
        record = read_json(out / "run.json")
        for row in metrics["cases"]:
            if row["method"] in {"rgb_diff", "ssim"}:
                self.assertIsNone(row["native_bpb_path"])
                continue
            raw = np.load(out / row["native_bpb_path"], allow_pickle=False)
            scores = np.load(out / row["score_path"], allow_pickle=False)
            self.assertEqual(raw.dtype, np.float32)
            self.assertTrue(np.isnan(raw[0]).all())
            np.testing.assert_allclose(scores[1:], -np.expm1(-raw[1:] / 8), rtol=1e-6, atol=1e-7)
            self.assertGreater(row["native_bpb_supported_mean"], 0)
            self.assertEqual(record["config"]["scorers"][row["method"]]["tile_size"], 16)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch predictor required")
    def test_original_msdzip_checkpoint_runs_through_shared_evaluator(self):
        import importlib
        import torch
        msdzip = importlib.import_module("facade_change.2026-10-04_msdzip_h0")
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            fit = self.root / "original-fit"
            result = msdzip.train_msdzip_h0(
                self.dataset, fit, representations=["abs"], epochs=1,
                max_train_bytes=32, max_val_bytes=16, model_batch_size=32,
                timesteps=2, vocab_dim=2, hidden_dim=4, ffn_dim=8, window_groups=16,
                max_bases_per_split=1,
            )
            checkpoint = fit / result["results"]["abs"]["checkpoint_path"]
            out, summary, metrics = self._run("original-evaluation", methods=["msdzip_abs"],
                                             msdzip_abs_checkpoint=checkpoint)
            self.assertEqual(summary["scored_case_method_count"], 36)
            metadata = read_json(out / "run.json")["config"]["scorers"]["msdzip_abs"]
            self.assertTrue(metadata["checkpoint_dataset_verified"])
            self.assertEqual(metadata["source_sha256"], msdzip.SOURCE_SHA256)
            self.assertEqual(len({row["threshold"] for row in metrics["cases"]}), 1)
            self.assertTrue(all((out / row["native_bpb_path"]).is_file() for row in metrics["cases"]))
        finally:
            torch.set_num_threads(previous_threads)

    def test_test_oracle_mask_changes_leave_scores_and_validation_thresholds_unchanged(self):
        first_out, first_summary, first = self._run("before-oracle", methods=["rgb_diff"])
        for case in self.index["cases"]:
            if case["split"] != "test" or case["scenario_id"] != "occluded":
                continue
            with Image.open(self.dataset / case["reference_support"]) as image:
                support = np.asarray(image) == 255
            with Image.open(self.dataset / case["true_edit_mask_reference"]) as image:
                edit = np.asarray(image) == 255
            for key in ("source_support", "true_visibility", "comparable"):
                self._save_case_array(case, key, support.astype(np.uint8) * 255)
            self._save_case_array(case, "source_occlusion", np.zeros(support.shape, np.uint8))
            self._save_case_array(case, "visible_edit_mask_reference", (edit & support).astype(np.uint8) * 255)
            labels = np.full(support.shape, 255, np.uint8)
            labels[support] = edit[support].astype(np.uint8)
            self._save_case_array(case, "labels_reference", labels)
            case["comparable_fraction"] = float(support.mean())
            case["visible_edit_pixel_count"] = int(edit.sum())
            case["retained_visible_edit_fraction"] = 1. if edit.any() else None
            case["exclude_from_visible_recall"] = False
        self._rewrite_parent()
        second_out, second_summary, second = self._run("after-oracle", methods=["rgb_diff"])
        self.assertEqual(first_summary["thresholds"], second_summary["thresholds"])
        self.assertEqual({row["case_id"]: row["score_sha256"] for row in first["cases"]},
                         {row["case_id"]: row["score_sha256"] for row in second["cases"]})
        self.assertEqual(read_json(first_out / "threshold_selection.json"), read_json(second_out / "threshold_selection.json"))
        self.assertNotEqual(first_summary["primary"]["rgb_diff"]["test"], second_summary["primary"]["rgb_diff"]["test"])

    def test_case_maps_are_deterministic_and_zero_limit_selects_all_frozen_bases(self):
        _, first_summary, first = self._run("first", methods=["rgb_diff"])
        _, second_summary, second = self._run("second", methods=["rgb_diff"])
        self.assertEqual(first_summary["thresholds"], second_summary["thresholds"])
        self.assertEqual([(row["case_id"], row["score_sha256"], row["prediction_sha256"]) for row in first["cases"]],
                         [(row["case_id"], row["score_sha256"], row["prediction_sha256"]) for row in second["cases"]])
        _, full_summary, _ = self._run("all", methods=["rgb_diff"], limit=0)
        self.assertEqual((full_summary["selected_base_count"], full_summary["selected_case_count"]), (6, 72))

    def test_changed_selected_bytes_and_split_leakage_fail_provenance(self):
        selected = run_hypothesis_benchmark(self.dataset, self.root / "pick", methods=["rgb_diff"])
        selection = read_json(self.root / "pick/selection.json")
        identifier = selection["case_ids"][0]
        case = next(row for row in self.index["cases"] if row["case_id"] == identifier)
        path = self.dataset / case["source_rgb"]
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "Dataset artifact changed"):
            self._run("changed", methods=["rgb_diff"])
        self.assertEqual(read_json(self.root / "changed/run.json")["status"], "failed")
        path.write_bytes(original)
        self.index["cases"][0]["split"] = "test" if self.index["cases"][0]["split"] != "test" else "val"
        self._rewrite_parent()
        with self.assertRaisesRegex(ValueError, "Case identity disagrees"):
            self._run("leak", methods=["rgb_diff"])
        self.assertFalse((self.root / "leak").exists())

    def test_default_real_eighteen_scenario_export_scores_same_216_cases(self):
        from facade_change.hypothesis_dataset import prepare_hypothesis_dataset
        config = Path(__file__).resolve().parents[1] / "configs/2026-10-04_h0h1_controls.json"
        full_dataset = self.root / "full-hypotheses"
        prepare_hypothesis_dataset(self.fixture.parent, config, full_dataset)
        summary = run_hypothesis_benchmark(full_dataset, self.root / "full-smoke")
        self.assertEqual((summary["selected_base_count"], summary["selected_case_count"], summary["scored_case_method_count"]), (3, 216, 432))
        out = self.root / "full-smoke"
        for method in ("rgb_diff", "ssim"):
            self.assertEqual(len(list((out / "heatmaps" / method).glob("*.png"))), 36)
        metrics = read_json(out / "metrics.json")
        self.assertEqual({row["case_id"] for row in metrics["cases"] if row["method"] == "rgb_diff"},
                         {row["case_id"] for row in metrics["cases"] if row["method"] == "ssim"})


@unittest.skipUnless(importlib.util.find_spec("cv2") and importlib.util.find_spec("pycocotools"), "OpenCV/COCO required")
class CropDevelopmentBenchmarkTests(unittest.TestCase):
    def setUp(self):
        import csv
        from facade_change import annotation_targets, crop_targets
        from facade_change.crop_selection import DEFAULTS, VERSION
        from facade_change.hypothesis_dataset import prepare_hypothesis_dataset
        module = importlib.import_module("test_2026-10-25_history_targets")
        self.fixture = module.CropTargetPipelineTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root, self.crops = self.fixture.root, self.fixture.crops
        self.silence = contextlib.redirect_stdout(io.StringIO())
        self.silence.__enter__()
        self.addCleanup(self.silence.__exit__, None, None, None)
        full_args = self.fixture.args("--gallery-limit", "0", "--out", str(self.root / "all-targets"))
        crop_targets.export_crop_targets(full_args)
        full = read_json(self.root / "all-targets/index.json")
        data, source = crop_targets.load_crops(self.crops, ("train", "val"), self.fixture.annotation_manifest)
        index = read_json(data.index_path)
        by_id = {r["dataset_crop_id"]: r for r in index["crops"]}
        crop_rows, class_rows = [], []
        for event in full["events"]:
            row = by_id[event["dataset_crop_id"]]
            meta = {k: row[k] for k in ("dataset_crop_id", "pair_id", "building_id", "view_id", "split",
                                        "reference_year", "source_year", "alignment_method")}
            crop_rows.append(dict(meta, status={1: "changed", 0: "stable", "": "unknown"}[event["label"]],
                reason=event["reason"], known_pixels=event["known_pixels"], known_fraction=event["known_fraction"],
                changed_pixels=event["changed_pixels"], uncomparable_target_pixels=event["uncomparable_target_pixels"]))
            packed = []
            for observation in data.tracks[event["track_id"]]["observations"]:
                record = full["observations"][observation["observation_id"]]
                with np.load(self.root / "all-targets" / record["artifact_path"], allow_pickle=False) as arrays:
                    packed.append(arrays["packed"].copy())
            with np.load(self.root / "all-targets" / event["target_path"], allow_pickle=False) as arrays:
                for channel, (category, layer) in enumerate(zip(source["categories"], arrays["class_targets"])):
                    bit = 1 << channel
                    possible = ((packed[0] | packed[1]) & bit) != 0
                    if not possible.any():
                        continue
                    valid = layer != 255
                    n, changed = int(valid.sum()), int((layer == 1).sum())
                    a, b = [int((((p & bit) != 0) & valid).sum()) for p in packed]
                    class_rows.append(dict(meta, category_id=category["id"], category=category["name"],
                        status="changed" if changed >= 8 else "unknown", known_pixels=n,
                        known_fraction=n/round(row["valid_fraction"]*256), changed_pixels=changed,
                        change_fraction=changed/n if n else None, before_fraction=a/n if n else None,
                        after_fraction=b/n if n else None, area_delta=(b-a)/n if n else None,
                        uncomparable_target_pixels=int((possible & ~valid).sum())))
        statistics = self.root / "statistics"
        statistics.mkdir()
        for name, rows in (("crops.csv", crop_rows), ("class_changes.csv", class_rows)):
            with (statistics / name).open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        write_json(statistics / "summary.json", dict(all_crop_pairs=len(index["crops"]), processed_crop_pairs=len(crop_rows),
            classes=[dict(category_id=c["id"], category=c["name"]) for c in source["categories"]]))
        write_json(statistics / "experiment_contract.json", dict(inputs=dict(data.fingerprints.files),
                   annotation_core_sha256=sha256(annotation_targets.__file__)))
        finish_record(statistics, run_record("crop_statistics", dict(crops=str(self.crops))), "completed")
        config = self.root / "controls.json"
        write_json(config, dict(include_real_pairs=True, selection=dict(DEFAULTS, strategy=VERSION, max_pairs=6),
            states=["unchanged", "crack", "paint_patch", "self_paste"], scenarios=[
                dict(id="clean", kind="identity"), dict(id="exposure", kind="exposure", gain=1.2),
                dict(id="occluded", kind="occlusion", rectangle=[0., 0., 1., 1.])]))
        self.augmented = self.root / "augmented"
        self.plan = self.root / "plan"
        prepare_hypothesis_dataset(self.crops, config, self.plan, statistics_run=statistics, plan_only=True)
        prepare_hypothesis_dataset(self.crops, config, self.augmented, selection_plan=self.plan)
        self.selected = read_json(self.augmented / "cohort_selection.json")["selected"]
        self.targets = self.root / "selected-targets"
        self.target_args = self.fixture.args("--selection-plan", str(self.augmented), "--gallery-limit", "0", "--out", str(self.targets))
        crop_targets.export_crop_targets(self.target_args)

    def args(self, *extra):
        from facade_change.crop_benchmark import parser
        return parser().parse_args(["--dataset-run", str(self.augmented), "--targets-run", str(self.targets),
            "--out", str(self.root / "benchmark"), "--methods", "rgb_diff", "ssim", "--gallery-limit", "4", *extra])

    def csv(self, name):
        import csv
        with (self.root / "benchmark" / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_subset_projects_only_frozen_pairs_and_matches_full_dense_and_homography_maps(self):
        from facade_change import crop_targets
        full = {r["dataset_crop_id"]: r for r in read_json(self.root / "all-targets/index.json")["events"]}
        selected = read_json(self.targets / "index.json")
        self.assertEqual({r["dataset_crop_id"] for r in selected["events"]}, {r["dataset_crop_id"] for r in self.selected})
        self.assertLess(len(selected["events"]), len(full))
        for event in selected["events"]:
            with np.load(self.targets / event["target_path"], allow_pickle=False) as a, \
                    np.load(self.root / "all-targets" / full[event["dataset_crop_id"]]["target_path"], allow_pickle=False) as b:
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
        # Missing unselected crop files must not trigger their validation/projection.
        chosen = {r["dataset_crop_id"] for r in self.selected}
        for row in self.fixture.index["crops"]:
            if row["dataset_crop_id"] not in chosen:
                (self.crops / row["path"] / "reference_support.png").unlink()
        original_open = Image.open
        def supports_only(path, *args, **kwargs):
            if "support" not in Path(path).name and Path(path).name != "geometric_overlap.png":
                raise AssertionError("Mask-only export decoded RGB")
            return original_open(path, *args, **kwargs)
        args = self.fixture.args("--selection-plan", str(self.plan), "--gallery-limit", "0", "--out", str(self.root / "mask-only"))
        with patch("PIL.Image.open", side_effect=supports_only), \
                patch("facade_change.crop_selection.verify_plan", side_effect=AssertionError("Historical IDs must not rerank")):
            report = crop_targets.export_crop_targets(args)
        self.assertEqual(report["events"], len(chosen))
        self.assertFalse(list((self.root / "mask-only").rglob("*.png")))

    def test_both_branches_real_cpu_methods_per_class_metrics_and_unknown_occlusion(self):
        from facade_change import crop_benchmark
        before = {str(p): sha256(p) for root in (self.augmented, self.targets, self.crops)
                  for p in root.rglob("*") if p.is_file()}
        result = crop_benchmark.run(self.args())
        self.assertFalse(result["test_used"])
        self.assertEqual(result["computed_maps"], result["case_method_evaluations"])
        self.assertEqual(result["methods"], ["rgb_diff", "ssim"])
        self.assertEqual({r["category"] for r in self.csv("classes.csv")}, {"WALL", "CRACK"})
        for row in self.csv("cases.csv"):
            if row["branch"] == "real" and row["scenario_id"] == "occluded":
                self.assertEqual(int(row["valid_pixels"]), 0)
                self.assertEqual(int(row["ignored_pixels"]), 256)
                self.assertEqual(row["f1"], "")
        choices = read_json(self.root / "benchmark/threshold_selection.json")
        self.assertTrue(all(c["selection_split"] == "train" and c["selection_scenario"] == "identity"
            for methods in choices["methods"].values() for c in methods.values()))
        self.assertTrue((self.root / "benchmark/gallery.html").is_file())
        self.assertEqual(before, {str(p): sha256(p) for root in (self.augmented, self.targets, self.crops)
                                 for p in root.rglob("*") if p.is_file()})

    def test_real_occlusion_is_evaluation_only_and_never_changes_scorer_geometry(self):
        from facade_change.crop_benchmark import FrozenCrops
        data = FrozenCrops(self.augmented, self.targets, ["real"], 0)
        clean = next(c for c in data.cases if c["scenario_id"] == "clean")
        occluded = next(c for c in data.cases if c["scenario_id"] == "occluded" and c["parent_dataset_crop_id"] == clean["parent_dataset_crop_id"])
        a, b = data.inputs(clean), data.inputs(occluded)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[2], b[2])
        self.assertTrue(a[2].any())
        self.assertTrue((b[3] == 255).all() and (b[4] == 255).all())
        self.assertFalse(np.array_equal(a[1], b[1]))

    def test_wrong_target_snapshot_and_channel_order_fail_before_model_creation(self):
        from facade_change import crop_benchmark
        index = read_json(self.targets / "index.json")
        index["crop_index_sha256"] = "wrong-snapshot"
        write_json(self.targets / "index.json", index)
        finish_record(self.targets, read_json(self.targets / "run.json"), "completed")
        with patch.object(crop_benchmark, "make_scorer", side_effect=AssertionError("Model started")) as make:
            with self.assertRaisesRegex(ValueError, "different crop snapshot"):
                crop_benchmark.run(self.args())
            make.assert_not_called()
        self.assertFalse((self.root / "benchmark").exists())

    def test_target_category_permutation_is_rejected_before_any_inference(self):
        from facade_change import crop_benchmark
        index = read_json(self.targets / "index.json")
        event = index["events"][0]
        path = self.targets / event["target_path"]
        with np.load(path, allow_pickle=False) as archive:
            arrays = {k: archive[k].copy() for k in archive.files}
        arrays["category_ids"] = arrays["category_ids"][::-1]
        np.savez_compressed(path, **arrays)
        event["target_sha256"] = sha256(path)
        write_json(self.targets / "index.json", index)
        finish_record(self.targets, read_json(self.targets / "run.json"), "completed")
        with patch.object(crop_benchmark, "make_scorer", side_effect=AssertionError("Inference started")):
            with self.assertRaisesRegex(ValueError, "mapping mismatch"):
                crop_benchmark.run(self.args())

    def test_resume_reuses_committed_score_maps_and_keeps_completed_outputs_immutable(self):
        from facade_change import crop_benchmark
        RunStore = importlib.import_module("facade_change.2026-10-14_temporal_experiment").RunStore
        original_save, original_make = RunStore.save_unit, crop_benchmark.make_scorer
        calls = []
        def make(method, **options):
            wrapped = original_make(method, **options)
            class Counted:
                metadata = wrapped.metadata
                raw_scores = None
                def __call__(self, *args):
                    calls.append(method)
                    return wrapped(*args)
            return Counted()
        def interrupt(store, record, arrays):
            result = original_save(store, record, arrays)
            if len(list((store.out / "units").glob("*.json"))) == 3:
                raise KeyboardInterrupt()
            return result
        with patch.object(crop_benchmark, "make_scorer", side_effect=make), patch.object(RunStore, "save_unit", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                crop_benchmark.run(self.args("--methods", "rgb_diff"))
        self.assertEqual(read_json(self.root / "benchmark/run.json")["status"], "interrupted")
        old = {p: sha256(p) for p in (self.root / "benchmark/maps").glob("*.npz")}
        with patch.object(crop_benchmark, "make_scorer", side_effect=make):
            result = crop_benchmark.run(self.args("--methods", "rgb_diff", "--resume"))
        self.assertEqual(len(calls), result["case_method_evaluations"])
        self.assertGreaterEqual(result["reused_map_reads"], 3)
        self.assertEqual(old, {p: sha256(p) for p in old})
        self.assertEqual(len(self.csv("cases.csv")), result["case_method_evaluations"])
        with self.assertRaisesRegex(ValueError, "completed outputs are immutable"):
            crop_benchmark.run(self.args("--methods", "rgb_diff", "--resume"))

    def test_val_inference_starts_after_threshold_freeze_and_sees_only_rgb_and_geometry(self):
        from facade_change import crop_benchmark
        original_make, observations = crop_benchmark.make_scorer, []
        val_pixels = set()
        for case in read_json(self.augmented / "real_pairs/index.json")["cases"]:
            if case["split"] == "val":
                with Image.open(self.augmented / case["reference_rgb"]) as image:
                    val_pixels.add(tuple(np.asarray(image)[0, 0]))
        def make(method, **options):
            wrapped = original_make(method, **options)
            class Checked:
                metadata = wrapped.metadata
                raw_scores = None
                def __call__(self, *args):
                    self_count = len(args)
                    self_test.assertEqual(self_count, 3)
                    reference, source, support = args
                    self_test.assertEqual((reference.dtype, source.dtype, support.dtype), (np.uint8, np.uint8, np.bool_))
                    if tuple(reference[0, 0]) in val_pixels:
                        choice = read_json(self_test.root / "benchmark/threshold_selection.json")
                        self_test.assertIn(method, choice["methods"])
                        observations.append(choice["methods"][method])
                    return wrapped(*args)
            return Checked()
        self_test = self
        with patch.object(crop_benchmark, "make_scorer", side_effect=make):
            crop_benchmark.run(self.args("--methods", "rgb_diff"))
        self.assertTrue(observations)
        self.assertTrue(all(o == observations[0] for o in observations))

    def test_author_native_mask_is_preserved_without_calibration(self):
        from facade_change import crop_benchmark
        class Native:
            def __init__(self, method, options, pool):
                self.metadata = dict(method=method, output_kind="native_mask", implementation_version="test-seam")
                self.raw_scores = None
                self.native_prediction = None
            def activate(self):
                return self.metadata
            def __call__(self, reference, source, support):
                self.native_prediction = (np.indices(support.shape)[1] < 4) & support
                scores = self.native_prediction.astype(np.float32)
                scores[~support] = np.nan
                return scores
            def close(self):
                pass
        with patch.object(crop_benchmark, "RemoteScorer", Native), \
                patch.object(crop_benchmark, "_calibrate", side_effect=AssertionError("Native threshold was fitted")):
            crop_benchmark.run(self.args("--methods", "anychange"))
        choices = read_json(self.root / "benchmark/threshold_selection.json")["methods"]["anychange"]
        self.assertTrue(all(c["threshold"] == .5 and c["selection_split"] is None for c in choices.values()))
        with np.load(next((self.root / "benchmark/maps").glob("*.npz")), allow_pickle=False) as archive:
            prediction, scores = archive["native_prediction"], archive["scores"]
            np.testing.assert_array_equal(scores[np.isfinite(scores)], prediction[np.isfinite(scores)].astype(np.float32))


class CropDevelopmentMetricTests(unittest.TestCase):
    def test_calibration_rejects_val_and_perturbed_train_and_excludes_sham(self):
        from facade_change.crop_benchmark import _calibrate
        grid = THRESHOLDS
        positive = _counts(np.array([.7, .1], np.float32), np.array([1, 0], np.uint8), grid)
        negative = _counts(np.array([.1], np.float32), np.array([0], np.uint8), grid)
        meta = dict(building_id="train", split="train", nuisance_kind="identity", sham_self_paste=False)
        samples = [(meta, positive), (meta, negative)]
        choice = _calibrate(samples, grid)
        self.assertEqual(choice["selection_split"], "train")
        self.assertLess(choice["threshold"], .7)
        self.assertGreater(choice["threshold"], .1)
        sham = dict(meta, sham_self_paste=True)
        self.assertEqual(_calibrate(samples+[(sham, negative)]*100, grid), choice)
        for changed in (dict(meta, split="val"), dict(meta, nuisance_kind="exposure")):
            with self.assertRaisesRegex(ValueError, "clean TRAIN"):
                _calibrate([(changed, positive)], grid)

    def test_building_macro_weights_buildings_equally_and_keeps_missing_metrics_undefined(self):
        from facade_change.crop_benchmark import Macro
        aggregate = Macro()
        base = dict(method="rgb_diff", branch="real", split="val", target_type="class", category_id=9,
                    category="CRACK", scenario_id="clean", hypothesis="", sham_self_paste=False,
                    f1=1., iou=1., precision=1., recall=1., fpr=0.)
        for _ in range(100):
            aggregate.add(dict(base, building_id="many"))
        aggregate.add(dict(base, building_id="one", f1=0., iou=0.))
        aggregate.add(dict(base, building_id="unknown", **{m: None for m in ("f1", "iou", "precision", "recall", "fpr")}))
        row = next(r for r in aggregate.rows() if r["scenario_id"] == "all")
        self.assertEqual(row["f1"], .5)
        self.assertEqual(row["building_count"], 3)
        self.assertEqual(row["f1_building_count"], 2)


class FullCropBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.crops, self.targets = self.root / "crops", self.root / "targets"
        self.crops.mkdir()
        self.targets.mkdir()
        self.categories = [{"id": 4, "name": "ORNAMENT_INTACT"}, {"id": 9, "name": "CRACK"}]
        split = dict(mode="reviewed", development_only=False,
                     building_assignments={"b-" + part: part for part in ("train", "val", "test")})
        self.rows, self.events = [], []
        for part_index, part in enumerate(("train", "val", "test")):
            for variant, state in enumerate(("positive", "stable", "unknown")):
                pair = f"{part}-{variant}-a-{part}-{variant}-b"
                reference_id, source_id = f"{part}-{variant}-a", f"{part}-{variant}-b"
                directory = self.crops / pair / "tile"
                directory.mkdir(parents=True)
                reference = np.full((16, 16, 3), 10 + part_index * 20 + variant, np.uint8)
                source = reference.copy()
                source[:, :8] += 80 if state == "positive" else 5
                support = np.ones((16, 16), bool)
                support[-1] = False
                for name, array in (("reference_rgb", reference), ("source_rgb", source),
                                    ("reference_support", support.astype(np.uint8) * 255),
                                    ("source_support", support.astype(np.uint8) * 255),
                                    ("geometric_overlap", support.astype(np.uint8) * 255)):
                    Image.fromarray(array).save(directory / (name + ".png"))
                artifacts = {path.name: sha256(path) for path in directory.iterdir()}
                row = dict(dataset_crop_id=pair + "/tile", pair_id=pair, crop_id="tile", path=pair + "/tile",
                           building_id="b-" + part, view_id="v-" + part, split=part,
                           reference_id=reference_id, source_id=source_id, reference_year=2010, source_year=2020,
                           reference_rgb=pair + "/tile/reference_rgb.png", source_rgb=pair + "/tile/source_rgb.png",
                           geometric_overlap=pair + "/tile/geometric_overlap.png", tile_shape=[16, 16],
                           bbox_canvas_xyxy=[0, 0, 16, 16], valid_fraction=float(support.mean()),
                           reference_to_crop=np.eye(3).tolist(), source_to_crop=np.eye(3).tolist(),
                           dense_geometry=None, source_image_sha256={"reference": artifacts["reference_rgb.png"],
                                                                    "source": artifacts["source_rgb.png"]},
                           artifact_sha256=artifacts)
                write_json(directory / "crop.json", row)
                self.rows.append(row)
                layers = np.zeros((2, 16, 16), np.uint8)
                if state == "positive":
                    layers[1, :, :8] = 1
                elif state == "unknown":
                    layers[:] = 255
                layers[:, ~support] = 255
                target = np.full((16, 16), 255, np.uint8)
                target[np.all(layers == 0, axis=0)] = 0
                target[np.any(layers == 1, axis=0)] = 1
                target_path = self.targets / f"{part}-{state}.npz"
                np.savez_compressed(target_path, target=target, class_targets=layers,
                                    category_ids=np.array([4, 9]))
                self.events.append(dict(dataset_crop_id=row["dataset_crop_id"], pair_id=pair,
                    building_id=row["building_id"], view_id=row["view_id"], split=part,
                    previous_year=2010, current_year=2020, target_path=target_path.name,
                    target_sha256=sha256(target_path)))
        self.index = dict(schema_version=1, split=split, categories=self.categories, crops=self.rows,
                          input_sha256={"manifest": "fixture"})
        write_json(self.crops / "split.json", split)
        write_json(self.crops / "summary.json", dict(index_path="index.json", crop_count=len(self.rows)))
        self.save_crops()
        self.target_index = dict(crop_index_sha256=sha256(self.crops / "index.json"), events=self.events,
                                contract=dict(categories=self.categories, target_channels=[0, 1]))
        self.save_targets()
        silence = contextlib.redirect_stdout(io.StringIO())
        silence.__enter__()
        self.addCleanup(silence.__exit__, None, None, None)

    def save_crops(self):
        write_json(self.crops / "index.json", self.index)
        write_json(self.crops / "run.json", dict(kind="crop_dataset", status="completed", artifact_sha256={
            path.relative_to(self.crops).as_posix(): sha256(path)
            for path in self.crops.rglob("*") if path.is_file() and path.name != "run.json"}))

    def save_targets(self):
        write_json(self.targets / "index.json", self.target_index)
        write_json(self.targets / "run.json", dict(kind="crop_annotation_targets", status="completed", artifact_sha256={
            path.relative_to(self.targets).as_posix(): sha256(path)
            for path in self.targets.rglob("*") if path.is_file() and path.name != "run.json"}))

    def args(self, *extra):
        return benchmark.parser().parse_args(["--crops", str(self.crops), "--targets-run", str(self.targets),
            "--out", str(self.root / "run"), "--gallery-limit", "3", "--methods", "rgb_diff", *extra])

    def test_all_splits_stable_unknown_and_class_metrics(self):
        result = benchmark.run(self.args("--methods", "rgb_diff", "ssim"))
        self.assertEqual(result["computed_maps"], 18)
        self.assertEqual(result["selected_by_split"], dict(train=3, val=3, test=3))
        self.assertTrue(result["test_used"])
        self.assertTrue(result["complete_requested_splits"])
        self.assertEqual(set(result["overall_by_split"]), {"train", "val", "test"})
        for counts in result["coverage_by_split"].values():
            self.assertEqual((counts["known_pairs"], counts["positive_pairs"], counts["unknown_pairs"]), (2, 1, 1))
        with (self.root / "run/cases.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        unknown = [r for r in rows if r["valid_pixels"] == "0"]
        self.assertEqual(len(unknown), 6)
        self.assertTrue(all(r["f1"] == "" and r["fpr"] == "" for r in unknown))
        thresholds = read_json(self.root / "run/threshold_selection.json")
        self.assertEqual(result["threshold_split"], "clean VAL")
        self.assertTrue(all(m["real"]["selection_split"] == "val" for m in thresholds["methods"].values()))
        with (self.root / "run/classes.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 36)

    def layer_pool(self, calls):
        rgb = benchmark.make_scorer("rgb_diff")

        class Pool:
            stderr_path = None

            def __init__(self, **kwargs):
                pass

            def activate(self, method, settings):
                return dict(method=method, output_kind="score", layer_comparison=settings["export_layers"])

            def score(self, method, settings, reference, source, support):
                calls.append(method)
                scores = rgb(reference, source, support)
                extra = {key: scores * np.float32((i + 1) / 8) for i, key in enumerate(benchmark.LAYER_MAPS)}
                return dict(scores=scores, auxiliary_arrays=extra, metadata=self.activate(method, settings))

            def release(self):
                pass

        return Pool

    def test_crop_layers_share_one_archive_and_calibrate_separately(self):
        calls = []
        with patch.object(benchmark, "RemotePool", self.layer_pool(calls)):
            result = benchmark.run(self.args("--methods", "dinov2", "--dino-layers"))
        self.assertEqual(len(calls), 9)
        self.assertEqual(result["methods"], ["dinov2", *benchmark.LAYER_MAPS])
        self.assertEqual(result["case_method_evaluations"], 9 * 7)
        run = self.root / "run"
        thresholds = read_json(run / "threshold_selection.json")["methods"]
        self.assertTrue(all(v["real"]["selection_split"] == "val" for v in thresholds.values()))
        self.assertGreater(len({v["real"]["threshold"] for v in thresholds.values()}), 1)
        with (run / "cases.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 63)
        self.assertEqual(len({r["score_path"] for r in rows}), 9)
        with np.load(run / rows[0]["score_path"], allow_pickle=False) as archive:
            self.assertEqual(set(archive.files), {r["score_key"] for r in rows})
            np.testing.assert_array_equal(archive["dinov2_block_2"], archive["scores"] / 8)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch dependency is unavailable")
    def test_train_fusion_from_verified_maps_and_replay_frozen_head(self):
        calls = []
        cd = importlib.import_module("facade_change.2026-12-28_cd_all")
        name = "dinov2_learned"
        self.assertEqual(cd.methods([name], full=True), ["dinov2", name])
        self.assertNotIn(name, cd.methods(None, ["dinov2"], full=True))
        dev = self.root / "dev"
        for root, parts in ((dev, ["train", "val"]), (self.root / "held", ["test"])):
            root.mkdir()
            prior = parts == ["test"]
            with benchmark.gate.policy(prior, dev / "dinov2" if prior else None), \
                    patch.object(benchmark, "RemotePool", self.layer_pool(calls)):
                benchmark.run(self.args("--out", str(root / "dinov2"), "--splits", *parts,
                                        "--methods", "dinov2", "--dino-layers"))
            with benchmark.gate.policy(prior, dev / name if prior else None):
                benchmark.run(self.args("--out", str(root / name), "--splits", *parts,
                                        "--methods", name, "--component-runs", str(root)))
            fit = read_json(root / name / f"method_contracts/{name}.json")["settings"]["fit"]
            self.assertEqual((fit["samples"], fit["known_pixels"], fit["changed_pixels"]), (2, 480, 120))
            self.assertNotEqual(fit["parameter_sha256"], fit["initial_sha256"])
            cuts = read_json(root / name / "threshold_selection.json")["methods"]
            if prior:
                self.assertEqual(fit, saved)
                self.assertEqual(cuts, selected)
            else:
                saved, selected = fit, cuts
                self.assertEqual(cuts[name]["real"]["selection_split"], "val")
            with (root / name / "cases.csv").open() as f:
                row = next(csv.DictReader(f))
            uid = benchmark.digest(["dinov2", "real", row["case_id"]])
            with np.load(root / "dinov2/maps" / f"{uid}.npz") as maps:
                values = {k: maps["scores" if k == "dinov2" else k].ravel() for k in benchmark.learned.MAPS}
                expected = benchmark.learned.predict(values, fit)
            with np.load(root / name / row["score_path"]) as maps:
                np.testing.assert_allclose(maps["scores"].ravel(), expected, atol=1e-6, equal_nan=True)
        self.assertEqual(calls, ["dinov2"] * 9)

    def test_smoke_pairs_use_only_two_train_crops_without_calibration(self):
        args = self.args("--splits", "train", "--smoke-pairs", "2")
        with patch.object(benchmark, "_calibrate", side_effect=AssertionError("unexpected calibration")):
            summary = benchmark.run(args)
        self.assertEqual(summary["selected_by_split"], {"train": 2})
        self.assertEqual(summary["computed_maps"], 2)
        self.assertIsNone(summary["threshold_split"])
        self.assertFalse(summary["complete_requested_splits"])
        ids = read_json(self.root / "run/selection.json")["pair_ids"]
        train = [r["dataset_crop_id"] for r in self.rows if r["split"] == "train"]
        self.assertCountEqual(ids, sorted(train, key=benchmark.digest)[:2])

    def test_openzl_fusions_join_maps_by_id_without_inference(self):
        config = self.root / "methods.json"
        write_json(config, {"methods": {"msdzip_abs": {"checkpoint_path": "test.pt"}}})

        class Scores:
            def __init__(self, method, *args, **kwargs):
                self.metadata = dict(method=method, output_kind="score")
                if method == "msdzip_abs":
                    self.metadata["evaluation_split_audit"] = dict(exploratory_splits=["val"])

            def activate(self):
                pass

            def __call__(self, reference, source, support):
                if self.metadata["method"] == "dinov2":
                    return np.where(support, reference[:, :, 0] / 255, np.nan).astype(np.float32)
                raw = 2 if self.metadata["method"] == "msdzip_abs" else 6
                self.raw_scores = np.where(support, raw, np.nan).astype(np.float32)
                return -np.expm1(-self.raw_scores / 8)

        def run(method, *args):
            return benchmark.run(self.args("--methods", method, "--methods-config", str(config),
                                           "--out", str(self.root / method), *args))

        with patch.object(benchmark, "RemoteScorer", Scores), \
                patch.object(benchmark, "make_scorer", Scores), \
                patch.object(benchmark.compression, "OpenZLScorer", Scores):
            for name in ("dinov2", "msdzip_abs", "openzl_separate"):
                run(name)
        components = ["--component-runs", str(self.root)]
        for name in ("b11_openzl", "b11_msdzip_openzl"):
            with patch.object(benchmark.RemotePool, "activate", side_effect=AssertionError("reloaded model")), \
                    patch.object(benchmark, "make_scorer", side_effect=AssertionError("new inference")):
                result = run(name, *components)
            self.assertEqual(result["computed_maps"], 9)
            triple = name == "b11_msdzip_openzl"
            if triple:
                self.assertEqual(result["checkpoint_exposure"][name]["exploratory_splits"], ["val"])
            folder = self.root / name
            threshold = read_json(folder / "threshold_selection.json")["methods"][name]["real"]
            self.assertEqual(threshold["selection_split"], "val")
            for unit in (folder / "units").glob("*.json"):
                record = read_json(unit)
                ref = np.asarray(Image.open(self.crops / record["case_id"] / "reference_rgb.png"))
                expected = [ref[0, 0, 0] / 255, 1 - np.exp(-6 / 8)]
                if triple:
                    expected.append(1 - np.exp(-2 / 8))
                with np.load(folder / record["artifact_path"]) as archive:
                    np.testing.assert_allclose(archive["scores"][:-1], np.mean(expected), atol=1e-7)
                    self.assertTrue(np.isnan(archive["scores"][-1]).all())
        with self.assertRaisesRegex(ValueError, "Different crop selection"):
            run("b11_openzl", *components, "--out", str(self.root / "subset"), "--max-pairs-per-split", "1")
        next((self.root / "dinov2/maps").glob("*.npz")).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            run("b11_openzl", *components, "--out", str(self.root / "corrupt"))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
    def test_block_msdzip_frozen_worker_maps_and_cache(self):
        import torch

        cd = importlib.import_module("facade_change.2026-12-28_cd_all")
        msd = importlib.import_module("facade_change.2026-10-04_msdzip_h0")
        args = msd._model_args(4, 4, 8, 8, 2)
        model = msd._new_model(args, torch.device("cpu"))
        meta = dict(schema_version=1, kind="original_msdzip_h0_frozen", representation="abs",
                    source_sha256=msd.SOURCE_SHA256, source_commit=msd.SOURCE_COMMIT,
                    protocol=msd.BLOCK_PROTOCOL, model_args=args, window_groups=2, seed=7,
                    input_sha256=dict.fromkeys(("parent_run", "parent_summary", "parent_index", "split", "config"), "a"*64),
                    reviewed_split=self.index["split"], buildings=dict(train=["b-train"], val=["b-val"]))
        checkpoint = self.root / "pipeline_full/cd/msdzip-9x9/2026-12-28_msdzip_9x9_h0_abs.pt"
        checkpoint.parent.mkdir(parents=True)
        torch.save(dict(metadata=meta, state_dict=model.state_dict()), checkpoint)
        root = self.root / "cd"
        root.mkdir()
        method = "msdzip_abs"
        folder = root / "methods" / method
        self.targets = self.targets.rename(root / "targets")
        config = root / "configs" / f"2026-12-28-{method}.local.json"
        config.parent.mkdir()
        opt = dict(worker_python=sys.executable)
        cd.msdzip_options(method, opt, self.root, False)
        write_json(config, dict(methods={method: opt}))
        result = benchmark.run(self.args("--methods", method, "--methods-config", str(config), "--out", str(folder)))
        stats = result["msdzip_blocks"][method]
        self.assertEqual(stats["valid_bytes"], 9 * 16 * 15 * 3)
        self.assertEqual(stats["unsupported_pixels"], 9 * 16)
        self.assertEqual(stats["seed"], 7)
        self.assertIsNone(stats["peak_allocated_bytes"])
        self.assertEqual(stats["protocol"], msd.blocks.VERSION)
        self.assertEqual(cd.pair_summary(root, method, 9, False)["msdzip_blocks"][method], stats)
        record = read_json(next((folder / "units").glob("*.json")))
        with np.load(folder / record["artifact_path"]) as arrays:
            support = arrays["support"]
            np.testing.assert_array_equal(np.isfinite(arrays["raw_scores"]), support)
            damaged = dict(scores=np.zeros_like(arrays["scores"]), raw_scores=arrays["raw_scores"])
            with self.assertRaises(ValueError):
                benchmark._validate_arrays(damaged, support, False, {"implementation_version": msd.blocks.VERSION})
        checkpoint.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "веса"):
            cd.pair_summary(root, method, 9, False)

    def test_cd_base_shares_real_views_and_selects_stable_train_and_val_bytes(self):
        from facade_change.augmentations import training_policy
        from facade_change import cd_dino_variants_and_rscd_finetuning as queue

        policy = training_policy([dict(id="light", kind="exposure", gain=1.5),
                                  dict(id="hide", kind="occlusion", rectangle=[.25, .25, .75, .75])])
        pairs = self.root / "pairs"
        queue.prepare_pairs(self.crops, self.targets, pairs, policy)
        msd = queue.msd
        _, run, index, _, _ = msd._parent(pairs)
        cases = index["cases"]
        self.assertEqual([c["variant"] for c in cases], [0, 1, 2] * 3 + [0] * 3)
        self.assertEqual(read_json(pairs / "summary.json")["rscd_pairs"], {"train": 6, "val": 2})
        for case in cases:
            a, b, support = msd._rgb_inputs(pairs, run, None, case, {})
            with np.load(pairs / case["path"]) as sample:
                np.testing.assert_array_equal(a, sample["before"])
                np.testing.assert_array_equal(b, sample["after"])
                self.assertTrue(np.all(sample["target"][~support] == 255))
                if case["split"] == "val":
                    with Image.open(self.crops / case["base_id"] / "source_rgb.png") as original:
                        np.testing.assert_array_equal(b, np.asarray(original))
                elif case["scenario_id"] == "hide":
                    self.assertFalse(support[4:12, 4:12].any())
        by_id = {c["case_id"]: c for c in cases}
        for split, count in (("train", 6), ("val", 2)):
            selected = msd._sampling_plan(pairs, run, cases, cases, split, 10000, 42, {})
            self.assertEqual(len(selected), count)
            for row in selected:
                case = by_id[row["case_id"]]
                with np.load(pairs / case["path"]) as sample:
                    expected = np.flatnonzero(np.repeat(sample["target"].ravel() == 0, 3))
                    np.testing.assert_array_equal(row["target_byte_offsets"], expected)
        plan = msd._sampling_plan(pairs, run, cases, cases, "train", 90, 42, {}, draws=5)
        for row in plan:
            case = by_id[row["case_id"]]
            with np.load(pairs / case["path"]) as sample:
                residual = msd.residual_bytes(sample["before"], sample["after"], "abs")
                seen = set()
                for epoch in range(1, 6):
                    _, values, positions = msd._samples(pairs, run, cases, cases, [row], "abs", 32, {},
                                                        "blocks9", seed=42, epoch=epoch, draws=5)
                    self.assertTrue((sample["target"].ravel()[positions // 3] == 0).all())
                    np.testing.assert_array_equal(values, residual.ravel()[positions])
                    self.assertTrue(seen.isdisjoint(positions))
                    seen.update(positions)

    def test_msdzip_uses_configured_worker_and_current_evaluation_split(self):
        methods = ["msdzip_abs", "msdzip_mod256"]
        config = self.root / "methods.json"
        worker_python = str(Path(sys.executable).resolve())
        options = {method: dict(checkpoint_path=str(self.root / (method + ".pt")),
                               worker_python=worker_python, worker_timeout=123,
                               dataset_fingerprint={"old_dataset": "old_hash"}) for method in methods}
        write_json(config, {"methods": options})
        activations, calls = {}, []
        rgb = benchmark.make_scorer("rgb_diff")

        class Pool:
            stderr_path = None

            def __init__(self, **kwargs):
                pass

            def activate(self, method, settings):
                activations[method] = settings.copy()
                return dict(method=method, output_kind="score", implementation_version="test-worker")

            def score(self, method, settings, reference, source, support):
                calls.append(method)
                return dict(scores=rgb(reference, source, support), metadata=self.activate(method, settings))

            def release(self):
                pass

        with patch.object(benchmark, "RemotePool", Pool), \
                patch.object(benchmark, "make_scorer", side_effect=AssertionError("MSDZip loaded in parent")):
            result = benchmark.run(self.args("--methods", *methods, "--methods-config", str(config)))
        self.assertEqual(result["computed_maps"], 18)
        for method in methods:
            self.assertEqual(calls.count(method), 9)
            settings = activations[method]
            self.assertEqual(settings["evaluation_split"], self.index["split"])
            self.assertNotIn("dataset_fingerprint", settings)
            for key in ("checkpoint_path", "worker_python", "worker_timeout"):
                self.assertEqual(settings[key], options[method][key])
            identity = read_json(self.root / "run/method_contracts" / (method + ".json"))
            self.assertEqual(identity["worker_python"], worker_python)

    def test_msdzip_without_worker_keeps_local_execution(self):
        config = self.root / "methods.json"
        checkpoint = str(self.root / "abs.pt")
        write_json(config, {"methods": {"msdzip_abs": {"checkpoint_path": checkpoint}}})
        rgb = benchmark.make_scorer("rgb_diff")
        with patch.object(benchmark, "make_scorer", return_value=rgb) as make:
            result = benchmark.run(self.args("--methods", "msdzip_abs", "--methods-config", str(config)))
        self.assertEqual(result["computed_maps"], 9)
        self.assertEqual(make.call_args.args, ("msdzip_abs",))
        self.assertEqual(make.call_args.kwargs["checkpoint_path"], checkpoint)
        self.assertEqual(make.call_args.kwargs["evaluation_split"], self.index["split"])
        self.assertNotIn("worker_python", make.call_args.kwargs)

    def test_checkpoint_exposure_is_reported_without_changing_inputs_maps_or_metrics(self):
        methods = ["msdzip_abs", "semantic_dino"]
        config = self.root / "methods.json"
        head, backbone = self.root / "head.pth", self.root / "backbone.pth"
        head.write_bytes(b"copied semantic head")
        backbone.write_bytes(b"copied semantic backbone")
        semantic_options = dict(training_run=str(self.root / "semantic-training"),
                                source_root=str(self.root / "semantic-source"),
                                backbone_checkpoint=str(backbone), head_checkpoint=str(head))
        write_json(config, {"methods": {"msdzip_abs": {
            "checkpoint_path": str(self.root / "abs.pt"), "worker_python": sys.executable},
            "semantic_dino": semantic_options}})
        semantic_files = dict(training_run=str(self.root / "semantic-training"),
                              head_checkpoint=dict(path=str(head), sha256=sha256(head)),
                              backbone_provenance=dict(checkpoint=dict(path=str(backbone), sha256=sha256(backbone))))
        audits = {
            "msdzip_abs": {"evaluation_split_audit": {
                "known_checkpoint_holdout_overlap": True, "exploratory_splits": ["test"],
                "checkpoint_overlap_by_current_split": {"train": {"test": ["b-test"]}},
                "warnings": ["MSDZip checkpoint TRAIN overlaps current TEST"]}},
            "semantic_dino": {"checkpoint_origin_audit": {
                "known_checkpoint_train_holdout_overlap": True,
                "train_overlap_by_current_split": {"train": [], "val": [{"building_id": "b-val"}], "test": []},
                "warnings": ["Semantic checkpoint TRAIN overlaps current VAL"]}},
        }
        rgb = benchmark.make_scorer("rgb_diff")
        calls = {False: [], True: []}
        semantic_settings = []
        audited = False

        def semantic_adapter_options(*, training_run, source_root, backbone_checkpoint,
                                     head_checkpoint, device):
            semantic_settings.append(dict(training_run=training_run, source_root=source_root,
                                          backbone_checkpoint=backbone_checkpoint, head_checkpoint=head_checkpoint))

        class Scorer:
            def __init__(self, method, options, pool):
                self.method = method
                self.metadata = dict(method=method, output_kind="score", implementation_version="exposure-test")
                if method == "semantic_dino":
                    semantic_adapter_options(**options)
                    self.metadata.update(semantic_files)
                if audited:
                    self.metadata.update(audits[method])

            def activate(self):
                return self.metadata

            def __call__(self, reference, source, support):
                calls[audited].append((self.method, reference.copy(), source.copy(), support.copy()))
                return rgb(reference, source, support)

            def close(self):
                pass

        with patch.object(benchmark, "RemoteScorer", Scorer):
            benchmark.run(self.args("--methods", *methods, "--methods-config", str(config)))
            audited = True
            result = benchmark.run(self.args("--methods", *methods, "--methods-config", str(config),
                                             "--out", str(self.root / "audited")))
        self.assertEqual(result["computed_maps"], 18)
        self.assertEqual(semantic_settings, [semantic_options, semantic_options])
        summary = read_json(self.root / "audited/summary.json")
        for method, part in (("msdzip_abs", "test"), ("semantic_dino", "val")):
            exposure = summary["checkpoint_exposure"][method]
            self.assertTrue(exposure["known_holdout_overlap"])
            self.assertEqual(exposure["exploratory_splits"], [part])
            for key, value in audits[method].items():
                self.assertEqual(exposure[key], value)
                self.assertEqual(read_json(self.root / "audited/method_contracts" / (method + ".json"))[key], value)
        with (self.root / "audited/events.jsonl").open() as stream:
            events = [json.loads(line) for line in stream]
        self.assertEqual({row["method"] for row in events if row["event_type"] == "checkpoint_exposure"}, set(methods))
        gallery = (self.root / "audited/gallery.html").read_text()
        self.assertIn("msdzip_abs: TEST results are exploratory", gallery)
        self.assertIn("semantic_dino: VAL results are exploratory", gallery)
        pinned = read_json(self.root / "audited/verified_inputs.json")
        for path in (head, backbone):
            self.assertEqual(pinned[str(path)], sha256(path))
        self.assertEqual(len(calls[False]), len(calls[True]))
        for before, after in zip(calls[False], calls[True]):
            self.assertEqual(before[0], after[0])
            for original, current in zip(before[1:], after[1:]):
                np.testing.assert_array_equal(original, current)
        for filename in ("selection.json", "threshold_selection.json", "metrics.json"):
            self.assertEqual(read_json(self.root / "run" / filename), read_json(self.root / "audited" / filename))
        for path in (self.root / "run/maps").glob("*.npz"):
            with np.load(path) as before, np.load(self.root / "audited/maps" / path.name) as after:
                np.testing.assert_array_equal(before["scores"], after["scores"])

    def test_train_and_test_labels_do_not_change_export_thresholds(self):
        benchmark.run(self.args())
        before = read_json(self.root / "run/threshold_selection.json")
        for event in self.events:
            if event["split"] == "val":
                continue
            path = self.targets / event["target_path"]
            with np.load(path) as arrays:
                layers = arrays["class_targets"].copy()
            known = np.all(layers != 255, axis=0)
            layers[:, known] = 1 - layers[:, known]
            target = np.full((16, 16), 255, np.uint8)
            target[np.all(layers == 0, axis=0)] = 0
            target[np.any(layers == 1, axis=0)] = 1
            np.savez_compressed(path, target=target, class_targets=layers, category_ids=np.array([4, 9]))
            event["target_sha256"] = sha256(path)
        self.save_targets()
        benchmark.run(self.args("--out", str(self.root / "changed-test")))
        self.assertEqual(before, read_json(self.root / "changed-test/threshold_selection.json"))

    def test_cd_all_reads_previous_pairs_and_refuses_changed_inputs(self):
        cd = importlib.import_module("facade_change.2026-12-28_cd_all")
        root = self.root / "cd"
        (root / "configs").mkdir(parents=True)
        self.targets = self.targets.rename(root / "targets")
        for i, method in enumerate(("rgb_diff", "ssim"), start=1):
            settings = root / "configs" / f"2026-12-28-{method}.local.json"
            write_json(settings, dict(methods={method: {}}))
            benchmark.run(self.args("--methods", method, "--methods-config", str(settings),
                                    "--out", str(root / "methods" / method)))
            with patch.object(benchmark, "make_scorer", side_effect=AssertionError("unexpected inference")):
                stages, results = cd.previous_results(root, len(self.rows), False)
            self.assertEqual(len(stages), i)
            self.assertEqual(len(results), 3 * i)
            self.assertEqual(len({(r["method"], r["split"]) for r in results}), len(results))
        write_json(settings, dict(methods={}))
        with self.assertRaisesRegex(ValueError, "Другой набор"):
            cd.previous_results(root, len(self.rows), False)

    def test_bad_targets_and_leakage_fail_before_model(self):
        self.target_index["crop_index_sha256"] = "wrong"
        self.save_targets()
        with patch.object(benchmark, "make_scorer", side_effect=AssertionError("Model started")):
            with self.assertRaisesRegex(ValueError, "different crop snapshot"):
                benchmark.run(self.args())
        self.target_index["crop_index_sha256"] = sha256(self.crops / "index.json")
        self.save_targets()
        self.rows[3]["source_image_sha256"]["reference"] = self.rows[0]["source_image_sha256"]["reference"]
        self.save_crops()
        with patch.object(benchmark, "make_scorer", side_effect=AssertionError("Model started")):
            with self.assertRaisesRegex(ValueError, "leaks between"):
                benchmark.run(self.args())

    def test_missing_targets_and_invalid_geometry_fail_before_model(self):
        removed = self.events.pop()
        self.save_targets()
        with self.assertRaisesRegex(ValueError, "cover every"):
            benchmark.run(self.args())
        self.events.append(removed)
        self.save_targets()
        row = self.rows[0]
        path = self.crops / row["path"] / "geometric_overlap.png"
        Image.fromarray(np.full((16, 16), 255, np.uint8)).save(path)
        row["artifact_sha256"]["geometric_overlap.png"] = sha256(path)
        write_json(self.crops / row["path"] / "crop.json", row)
        self.save_crops()
        self.target_index["crop_index_sha256"] = sha256(self.crops / "index.json")
        self.save_targets()
        with patch.object(benchmark, "make_scorer", side_effect=AssertionError("Model started")):
            with self.assertRaisesRegex(ValueError, "geometry, alpha"):
                benchmark.run(self.args())

    def test_resume_reuses_maps_and_reproduces_metrics(self):
        store = importlib.import_module("facade_change.2026-10-14_temporal_experiment").RunStore
        original_save = store.save_unit
        calls = []

        def interrupt(instance, record, arrays):
            result = original_save(instance, record, arrays)
            calls.append(record["unit_id"])
            if len(calls) == 4:
                raise KeyboardInterrupt
            return result

        with patch.object(store, "save_unit", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                benchmark.run(self.args())
        result = benchmark.run(self.args("--resume"))
        self.assertEqual(result["computed_maps"], 5)
        benchmark.run(self.args("--out", str(self.root / "fresh")))
        self.assertEqual(read_json(self.root / "run/metrics.json"), read_json(self.root / "fresh/metrics.json"))
        with self.assertRaisesRegex(ValueError, "completed outputs"):
            benchmark.run(self.args("--resume"))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_anomalydino_train_missing_reference_is_not_a_stable_prediction(self):
        import torch
        api = importlib.import_module("facade_change.methods.2026-12-29_anomaly")
        cd = importlib.import_module("facade_change.2026-12-28_cd_all")
        diagnostics = importlib.import_module("facade_change.2026-12-29_cd_diagnostics")
        self.target_index["contract"]["coco_background"] = True
        self.save_targets()
        bank = self.root / "2026-12-30-bank.pt"
        bank.write_bytes(b"fixture")
        model = object.__new__(api.AnomalyDINO)
        model.method, model.device = "anomalydino_train", "cpu"
        model.metadata = dict(method=model.method, output_kind="score", settings={},
                              head_checkpoint=dict(path=str(bank), sha256=sha256(bank)))
        model.origins = [
            dict(building="b-train", image="own", year=2011),
            dict(building="other", image=self.rows[1]["source_image_sha256"]["source"], year=2012),
            dict(building="other", image="same-year", year=2020),
            dict(building="other", image="future", year=2021),
            dict(building="other", image="undated", year=None),
        ]
        model.bank = torch.tensor([[[0., 1.]], [[1., 0.]], [[0., 1.]], [[0., 1.]], [[0., 1.]]])
        model._features = lambda key, rgb: torch.tensor([[0., 1.]]) if rgb[0, 0, 0] > 80 else torch.tensor([[1., 0.]])
        config = self.root / "configs" / f"2026-12-28-{model.method}.local.json"
        config.parent.mkdir()
        write_json(config, dict(methods={model.method: dict(checkpoint_path="unused", head_checkpoint=str(bank),
                                                          head_sha256=sha256(bank))}))
        out = self.root / "methods" / model.method
        args = self.args("--methods", model.method, "--methods-config", str(config), "--out", str(out),
                         "--device", "cpu", "--splits", "train", "val")
        score = model.score_aligned

        def interrupt(reference, source, support, context):
            if context["building_id"] == "b-train":
                raise ValueError("bad bank")
            return score(reference, source, support, context)

        with benchmark.gate.policy(), patch.object(benchmark, "aligned_scorer", return_value=model), \
                patch.object(api, "complete_patches", return_value=np.ones((1, 1), bool)):
            # A different ValueError must still interrupt the run, including after calibration.
            with patch.object(model, "score_aligned", side_effect=interrupt):
                with self.assertRaisesRegex(ValueError, "bad bank"):
                    benchmark.run(args)
            args.resume = True
            result = benchmark.run(args)
            with patch.object(cd.extensions, "verify"):
                cd.pair_summary(self.root, model.method, 6, False, crops=self.crops)
            benchmark.run(self.args("--splits", "train", "val", "--out", str(out.parent / "rgb_diff")))
            stages = {name: dict(folder="methods/" + name, status="completed") for name in (model.method, "rgb_diff")}
            write_json(self.root / "2026-12-28-status.json", dict(stages=stages))
            details, _, _, _, excluded = diagnostics.analyze(self.root, self.targets, ("train", "val"))
            self.assertEqual((len(details), excluded), (10, 1))
            self.assertEqual(sum(r["split"] == "val" for r in details), 6)
        self.assertEqual(result["selected_pair_count"], 6)
        self.assertEqual(result["case_method_evaluations"], 5)
        self.assertEqual(result["computed_maps"], 2)
        self.assertEqual(result["threshold_split"], "clean VAL")
        with (out / "cases.csv").open() as stream:
            scored = {row["dataset_crop_id"]: row for row in csv.DictReader(stream)}
        self.assertEqual(set(scored), {r["dataset_crop_id"] for r in self.rows[:6] if r != self.rows[1]})
        with np.load(out / scored[self.rows[0]["dataset_crop_id"]]["score_path"]) as saved:
            np.testing.assert_array_equal(saved["neighbor_crop"], 1)
            np.testing.assert_allclose(saved["scores"][:-1], .5)
        with (out / "2026-12-30-unavailable.csv").open() as stream:
            missing = list(csv.DictReader(stream))
        self.assertEqual([r["dataset_crop_id"] for r in missing], [self.rows[1]["dataset_crop_id"]])
        self.assertEqual(missing[0]["split"], "train")
        self.assertEqual(missing[0]["reason"], "no_eligible_train_reference")

    def test_anomaly_bank_and_dinomaly_fit_survive_only_reviewed_inference_changes(self):
        source = "methods/2026-12-29_anomaly.py"
        hashes = benchmark.recovery.reviewed()[source]
        for method in ("anomalydino_train", "dinomaly2_b"):
            live = dict(method=method, model_code=sha256(benchmark.recovery.PACKAGE / source),
                        fit_code="training", crops="sample", settings={"seed": 42})
            for version in ("de0afdd", "2de5560", "2c4b245"):
                old = dict(live, model_code=hashes[version])
                self.assertTrue(benchmark.extensions.same_fit(old, live))
                for change in (dict(model_code="unknown"), dict(fit_code="modified"),
                               dict(crops="other"), dict(settings={"seed": 43})):
                    self.assertFalse(benchmark.extensions.same_fit(old, dict(live, **change)))

    def test_cd_full_resumes_legacy_pair_keys_across_two_interruptions(self):
        store = importlib.import_module("facade_change.2026-10-14_temporal_experiment").RunStore
        save, bind = store.save_unit, benchmark.recovery.bind
        legacy = benchmark.recovery.reviewed()
        keys = []

        def old_version(instance, live, *, enabled):
            self.assertTrue(enabled)
            for path in ("crop_benchmark.py", "methods/2026-12-29_anomaly.py"):
                live["sources"]["facade_change/" + path] = legacy[path]["de0afdd"]
                live["inputs"][str(benchmark.recovery.PACKAGE / path)] = legacy[path]["de0afdd"]
            return bind(instance, live, enabled=enabled)

        def interrupt(instance, record, arrays):
            result = save(instance, record, arrays)
            keys.append(record["unit_id"])
            if len(keys) in (2, 4):
                raise KeyboardInterrupt
            return result

        with benchmark.gate.policy(), patch.object(store, "save_unit", interrupt):
            args = self.args("--splits", "train", "val")
            with patch.object(benchmark.recovery, "bind", old_version), self.assertRaises(KeyboardInterrupt):
                benchmark.run(args)
            args.resume = True
            with self.assertRaises(KeyboardInterrupt):
                benchmark.run(args)
            result = benchmark.run(args)
        self.assertEqual(len(keys), 6)
        self.assertEqual(len(set(keys)), 6)
        self.assertEqual(result["computed_maps"], 2)
        self.assertIn("resumed_contract_sha256", read_json(self.root / "run/run.json"))

    def test_export_requires_val_and_calibrates_before_test_without_train(self):
        with self.assertRaisesRegex(ValueError, "including val"):
            benchmark.run(self.args("--splits", "train", "test"))
        with patch.object(benchmark.Calibration, "add", autospec=True, side_effect=benchmark.Calibration.add) as add:
            result = benchmark.run(self.args("--splits", "test", "val"))
        self.assertEqual(result["threshold_split"], "clean VAL")
        self.assertEqual([call.args[1]["split"] for call in add.call_args_list], ["val"] * 3)
        data = benchmark.ExportCrops(self.crops, self.targets, ["train", "val", "test"], 1)
        self.assertEqual(len(data.cases), 3)
        self.assertFalse(data.selection["complete_requested_splits"])
        self.assertEqual(data.selection["selected_by_split"], dict(train=1, val=1, test=1))


if __name__ == "__main__":
    unittest.main()
