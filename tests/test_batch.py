import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from facade_change.alignment import MatcherUnavailable, Matches, SIFTMatcher
from facade_change.batch import comparison_counts, run_batch
from facade_change.cli import main
from facade_change.data import build_manifest
from facade_change.demo import make_fixture
from facade_change.geometry import transform_points
from facade_change.io import read_json, sha256, write_json
from facade_change.pipeline import run_pair
from facade_change.preparation import prepare_dataset


@unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV required for integration")
class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        fixture = make_fixture(self.root / "fixture")
        build_manifest(fixture / "paths.json", self.root / "manifest", fixture / "reviewed.csv")
        prepare_dataset(self.root / "manifest/manifest.json", self.root / "prepared")
        self.manifest = self.root / "prepared/manifest.json"

    def tearDown(self):
        self.temp.cleanup()

    def test_batch_to_native_crops_and_controls_without_unnecessary_loftr(self):
        out = self.root / "batch"
        with patch("facade_change.pipeline.LoFTRMatcher", side_effect=AssertionError("Unnecessary LoFTR")) as loader:
            summary = run_batch(self.manifest, out, methods=["sift", "cascade"], crops=True, controls=1)
        loader.assert_not_called()
        self.assertEqual(summary["passed_routing_gate"], 2)
        self.assertEqual(summary["derivative_failures"], 0)
        derivatives = read_json(out / "derivatives.json")["0-1"]
        self.assertGreater(derivatives["crop_summary"]["crop_count"], 0)
        self.assertEqual(derivatives["control_summary"]["example_count"], 6)
        self.assertTrue((out / "comparison.html").is_file())
        for path, digest in read_json(out / "run.json")["artifact_sha256"].items():
            self.assertEqual(sha256(out / path), digest)

    def test_cascade_preserves_failed_attempt_and_recovers_known_geometry(self):
        class FailedMatcher:
            def match(self, *args):
                raise ValueError("Fixture has no first-stage matches")
        # Routing seam only; pretrained LoFTR is checked separately with actual weights.
        result = run_pair(self.manifest, 0, 1, self.root / "fallback", method="cascade",
                          matchers={"sift": FailedMatcher(), "loftr": SIFTMatcher()})
        self.assertEqual(result["selected_method"], "loftr")
        self.assertEqual([a["status"] for a in result["attempts"]], ["failed", "completed"])
        geometry = read_json(self.root / "fallback/geometry.json")
        probes = np.array([[80., 40.], [400., 340.]])
        np.testing.assert_allclose(transform_points(probes, geometry["source_to_reference"]),
                                   probes + [64, 0], atol=.5)

    def test_failed_method_does_not_remove_successful_comparison_or_denominator(self):
        out = self.root / "partial"
        with patch("facade_change.pipeline.LoFTRMatcher", side_effect=RuntimeError("Unavailable checkpoint")) as loader:
            summary = run_batch(self.manifest, out, methods=["sift", "loftr"])
        loader.assert_called_once()
        self.assertEqual(summary["attempted_runs"], 2)
        self.assertEqual(summary["failed_runs"], 1)
        self.assertEqual(summary["passed_routing_gate"], 1)
        rows = read_json(out / "results.json")
        self.assertEqual([(row["method"], row["status"]) for row in rows], [("sift", "passed"), ("loftr", "failed")])
        self.assertEqual([row["path"] for row in rows], ["sift/pair-0-1", "loftr/pair-0-1"])
        self.assertTrue(all((out / row["path"] / "run.json").is_file() for row in rows))
        self.assertEqual(summary["sift_loftr_comparison"], {"passed_both": 0, "sift_only": 1,
                         "loftr_only": 0, "passed_neither": 0, "not_fully_attempted": 0})
        self.assertEqual(read_json(out / "run.json")["status"], "completed_with_issues")
        self.assertIn("Unavailable checkpoint", (out / "comparison.html").read_text())

    def test_interruption_preserves_summary_without_counting_pending_method_as_neither(self):
        out = self.root / "interrupted"
        with patch("facade_change.pipeline.LoFTRMatcher", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                run_batch(self.manifest, out, methods=["sift", "loftr"])
        summary = read_json(out / "summary.json")
        self.assertEqual(summary["eligible_pairs"], 1)
        self.assertEqual(summary["attempted_runs"], 1)
        self.assertEqual(summary["sift_loftr_comparison"], {"passed_both": 0, "sift_only": 0,
                         "loftr_only": 0, "passed_neither": 0, "not_fully_attempted": 1})
        self.assertEqual(summary["method_counts"]["sift"]["passed_fraction_of_eligible"], 1.)
        self.assertEqual(summary["method_counts"]["loftr"]["not_attempted"], 1)
        self.assertEqual(read_json(out / "run.json")["status"], "interrupted")
        self.assertEqual(read_json(out / "loftr/pair-0-1/run.json")["status"], "interrupted")
        self.assertEqual(len(read_json(out / "results.json")), 1)
        self.assertTrue((out / "sift/pair-0-1/geometry.json").is_file())
        self.assertIn("not fully attempted 1", (out / "summary.txt").read_text(encoding="utf-8"))
        self.assertIn("Not run", (out / "comparison.html").read_text(encoding="utf-8"))

    def test_empty_requested_crops_are_reported_as_issue(self):
        with patch("facade_change.derived.build_crops", return_value={"crop_count": 0}):
            summary = run_batch(self.manifest, self.root / "empty", methods=["sift"], crops=True)
        self.assertEqual(summary["derivative_failures"], 1)
        self.assertEqual(read_json(self.root / "empty/run.json")["status"], "completed_with_issues")


class AlignAllTests(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module("facade_change.2026-12-27_align_all")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "comparison"
        fixture = make_fixture(self.root / "fixture")
        self.args = ["workflow", "prepare", "align-all", "--input-dir", str(self.root),
                     "--device", "cuda:1", "--out", str(self.out)]
        for split in ("train", "val", "test"):
            (self.root / split).mkdir()
        self.catalog = self.root / "2026-12-27-selection.csv"
        with self.catalog.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow("split building_id view_id year image_id filename sha256".split())
            for i, path in enumerate(sorted((fixture / "images").glob("*.png"))):
                photo = path.rename(self.root / "train" / path.name)
                writer.writerow(["val", "building", "wall", 2010 + i, i, photo.name, sha256(photo)])

    def test_current_folders_preserve_original_split_and_reject_leakage_or_substitution(self):
        data = self.module.folder_manifest(self.root, None, "adjacent")
        self.assertEqual(data["preparation"]["moved_buildings"], {"building": ["val", "train"]})
        self.assertEqual(data["pairs"][0]["split"], "train")
        self.assertFalse(data["preparation"]["evaluation_ready"])
        photo = next((self.root / "train").iterdir())
        moved = photo.rename(self.root / "val" / photo.name)
        with self.assertRaisesRegex(ValueError, "Split leakage"):
            self.module.folder_manifest(self.root, None, "adjacent")
        moved.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.module.folder_manifest(self.root, None, "adjacent")

    def test_cuda_required_before_any_alignment(self):
        with patch("torch.cuda.is_available", return_value=False), patch.object(self.module, "run_batch") as run:
            self.assertEqual(main(self.args), 1)
            run.assert_not_called()
        self.assertFalse(self.out.exists())
        with self.assertRaises(SystemExit):
            main([*self.args[:-4], "--device", "cpu"])

    def test_prepared_comparison_only_computes_missing_methods_and_retains_review(self):
        from facade_change.alignment_session import load_session
        from facade_change.geoscd import GEOSCD_COMMIT, run_geoscd
        from facade_change.preparation import prepare_dataset

        cache = importlib.import_module("facade_change.2026-12-28_alignment_cache")
        rows = self.module.folder_manifest(self.root, self.catalog, "first-anchor")["images"]
        source = self.root / "2026-12-28-inventory.json"
        prepared = self.root / "prepared"
        write_json(source, dict(images=rows))
        options = dict(split_mode="reviewed", balance_unit="buildings", split_policy="facades-v4")
        prepare_dataset(source, prepared, **options)
        ckpt = self.root / "dummy.pt"
        ckpt.write_bytes(b"synthetic only")
        dense = self.module.DENSE
        weights = {"sift": None, "loftr": "one", "superpoint_lightglue": ["sp", "lg"], dense: sha256(ckpt)}
        models = (ckpt, self.catalog, ckpt)
        calls = []

        def matcher(name, device, *_):
            calls.append(name)
            pts = np.mgrid[20:440:56, 20:370:56].reshape(2, -1).T.astype(float)
            metadata = dict(id=name, forward_device=device, checkpoint_sha256=weights["loftr"],
                            detector={"sha256": "sp"}, matcher={"sha256": "lg"})
            return SimpleNamespace(match=lambda *args: Matches(pts, pts + [64., 0.], metadata))

        def project(*_):
            calls.append(dense)
            yy, xx = np.mgrid[:518, :518]
            grid = np.stack((xx, yy), axis=-1).astype(np.float32)
            return dict(reference_to_source=grid, source_to_reference=grid,
                        reference_projected_z=np.ones((518, 518)), source_projected_z=np.ones((518, 518)),
                        reference_occlusion=np.zeros((518, 518), bool), source_occlusion=np.zeros((518, 518), bool),
                        forward_device="cuda:1")

        def dense_rows(args, manifest, out, pairs, vggt, *, partial=False):
            run_geoscd(manifest, out / "dense", self.root, vggt, device=args.device,
                       pairs=[p["pair_id"].replace("-", ":") for p in pairs], limit=0, _backend=project)
            return [dict(row, path="dense/" + row["path"]) for row in read_json(out / "dense/results.json")]

        args = [*self.args[:3], "--prepared", str(prepared), "--device", "cuda:1", "--out", str(self.out)]
        current = self.out / "current"
        with patch.object(cache, "_weights", return_value=(models, weights)), \
                patch.object(self.module, "check_cuda", return_value={}) as cuda, \
                patch("facade_change.pipeline._matcher", side_effect=matcher), \
                patch("facade_change.geoscd.source_provenance", return_value={"commit": GEOSCD_COMMIT}), \
                patch.object(self.module, "dense_rows", side_effect=dense_rows):
            self.assertEqual(main([*args, "--plan-only"]), 0)
            cuda.assert_not_called()
            self.assertFalse(self.out.exists())
            self.assertEqual(main(args), 0)
            self.assertCountEqual(calls, list(weights))
            first = current.resolve()
            calls.clear()
            self.assertEqual(main(args), 0)
            self.assertEqual(current.resolve(), first)
            self.assertEqual(calls, [])
            decision = dict(selected=dense, excluded=False, usable=["sift"], rejected=["loftr"], note="checked")
            export = self.root / "2026-12-28-decisions.json"
            write_json(export, dict(schema=self.module.review.SCHEMA, key=read_json(current / "summary.json")["review_key"],
                                    decisions={"0-1": decision}))
            select = [*args[:3], "--from-run", str(current), "--review-file", str(export)]
            self.assertEqual(main(select), 0)
            self.assertEqual(main(select), 0)
            self.assertEqual(load_session(self.out / "selected").selected["0-1"]["method"], "geoscd")
            (self.root / "alignment").symlink_to(self.out, target_is_directory=True)
            crop_args = ["workflow", "prepare", "crop-histories", "--pipeline", str(self.root)]
            self.assertEqual(main(crop_args), 0)
            crops = self.root / "crops"
            histories = read_json(crops / "manifest.json")
            self.assertEqual(histories["options"]["stride"], 192)
            self.assertEqual(histories["options"]["tile_size"], 224)
            self.assertEqual(histories["options"]["min_valid_fraction"], .8)
            self.assertEqual(histories["annotation_manifest"], str(prepared / "manifest.json"))
            self.assertEqual(read_json(crops / "summary.json")["pair_method_counts"], {"geoscd": 1})
            self.assertEqual(main(crop_args), 0)
            self.assertEqual(read_json(crops / "summary.json")["reused_frames"], 2)
            self.assertNotEqual(main([*crop_args, "--stride", "112"]), 0)
            self.assertEqual(calls, [])
            combined = self.root / "combined"
            base, small = combined / "pipeline_full", combined / "pipeline_full_tests"
            base.mkdir(parents=True)
            (base / "prepared").symlink_to(prepared, target_is_directory=True)
            (base / "alignment").symlink_to(self.out, target_is_directory=True)
            (small / "alignment").mkdir(parents=True)
            original = small / "alignment/selected"
            original.symlink_to((self.out / "selected").resolve(), target_is_directory=True)
            reviewed = combined / "2026-12-28-review.json"
            payload = read_json(export)
            payload["decisions"]["0-1"]["selected"] = "superpoint_lightglue"
            write_json(reviewed, payload)
            (self.out / "selected").unlink()
            prepare_all = ["workflow", "prepare", "crops-all", "--root", str(combined)]
            self.assertEqual(main(prepare_all), 0)
            self.assertEqual(load_session(original).selected["0-1"]["method"], "geoscd")
            self.assertEqual(load_session(small / "alignment/selected-from-full").selected["0-1"]["method"],
                             "superpoint_lightglue")
            reports = [sha256(folder / "crops/run.json") for folder in (small, base)]
            self.assertEqual(main(prepare_all), 0)
            plan = ["workflow", "benchmark", "cd-all", "--root", str(combined), "--plan-only"]
            self.assertEqual(main(plan), 0)
            self.assertFalse((small / "cd").exists())
            self.assertEqual(reports, [sha256(folder / "crops/run.json") for folder in (small, base)])
            self.assertEqual(main(select), 0)
            self.assertNotEqual(main(plan), 0)
            self.assertEqual(calls, [])
            full = self.root / "pipeline_full/alignment"
            self.assertEqual(main([*args[:-1], str(full), "--reuse-session", str(self.out / "selected")]), 0)
            self.assertEqual(calls, [])
            pilot_choice, = (full / "current").glob("*-carried-review.json")
            self.assertEqual(read_json(pilot_choice)["decisions"]["0-1"], decision)
            preview, = first.glob("previews/*-0-1-sift-overlay.jpg")
            self.assertTrue(preview.samefile(full / "current/previews" / preview.name))
            weights["loftr"] = "two"
            self.assertEqual(main(args), 0)
            self.assertEqual(calls, ["loftr"])
            self.assertTrue((first / "dense/geoscd/pair-0-1/source_rgb.png").samefile(
                current / "reused/geoscd_geometry/pair-0-1/source_rgb.png"))
            carried, = current.glob("*-carried-review.json")
            self.assertEqual(read_json(carried)["decisions"]["0-1"], dict(decision, rejected=[]))
            self.assertEqual(main([*select[:-1], str(carried)]), 0)
            self.assertEqual(load_session(self.out / "selected").selected["0-1"]["method"], "geoscd")
            calls.clear()
            old_path = Path(rows[1]["image_path"])
            new_path = old_path.rename(self.root / "renamed.png")
            rows[1].update(image_id=99, file_name=new_path.name, image_path=str(new_path))
            write_json(source, dict(images=rows))
            more = self.root / "updated"
            prepare_dataset(source, more, previous_split=prepared / "split.json", **options)
            args[4] = str(more)
            self.assertEqual(main(args), 0)
            self.assertEqual(calls, [])
            carried, = current.glob("*-carried-review.json")
            self.assertEqual(read_json(carried)["decisions"]["0-99"]["selected"], dense)
            third = self.root / "2026-12-28-new.png"
            with Image.open(new_path) as image:
                Image.fromarray(np.roll(np.asarray(image), 3, axis=1)).save(third)
            rows.append(dict(rows[1], image_id=100, file_name=third.name, image_path=str(third),
                             year=2025, sha256=sha256(third)))
            write_json(source, dict(images=rows))
            expanded = self.root / "expanded"
            prepare_dataset(source, expanded, previous_split=more / "split.json", **options)
            args[4] = str(expanded)
            self.assertEqual(main(args), 0)
            self.assertCountEqual(calls, list(weights))
            calls.clear()
            carried, = current.glob("*-carried-review.json")
            self.assertEqual(read_json(carried)["decisions"]["0-99"]["selected"], dense)
            self.assertIsNone(read_json(carried)["decisions"]["0-100"]["selected"])
            self.assertEqual(main([*select[:-1], str(carried)]), 0)
            session = load_session(self.out / "selected")
            self.assertEqual(session.selected["0-99"]["method"], "geoscd")
            self.assertEqual(read_json(session.path / "summary.json")["pending"], 1)
            active = current.resolve()
            new_path.write_bytes(b"substitution")
            self.assertEqual(main(args), 1)
            self.assertEqual(current.resolve(), active)
            self.assertEqual(calls, [])

    def test_complementary_gates_and_dense_candidates_are_separate(self):
        review = self.module.review
        dense, sp = review.DENSE, "superpoint_lightglue"
        options = {"0-1": {"sift": {}, "loftr": {}, sp: {}}, "0-2": {sp: {}, dense: {}},
                   "0-3": {dense: {}}, "0-4": {"loftr": {}}, "0-5": {}}
        result = review.overlap(options)
        self.assertEqual(result["automatic_pairs"], 3)
        self.assertEqual(result["dense_only"], ["0-3"])
        self.assertEqual(result["no_candidate"], ["0-5"])
        alternatives = result["alternatives"]
        self.assertEqual(alternatives["loftr"]["covered_by"][sp], ["0-2"])
        self.assertEqual(alternatives["loftr"]["covered_by"][dense], ["0-2", "0-3"])
        self.assertEqual(alternatives[sp]["covered_by"]["loftr"], ["0-4"])
        tables = list(review.overlap_tables(dict(eligible_pairs=5, method_overlap=result)))
        self.assertEqual(tables[-1][2], [["0-2", "SP+LightGlue", "Review"],
                                         ["0-3", "-", "Review"], ["0-5", "-", "-"]])
        options["0-3"]["sift"] = {"warnings": ["inliers=12 below 30"]}
        result = review.overlap(options)
        self.assertEqual(result["dense_only"], [])
        self.assertEqual(result["automatic_pairs"], 3)
        self.assertIn("0-3", result["alternatives"]["sift"]["missed"])

    def test_suggestion_uses_structure_then_shared_tiebreaks_without_accepting(self):
        review = self.module.review
        base = dict(common_pixels=1200, directional_chamfer_px=2., edge_f1_3px=.6,
                    gradient_ncc=.5, ssim=.95, rgb_diff=.03, coverage=.92)
        dense = dict(base, directional_chamfer_px=1., edge_f1_3px=.8, gradient_ncc=.4,
                     ssim=.4, rgb_diff=.18, coverage=.6)
        result = review.suggest({"loftr": base, review.DENSE: dense})
        self.assertEqual(result["rank_sums"], {"loftr": 5, review.DENSE: 4})
        self.assertEqual((result["method"], result["reason"]), (review.DENSE, "structure"))
        self.assertEqual(result, review.suggest({review.DENSE: dense, "loftr": base}))
        tied = dict(base, directional_chamfer_px=1., edge_f1_3px=.4)
        for key, value in (("ssim", .98), ("rgb_diff", .02), ("coverage", .95)):
            result = review.suggest({"sift": base, "loftr": dict(tied, **{key: value})})
            self.assertEqual((result["method"], result["reason"]), ("loftr", key))
        result = review.suggest({"sift": base, "loftr": dict(tied, ssim=.950001)})
        self.assertEqual((result["method"], result["reason"]), (None, "tie"))

    def test_suggestion_requires_distinct_candidates_and_comparable_evidence(self):
        suggest = self.module.review.suggest
        full = dict(common_pixels=1200, directional_chamfer_px=1., edge_f1_3px=.8, gradient_ncc=.7)
        partial = dict(full, directional_chamfer_px=None, edge_f1_3px=.6, gradient_ncc=.5)
        self.assertEqual(suggest({})["reason"], "no_candidate")
        self.assertEqual(suggest({"geoscd_geometry": full}),
                         dict(method=None, reason="only_option", only_option="geoscd_geometry"))
        result = suggest({"loftr": full, "sift": partial})
        self.assertEqual(result["metrics"], ["edge_f1_3px", "gradient_ncc"])
        self.assertEqual(result["rank_sums"], {"loftr": 2, "sift": 4})
        for other, reason in [(dict(partial, gradient_ncc=None), "insufficient_structure"),
                              (dict(partial, common_pixels=0), "no_support")]:
            result = suggest({"loftr": full, "sift": other})
            self.assertEqual((result["method"], result["reason"]), (None, reason))

    def test_manual_choices_must_match_the_exact_available_outputs(self):
        review = self.module.review
        catalog = dict(key="a", options={"1-2": {"sift": {}, review.DENSE: {}}})
        choice = dict(selected=review.DENSE, excluded=False, rejected=["sift"], note="edges line up")
        payload = dict(key="a", schema=review.SCHEMA, decisions={"1-2": choice})
        self.assertEqual(review.validate_review(catalog, payload)["1-2"], choice)
        for invalid in [dict(payload, key="b"), dict(payload, decisions={}),
                        dict(payload, decisions={"1-2": dict(choice, usable=["sift"])}),
                        dict(payload, decisions={"1-2": dict(choice, usable=["loftr"])}),
                        dict(payload, decisions={"1-2": dict(choice, usable=[review.DENSE])}),
                        dict(payload, decisions={"1-2": dict(choice, selected="loftr")}),
                        dict(payload, decisions={"1-2": dict(choice, selected="sift")}),
                        dict(payload, decisions={"1-2": dict(choice, excluded=True)})]:
            with self.assertRaises(ValueError):
                review.validate_review(catalog, invalid)

    def test_setup_stops_before_batch_if_kornia_cannot_load(self):
        with patch.dict(sys.modules, {"kornia": None}), \
                patch.object(self.module, "check_cuda", return_value={}), \
                patch.object(self.module, "run_batch") as batch, \
                patch.object(self.module, "subprocess") as process:
            self.assertEqual(main([*self.args, "--setup-matchers"]), 1)
            batch.assert_not_called()
            process.run.assert_not_called()
        record = read_json(self.out / "run.json")
        self.assertEqual(record["status"], "failed")
        self.assertIn(sys.executable, record["error"])
        self.assertIn("Kornia LoFTR", record["error"])

    def test_setup_stops_before_pair_one_if_lightglue_cannot_load(self):
        with patch.object(self.module, "check_cuda", return_value={}), \
                patch.object(self.module, "matcher_sources"), \
                patch("facade_change.pipeline._matcher", side_effect=[
                    SimpleNamespace(device="cuda:1"), MatcherUnavailable("missing LightGlue")]) as load, \
                patch("facade_change.batch.run_pair") as run:
            self.assertEqual(main([*self.args, "--setup-matchers"]), 1)
            run.assert_not_called()
        self.assertEqual([c.args[:2] for c in load.call_args_list],
                         [("loftr", "cuda:1"), ("superpoint_lightglue", "cuda:1")])
        self.assertIn("missing LightGlue", read_json(self.out / "run.json")["error"])

    def test_reviewed_catalog_accepts_added_photos_but_ignores_removed_files(self):
        data = self.module.folder_manifest(self.root, self.catalog, "first-anchor")
        additions = []
        for i in range(2, 7):
            path = self.root / "train" / f"photo-{i}.png"
            Image.new("RGB", (120, 80), (i, 80, 90)).save(path)
            additions.append(dict(data["images"][0], image_id=i, year=2010 + i,
                                  split="val", sha256=sha256(path)))
        path.unlink()
        reviewed = self.root / "2026-12-27-reviewed.json"
        write_json(reviewed, dict(images=[dict(r, split="val") for r in data["images"]] + additions))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.module.folder_manifest(self.root, self.catalog, "first-anchor")
        data = self.module.folder_manifest(self.root, reviewed, "first-anchor")
        self.assertEqual(len(data["pairs"]), 5)
        self.assertEqual({p["reference_id"] for p in data["pairs"]}, {"0"})
        self.assertEqual({p["split"] for p in data["pairs"]}, {"train"})
        self.assertNotIn("6", {r["image_id"] for r in data["images"]})

    def test_all_methods_and_devices_are_preserved_in_joint_report(self):
        data = self.module.folder_manifest(self.root, self.catalog, "first-anchor")
        first, last = data["images"]
        rows = [dict(pair_id="0-1", method=method, status="passed", path=method,
                     diagnostics=dict(selected_method=method, forward_device="cuda:1",
                                      overlap_fraction_of_reference_support=.75, inliers=55))
                for method in self.module.review.HOMOGRAPHIES]
        rows.append(dict(pair_id="0-1", method="geoscd_geometry", status="computed_needs_review",
                         path="dense/geoscd/pair-0-1", diagnostics=dict(selected_method="geoscd_geometry",
                         forward_device="cuda:1", overlap_fraction_of_reference_support=.70)))
        config = dict(methods=list(self.module.review.LABELS), device="cuda:1")
        self.module.report(self.root, data["pairs"], data["images"], rows, config)
        with (self.root / "results.csv").open(newline="") as stream:
            results = list(csv.DictReader(stream))
        self.assertEqual(len(results), 4)
        self.assertEqual(results[-1]["source_file"], last["file_name"])
        self.assertEqual(results[0]["reference_file"], first["file_name"])
        self.assertEqual(results[0]["device"], "cpu")
        self.assertEqual(results[-1]["device"], "cuda:1")
        self.assertEqual(results[-1]["status"], "computed_needs_review")
        self.out.mkdir()
        rows[-1]["diagnostics"]["forward_device"] = "cpu"
        with self.assertRaisesRegex(ValueError, "wrong CUDA device"):
            self.module.report(self.out, data["pairs"], data["images"], rows, config)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV required")
    def test_all_methods_keep_missing_models_visible_and_use_identical_pairs(self):
        devices = {}

        def matcher(name, device, *_):
            if name == "sift":
                return SIFTMatcher()
            devices[name] = device
            raise MatcherUnavailable("fixture: missing weights")

        with patch.object(self.module, "check_cuda", return_value={}), \
                patch("facade_change.pipeline._matcher", side_effect=matcher):
            self.assertEqual(main([*self.args, "--geoscd-root", str(self.root)]), 2)
        self.assertEqual(devices, {"loftr": "cuda:1", "superpoint_lightglue": "cuda:1"})
        record = read_json(self.out / "run.json")
        self.assertEqual(record["status"], "completed_with_issues")
        self.assertEqual(record["config"]["methods"], ["sift", "loftr", "superpoint_lightglue", "geoscd_geometry"])
        self.assertEqual(set(record["method_counts"]), set(record["config"]["methods"]))
        self.assertFalse((self.out / "homographies/cascade").exists())
        self.assertEqual(record["method_counts"]["sift"]["passed"], 1)
        for method in (*devices, "geoscd_geometry"):
            self.assertEqual(record["method_counts"][method]["unavailable"], 1)
        page = (self.out / "comparison.html").read_text(encoding="utf-8")
        self.assertIn("homographies/sift/pair-0-1/gallery.html", page)
        self.assertIn("fixture: missing weights", page)
        self.assertEqual(sha256(self.out / "comparison.html"), record["artifact_sha256"]["comparison.html"])
        summary = read_json(self.out / "summary.json")
        self.assertIn("F1@3", page)
        self.assertEqual(summary["quality"]["common_pairs"], 0)
        self.assertEqual(summary["quality"]["available"]["sift"]["pairs"], 1)
        self.assertIsNone(summary["quality"]["available"]["loftr"]["ssim"])
        suggestion = summary["suggestions"]["0-1"]
        self.assertEqual(suggestion["only_option"], "sift")
        self.assertNotIn("same_as", suggestion)
        self.assertNotIn("cascade", page.lower())
        self.assertIsNone(suggestion["method"])
        digest = sha256(self.out / "run.json")
        other = self.root / "quality"
        args = ["workflow", "prepare", "align-all", "--from-run", str(self.out)]
        with patch.object(self.module, "check_cuda") as gpu, patch.object(self.module, "run_batch") as batch:
            self.assertEqual(main([*args, "--out", str(other)]), 2)
            gpu.assert_not_called()
            batch.assert_not_called()
        self.assertEqual(digest, sha256(self.out / "run.json"))
        self.assertEqual(summary, read_json(other / "summary.json"))
        self.assertIn("../comparison/homographies/sift", (other / "comparison.html").read_text(encoding="utf-8"))
        self.check_saved_review(args, summary["review_key"])
        self.assertEqual(digest, sha256(self.out / "run.json"))
        (self.out / "results.csv").write_bytes(b"changed")
        self.assertEqual(main([*args, "--out", str(self.root / "bad")]), 1)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV required")
    def test_exact_warp_with_twelve_inliers_can_beat_a_gate_pass(self):
        # The fixture has a known 64 px translation. A consistent 72 px shift
        # passes every geometry check, but misses the edges on the actual images.
        def matcher(name, device, *_):
            if name == "superpoint_lightglue":
                raise MatcherUnavailable("no weights")
            step, shift = (120, 64) if name == "sift" else (60, 72)
            points = np.mgrid[20:440:step, 20:370:step].reshape(2, -1).T.astype(float)
            matches = Matches(points, points + [shift, 0], dict(id=name, forward_device=device))
            return SimpleNamespace(match=lambda *args: matches)

        with patch.object(self.module, "check_cuda", return_value={}), \
                patch("facade_change.pipeline._matcher", side_effect=matcher):
            self.assertEqual(main([*self.args, "--geoscd-root", str(self.root)]), 2)
        with (self.out / "results.csv").open(newline="") as stream:
            sift, loftr, sp, dense = list(csv.DictReader(stream))
        self.assertEqual((sift["status"], loftr["status"]), ("rejected", "passed"))
        self.assertEqual(sift["gate_reasons"], "inliers=12 below 30")
        self.assertEqual(sift["common_pixels"], loftr["common_pixels"])
        self.assertEqual(float(sift["edge_f1_3px"]), 1.)
        self.assertGreater(float(sift["gradient_ncc"]), float(loftr["gradient_ncc"]))
        self.assertEqual(sift["suggested_method"], "sift")
        self.assertEqual([sp["common_pixels"], dense["common_pixels"]], ["", ""])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV required")
    def test_warning_survives_scoring_replay_manual_choice_and_crop_export(self):
        from facade_change.alignment_session import load_session
        from facade_change.derived import build_crops

        def strict_batch(*args, **kwargs):
            return run_batch(*args, **kwargs, min_inliers=9999)

        def matcher(name, *_):
            if name == "sift":
                return SIFTMatcher()
            raise MatcherUnavailable("no weights")

        with patch.object(self.module, "check_cuda", return_value={}), \
                patch.object(self.module, "run_batch", side_effect=strict_batch), \
                patch("facade_change.pipeline._matcher", side_effect=matcher):
            self.assertEqual(main([*self.args, "--geoscd-root", str(self.root)]), 2)
        summary = read_json(self.out / "summary.json")
        self.assertEqual(summary["method_counts"]["sift"]["rejected"], 1)
        self.assertEqual(summary["method_overlap"]["automatic_pairs"], 0)
        self.assertEqual(summary["method_overlap"]["no_candidate"], [])
        self.assertEqual(summary["suggestions"]["0-1"]["only_option"], "sift")
        with (self.out / "results.csv").open(newline="") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["status"], "rejected")
        self.assertIn("below 9999", row["gate_reasons"])
        self.assertGreater(float(row["edge_f1_3px"]), 0)
        self.assertIn("below 9999", (self.out / "comparison.html").read_text(encoding="utf-8"))
        args = ["workflow", "prepare", "align-all", "--from-run", str(self.out)]
        for name, flags in [("replay", []), ("quick", ["--review-only"])]:
            self.assertEqual(main([*args, *flags, "--out", str(self.root / name)]), 0 if flags else 2)
            self.assertEqual(read_json(self.root / name / "summary.json"), summary)
        exported = self.root / "2026-12-28-review.json"
        for selected, usable in [(None, ["sift"]), ("sift", [])]:
            choice = dict(selected=selected, excluded=False, usable=usable, rejected=[], note="")
            write_json(exported, dict(schema=self.module.review.SCHEMA, key=summary["review_key"],
                                      decisions={"0-1": choice}))
            target = self.root / ("selected" if selected else "rated")
            self.assertEqual(main([*args, "--review-file", str(exported), "--out", str(target)]), 0)
            session = load_session(target)
            self.assertEqual(bool(session.selected), bool(selected))
            audit = read_json(target / "summary.json")["gate_audit"]
            self.assertEqual(audit["sift"]["rejected"]["usable"], 1)
            with (target / "review.csv").open(newline="") as stream:
                review = next(csv.DictReader(stream))
            self.assertEqual(review["gate_reasons"], row["gate_reasons"])
            self.assertEqual(review["inlier_ratio"], row["inlier_ratio"])
            self.assertEqual(review["manual_quality"], "usable")
            self.assertEqual(review["decision"], "accept" if selected else "")
        match = session.selected["0-1"]
        self.assertFalse(match["record"]["quality_gate"]["passed"])
        with self.assertRaisesRegex(ValueError, "Rejected alignment"):
            build_crops(match["path"], self.root / "unreviewed")
        crops = build_crops(match["path"], self.root / "crops", split="train", selection=match["selection"])
        self.assertGreater(crops["crop_count"], 0)

    def check_saved_review(self, args, key):
        from facade_change.alignment_session import load_session

        gallery = self.root / "review"
        exported = self.root / "2026-12-27-review.json"
        evaluator = importlib.import_module("facade_change.2026-12-21_alignment_evaluation")
        with patch.object(evaluator, "alignment_scores") as score, patch.object(self.module, "run_batch") as batch, \
                patch.object(self.module, "dense_rows") as dense:
            self.assertEqual(main([*args, "--review-only", "--out", str(gallery)]), 0)
            self.assertEqual(read_json(gallery / "summary.json"), read_json(self.out / "summary.json"))
            self.assertEqual(read_json(gallery / "summary.json")["review_key"], key)
            page = (gallery / "comparison.html").read_text(encoding="utf-8")
            for label in ("LoFTR misses", "Exclude pair", "Use this", "Export review"):
                self.assertIn(label, page)
            for status, selected in (("chosen", "sift"), ("pending", None), ("excluded", None)):
                choice = dict(selected=selected, excluded=status == "excluded", rejected=[], note="manual check")
                write_json(exported, dict(schema=self.module.review.SCHEMA, key=key, decisions={"0-1": choice}))
                target = self.root / status
                self.assertEqual(main([*args, "--review-file", str(exported), "--out", str(target)]), 0)
                session = load_session(target)
                self.assertEqual(session.pairs[0]["review_status"], status)
                self.assertEqual(list(session.selected), ["0-1"] if selected else [])
                if selected:
                    self.assertEqual(session.selected["0-1"]["selection"]["review"], "accept")
                else:
                    from facade_change.history_features import prepare_histories
                    if status == "pending":
                        with self.assertRaisesRegex(ValueError, "0 pending"):
                            prepare_histories(target, self.root / "crops")
                    else:
                        result = prepare_histories(target, self.root / "crops")
                        self.assertEqual(result["exclusion_reasons"]["excluded_by_review"], 1)
                self.assertEqual(read_json(target / "summary.json")[status], 1)
            choice = dict(selected="sift", excluded=False, usable=[], rejected=[], note="check </script> карниз")
            payload = dict(schema=self.module.review.SCHEMA, key=key, decisions={"0-1": choice})
            write_json(exported, payload)
            digest = sha256(exported)
            resumed = self.root / "resumed"
            command = [*args, "--review-only", "--review-file", str(exported)]
            self.assertEqual(main([*command, "--out", str(resumed)]), 0)
            self.assertEqual(sha256(exported), digest)
            self.assertEqual(read_json(resumed / "summary.json"), read_json(self.out / "summary.json"))
            self.assertFalse((resumed / "pairs.json").exists())
            record = read_json(resumed / "run.json")
            self.assertEqual(record["kind"], "alignment_review_gallery")
            self.assertEqual(record["config"]["review_sha256"], digest)
            page = (resumed / "comparison.html").read_text(encoding="utf-8")
            self.assertIn('"initial_decisions": {"0-1": {"selected": "sift"', page)
            self.assertNotIn("check </script>", page)
            self.assertIn("../comparison/homographies/sift/pair-0-1/gallery.html", page)
            self.assertNotIn("../comparison/homographies/sift/pair-0-1/overlay_preview.jpg", page)
            self.assertIn('width="512" height="384"', page)
            for kind in ("overlay", "residual"):
                name, = (resumed / "previews").glob(f"*-0-1-sift-{kind}.jpg")
                relative = name.relative_to(resumed).as_posix()
                self.assertIn(f'src="{relative}"', page)
                self.assertEqual(record["artifact_sha256"][relative], sha256(name))
                with Image.open(name) as preview:
                    self.assertEqual(preview.size, (512, 384))
            write_json(exported, dict(payload, key="another run"))
            self.assertEqual(main([*command, "--out", str(self.root / "wrong")]), 1)
            self.assertFalse((self.root / "wrong/comparison.html").exists())
            score.assert_not_called()
            batch.assert_not_called()
            dense.assert_not_called()
        preview = self.out / "homographies/sift/pair-0-1/overlay_preview.jpg"
        preview.write_bytes(b"changed")
        self.assertEqual(main([*args, "--review-only", "--out", str(self.root / "changed")]), 1)

    def test_dense_worker_uses_selected_cuda_device_and_saved_batch(self):
        source = self.root / "src"
        source.mkdir()
        (source / "pixel_match.py").touch()
        manifest = self.root / "reviewed.json"
        write_json(manifest, self.module.folder_manifest(self.root, self.catalog, "first-anchor"))
        args = SimpleNamespace(geoscd_python="worker", geoscd_root=self.root, split="train",
                               limit=0, device="cuda:1")
        pairs = read_json(manifest)["pairs"]
        dense = self.out / "dense"
        dense.mkdir(parents=True)
        write_json(dense / "results.json", [dict(pair_id="0-1", path="geoscd/pair-0-1")])
        config = dict(device="cuda:1", manifest_sha256=sha256(manifest))
        write_json(dense / "run.json", dict(status="completed_needs_review", config=config,
                   artifact_sha256={"results.json": sha256(dense / "results.json")}))
        with patch.object(self.module, "subprocess") as process:
            process.run.return_value.returncode = 0
            rows = self.module.dense_rows(args, manifest, self.out, pairs, self.catalog)
            cmd = process.run.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--device") + 1], "cuda:1")
            self.assertEqual(cmd[cmd.index("--comparison-run") + 1], str(self.out / "homographies"))
            self.assertEqual(rows[0]["path"], "dense/geoscd/pair-0-1")
            with self.assertRaisesRegex(ValueError, "different selection"):
                self.module.dense_rows(args, manifest, self.out, [], self.catalog)


@unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV required")
class AlignmentQualityTests(unittest.TestCase):
    def setUp(self):
        self.evaluation = importlib.import_module("facade_change.2026-12-21_alignment_evaluation")
        self.runner = importlib.import_module("facade_change.2026-12-27_align_all")

    def test_native_step_edges_and_undefined_flat_regions(self):
        ev = self.evaluation
        mask = np.ones((70, 90), bool)
        ref = np.zeros((*mask.shape, 3), np.uint8)
        ref[:, 35:] = 190
        base = ev._structure(ref, mask)
        self.assertEqual(ev._structure_scores(base, base), (0., 1., 1.))
        for shift in (3, 4):
            shifted = np.zeros_like(ref)
            shifted[:, 35 + shift:] = 190
            distance, f1, ncc = ev._structure_scores(base, ev._structure(shifted, mask))
            self.assertAlmostEqual(distance, shift)
            self.assertEqual(f1, float(shift <= 3))
            self.assertLess(ncc, 1)
        flat = ev._structure(np.zeros_like(ref), mask)
        self.assertEqual(ev._structure_scores(flat, flat), (None, None, None))
        self.assertEqual(ev._structure_scores(base, flat), (None, 0., None))
        edges = np.full((20, 20), -1, np.int8)
        edges[5, 5] = 0
        other = edges.copy()
        other[5, 5] = 7
        self.assertEqual(ev._edge_distances(edges, other), (1., 1.))

    def test_masked_strips_match_full_native_appearance(self):
        ev = self.evaluation
        rng = np.random.default_rng(42)
        ref = rng.integers(0, 256, (530, 512, 3), dtype=np.uint8)
        src = ref.copy()
        src[509:516] = 0
        support = np.ones(ref.shape[:2], bool)
        support[450:512, 20:300] = False
        rgb, ssim = ev._appearance(ref, src, support)
        for key, actual in (("rgb_diff", rgb), ("ssim", (1 - ssim) / 2)):
            full = ev.RGBScorer(key)(ref, src, support)
            self.assertAlmostEqual(actual, float(full[support].mean(dtype=np.float64)), places=10)

    def test_dense_and_offset_canvas_use_identical_supported_pixels(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        ref = np.zeros((60, 90, 3), np.uint8)
        ref[:, 36:] = 200
        selected, index = {}, {}
        hashes = ("early", "late")
        for method, x, y in (("sift", 8, 2), ("loftr", 77, 212), ("superpoint_lightglue", 24, 42),
                             ("geoscd_geometry", 0, 0)):
            folder = root / method
            folder.mkdir()
            valid = np.ones(ref.shape[:2], np.uint8) * 255
            valid[:, :10] = 0
            valid[28:34, 20:30] = 0
            if method == "sift":
                valid[:, :10] = 255
            source = ref.copy()
            source[:, :10] = 255
            source[28:34, 20:30] = 255
            for name, array in (("overlap", valid), ("reference_support", np.full_like(valid, 255)),
                                ("reference_rgb", ref), ("source_rgb", source)):
                image = Image.new("L" if array.ndim == 2 else "RGB", (90 + x, 60 + y))
                image.paste(Image.fromarray(array), (x, y))
                image.save(folder / (name + ".png"))
            write_json(folder / "geometry.json", dict(reference_native_shape=[60, 90],
                       reference_to_canvas=[[1, 0, x], [0, 1, y], [0, 0, 1]]))
            record = dict(observations=dict(reference=dict(sha256=hashes[0]), source=dict(sha256=hashes[1])),
                          artifact_sha256={p.name: sha256(p) for p in folder.iterdir()})
            write_json(folder / "run.json", record)
            index[method + "/run.json"] = sha256(folder / "run.json")
            selected[method] = dict(path=method, diagnostics=dict(reference_shape=[60, 90],
                                    reference_pixels=5400, overlap_pixels=int((valid > 0).sum())))
        # Keep the full reference and each method's own overlap, including SIFT's extra strip.
        previews = dict(self.evaluation.reference_previews(root, selected, index, hashes))
        self.assertEqual(len(previews), 4)
        for method, (overlay, residual) in previews.items():
            self.assertEqual(overlay.size, (90, 60))
            self.assertEqual(residual.size, (90, 60))
            self.assertEqual(overlay.getpixel((36, 24)), (200,) * 3)
            self.assertEqual(overlay.getpixel((35, 24)), (0,) * 3)
            self.assertEqual(overlay.getpixel((25, 30)), (40,) * 3)
            self.assertEqual(residual.getpixel((25, 30)), (0,) * 3)
            self.assertEqual(residual.getpixel((5, 24)), (255 if method == "sift" else 0,) * 3)
        selected = {k: selected[k] for k in ("sift", "geoscd_geometry")}
        result = self.evaluation.alignment_scores(root, selected, index, hashes)
        self.assertEqual(result["sift"], result["geoscd_geometry"])
        scores = result["sift"]
        self.assertEqual(scores["common_pixels"], 60 * 80 - 60)
        self.assertEqual([scores[k] for k in ("ssim", "gradient_ncc", "edge_f1_3px")], [1., 1., 1.])
        self.assertEqual([scores[k] for k in ("rgb_diff", "directional_chamfer_px")], [0., 0.])
        # Move the dense result by five native pixels and compare the same valid support.
        dense = root / "geoscd_geometry"
        Image.fromarray(np.roll(ref, 5, axis=1)).save(dense / "source_rgb.png")
        record = read_json(dense / "run.json")
        record["artifact_sha256"]["source_rgb.png"] = sha256(dense / "source_rgb.png")
        write_json(dense / "run.json", record)
        index["geoscd_geometry/run.json"] = sha256(dense / "run.json")
        shifted = self.evaluation.alignment_scores(root, selected, index, hashes)
        self.assertAlmostEqual(shifted["geoscd_geometry"]["directional_chamfer_px"], 5.)
        self.assertEqual(self.runner.review.suggest(shifted)["method"], "sift")
        (root / "geoscd_geometry/source_rgb.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed registration output"):
            self.evaluation.alignment_scores(root, selected, index, hashes)

    def test_common_denominators_and_equal_building_weight(self):
        methods = list(self.runner.review.LABELS)
        pairs = [dict(pair_id=str(i), building_id=b) for i, b in enumerate(("a", "a", "b", "c"))]
        rows = []
        for method in methods:
            for i, pair in enumerate(pairs):
                score = dict.fromkeys(self.runner.METRICS, float(i >= 2))
                score.update(common_pixels=100, common_fraction=.5)
                if method == self.runner.DENSE and i == 2:
                    score["gradient_ncc"] = None
                if i == 3 and method == "sift":
                    score = {}
                rows.append(dict(method=method, pair_id=pair["pair_id"], quality=score))
        totals = self.runner.quality_summary(pairs, methods, rows)
        self.assertEqual(totals["common_pairs"], 3)
        self.assertEqual(totals["available"]["loftr"]["pairs"], 4)
        self.assertEqual(totals["available"]["sift"]["pairs"], 3)
        for result in totals["common"].values():
            self.assertEqual(result["buildings"], 2)
            self.assertEqual(result["ssim"], .5)
            self.assertEqual(result["metric_pairs"]["gradient_ncc"], 2)
            self.assertEqual(result["gradient_ncc"], 0.)


class ComparisonCountsTests(unittest.TestCase):
    def test_all_pair_outcomes_keep_common_denominator_including_not_attempted(self):
        pairs = [{"pair_id": str(index)} for index in range(5)]
        outcomes = [("passed", "passed"), ("passed", "rejected"), ("rejected", "passed"),
                    ("failed", "failed"), ("passed", None)]
        rows = [{"pair_id": str(index), "method": method, "status": status}
                for index, statuses in enumerate(outcomes)
                for method, status in zip(("sift", "loftr"), statuses) if status is not None]
        result = comparison_counts(pairs, ["sift", "loftr"], rows)
        self.assertEqual(result["sift_loftr_comparison"], {"passed_both": 1, "sift_only": 1,
                         "loftr_only": 1, "passed_neither": 1, "not_fully_attempted": 1})
        self.assertEqual(sum(result["sift_loftr_comparison"].values()), 5)
        self.assertEqual(result["method_counts"]["sift"]["attempted"], 5)
        self.assertEqual(result["method_counts"]["loftr"]["attempted"], 4)
        self.assertEqual(result["method_counts"]["loftr"]["not_attempted"], 1)
        self.assertEqual(result["method_counts"]["sift"]["passed_fraction_of_eligible"], 3 / 5)
        self.assertEqual(result["method_counts"]["loftr"]["passed_fraction_of_eligible"], 2 / 5)


@unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV required for integration")
class UnifiedPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        base = make_fixture(self.root / "base")
        arrays = []
        for path in sorted((base / "images").glob("*.png")):
            with Image.open(path) as image:
                arrays.append(np.array(image))
        inputs = self.root / "inputs"
        (inputs / "images").mkdir(parents=True)
        images, metadata = [], []
        for group in range(10):
            for index, year in enumerate((2010, 2020)):
                image_id = 2 * group + index
                name = f"building{group:02d}_{year}.png"
                # Distinct bytes across groups, with the known within-pair geometry.
                array = arrays[index] // 2 + group * 3
                Image.fromarray(array).save(inputs / "images" / name)
                images.append({"id": image_id, "file_name": name, "width": 512, "height": 384})
                metadata.append({"image_id": image_id, "view_id": f"view{group}",
                                 "building_id": f"building{group}", "year": year,
                                 "reviewed": "true", "notes": "Synthetic test only"})
        write_json(inputs / "coco.json", {"images": images,
                   "annotations": [{"id": 100, "image_id": 0, "category_id": 7,
                                    "segmentation": [[10, 10, 40, 10, 40, 40]], "area": 450}],
                   "categories": [{"id": 7, "name": "synthetic"}]})
        with (inputs / "reviewed.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(metadata[0]))
            writer.writeheader()
            writer.writerows(metadata)
        self.config = inputs / "dataset.json"
        write_json(self.config, {"coco_json": "coco.json", "image_roots": ["images"],
                   "metadata_csv": "reviewed.csv", "alignment": {"methods": ["sift"], "device": "cpu"},
                   "crops": {"method": "sift", "stride": 256, "controls": 0}})
        script = Path(__file__).resolve().parents[1] / "scripts/2026-10-03_prepare_dataset.py"
        spec = importlib.util.spec_from_file_location("unified_dataset_runner", script)
        self.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.runner)

    def tearDown(self):
        self.temp.cleanup()

    def test_complete_flow_preserves_groups_paths_and_annotation_scope(self):
        out = self.root / "complete"
        summary = self.runner.run_dataset(self.config, out)
        self.assertEqual(summary["status"], "completed_needs_review")
        self.assertEqual(summary["preparation"]["image_splits"], {"train": 14, "val": 2, "test": 4})
        self.assertEqual(summary["alignment"]["eligible_pairs"], 10)
        self.assertEqual(summary["alignment"]["failed_runs"], 0)
        self.assertGreater(summary["crop_count"], 0)
        index = read_json(out / summary["index_path"])
        self.assertEqual(len(index["pairs"]), 10)
        self.assertEqual(len(index["crops"]), summary["crop_count"])
        self.assertFalse(index["semantic_masks"]["rasterized"])
        self.assertEqual(index["temporal_ground_truth"], "not_created")
        self.assertEqual(index["source_annotations"]["sha256"], sha256(self.config.parent / "coco.json"))
        groups = index["split"]["building_assignments"]
        for crop in index["crops"]:
            self.assertEqual(crop["split"], groups[crop["building_id"]])
            for key in ("reference_rgb", "source_rgb", "geometric_overlap"):
                self.assertTrue((out / crop[key]).is_file())
        self.assertEqual(read_json(out / "run.json")["status"], "completed_needs_review")

    def test_directory_images_outside_coco_are_never_prepared(self):
        inputs = self.config.parent
        Image.fromarray(np.full((384, 512, 3), 177, np.uint8)).save(inputs / "images/outside_2025.png")
        out = self.root / "coco-only"
        summary = self.runner.run_dataset(self.config, out)
        manifest = read_json(out / "prepared/manifest.json")
        self.assertEqual(len(manifest["images"]), 20)
        self.assertTrue(all(row["file_name"] != "outside_2025.png" for row in manifest["images"]))
        self.assertEqual(summary["preparation"]["image_splits"], {"train": 14, "val": 2, "test": 4})
        index = read_json(out / summary["index_path"])
        self.assertEqual(index["image_selection"], "current_coco_images_only")
        self.assertTrue(all(int(crop["source_id"]) < 20 and int(crop["reference_id"]) < 20
                            for crop in index["crops"]))

    def test_expansion_preserves_gold_and_extends_current_coco_through_crops(self):
        first = self.root / "gold"
        self.runner.run_dataset(self.config, first, prepare_only=True)
        original_split = read_json(first / "prepared/split.json")
        building = next(name for name, split in original_split["building_assignments"].items() if split == "train")
        prepared = read_json(first / "prepared/manifest.json")
        reference = next(row for row in prepared["images"] if row["building_id"] == building)
        with Image.open(reference["image_path"]) as image:
            original = np.array(image)
        inputs = self.config.parent
        coco = read_json(inputs / "coco.json")
        with (inputs / "reviewed.csv").open(encoding="utf-8", newline="") as stream:
            metadata = list(csv.DictReader(stream))
        for i in range(10):
            image_id = 20 + i
            name = f"extension{i}_2030.png"
            array = original.copy()
            array[0, 0] = [i, 200, 255]
            Image.fromarray(array).save(inputs / "images" / name)
            coco["images"].append({"id": image_id, "file_name": name, "width": 512, "height": 384})
            metadata.append({"image_id": image_id, "view_id": reference["view_id"] if i == 0 else f"new_view{i}",
                             "building_id": building if i == 0 else f"new_building{i}",
                             "year": 2030, "reviewed": "true", "notes": "Synthetic extension"})
        write_json(inputs / "coco.json", coco)
        with (inputs / "reviewed.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(metadata[0]))
            writer.writeheader()
            writer.writerows(metadata)
        config = read_json(self.config)
        config["previous_split"] = str(first / "prepared/split.json")
        write_json(self.config, config)
        out = self.root / "expanded"
        summary = self.runner.run_dataset(self.config, out)
        self.assertTrue(summary["previous_split_applied"])
        self.assertEqual(summary["preparation"]["image_splits"], {"train": 21, "val": 3, "test": 6})
        split = read_json(out / "prepared/split.json")
        self.assertEqual(split["gold_cohort"], original_split["gold_cohort"])
        for group, partition in original_split["building_assignments"].items():
            self.assertEqual(split["building_assignments"][group], partition)
        manifest = read_json(out / "prepared/manifest.json")
        self.assertEqual(sum(row["gold_member"] for row in manifest["images"]), 20)
        added = next(row for row in manifest["images"] if row["image_id"] == 20)
        self.assertEqual(added["split"], "train")
        index = read_json(out / summary["index_path"])
        added_crops = [row for row in index["crops"] if row["source_id"] == 20]
        self.assertGreater(len(added_crops), 0)
        self.assertTrue(all(row["split"] == "train" and row["reference_gold_member"]
                            and not row["source_gold_member"] for row in added_crops))

    def test_reused_manifest_cannot_add_or_remove_coco_members(self):
        first = self.root / "first"
        self.runner.run_dataset(self.config, first, prepare_only=True)
        manifest_path = first / "inventory/manifest.json"
        manifest = read_json(manifest_path)
        original_images = manifest["images"][:]
        config = read_json(self.config)
        config["manifest_path"] = str(manifest_path)
        write_json(self.config, config)
        mutations = [original_images + [{**original_images[0], "image_id": 999}],
                     original_images[:-1],
                     [{**row, "file_name": "different.png"} if i == 0 else row
                      for i, row in enumerate(original_images)]]
        for i, rows in enumerate(mutations):
            with self.subTest(mutation=i):
                manifest["images"] = rows
                write_json(manifest_path, manifest)
                with self.assertRaisesRegex(ValueError, "exactly.*COCO"):
                    self.runner.run_dataset(self.config, self.root / f"invalid-members-{i}", prepare_only=True)

    def test_previous_split_is_rejected_in_dev_mode(self):
        config = read_json(self.config)
        config.update(previous_split="old/split.json", split={"mode": "dev"})
        write_json(self.config, config)
        with self.assertRaisesRegex(ValueError, "previous_split.*reviewed"):
            self.runner.load_config(self.config)

    def test_missing_gold_image_is_reported_as_issue_in_unified_run(self):
        first = self.root / "gold"
        self.runner.run_dataset(self.config, first, prepare_only=True)
        manifest = read_json(first / "prepared/manifest.json")
        missing_hash = manifest["images"][-1]["sha256"]
        inputs = self.config.parent
        coco = read_json(inputs / "coco.json")
        coco["images"].pop()
        write_json(inputs / "coco.json", coco)
        with (inputs / "reviewed.csv").open(encoding="utf-8", newline="") as stream:
            metadata = list(csv.DictReader(stream))[:-1]
        with (inputs / "reviewed.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(metadata[0]))
            writer.writeheader()
            writer.writerows(metadata)
        config = read_json(self.config)
        config["previous_split"] = str(first / "prepared/split.json")
        write_json(self.config, config)
        out = self.root / "missing-gold"
        summary = self.runner.run_dataset(self.config, out, prepare_only=True)
        self.assertEqual(summary["status"], "completed_with_issues")
        self.assertEqual(summary["preparation"]["missing_gold_sha256"], [missing_hash])
        self.assertIn(missing_hash, (out / "summary.txt").read_text(encoding="utf-8"))

    def test_reuse_inventory_never_decodes_originals_for_split_changes(self):
        first = self.root / "first"
        self.runner.run_dataset(self.config, first, prepare_only=True)
        config = read_json(self.config)
        config["manifest_path"] = str(first / "inventory/manifest.json")
        write_json(self.config, config)
        with patch("facade_change.data.load_rgb", side_effect=AssertionError("Unexpected RGB scan")):
            summary = self.runner.run_dataset(self.config, self.root / "reused", prepare_only=True)
        self.assertTrue(summary["inventory_reused"])
        self.assertFalse((self.root / "reused/inventory").exists())
        coco = read_json(self.config.parent / "coco.json")
        coco["annotations"][0]["area"] = 451
        write_json(self.config.parent / "coco.json", coco)
        with self.assertRaisesRegex(ValueError, "COCO|coco"):
            self.runner.run_dataset(self.config, self.root / "stale", prepare_only=True)

    def test_view_rules_confirm_cached_inventory_without_csv_or_rgb_decode(self):
        config = read_json(self.config)
        config.update(metadata_csv=None, metadata_rules=None)
        write_json(self.config, config)
        build_manifest(self.config, self.root / "cached")
        manifest_path = self.root / "cached/manifest.json"
        before = manifest_path.read_bytes()
        cached = read_json(manifest_path)
        self.assertTrue(all(row["metadata_status"] == "inferred" and row["building_id"] is None
                            for row in cached["images"]))
        rules_path = self.config.parent / "view_rules.json"
        write_json(rules_path, [{"view_id": f"building{group:02d}", "building_id": f"physical{group}"}
                               for group in range(10)])
        config.update(manifest_path=str(manifest_path), metadata_rules=str(rules_path))
        write_json(self.config, config)
        out = self.root / "confirmed-cache"
        with patch("facade_change.data.load_rgb", side_effect=AssertionError("Cached RGB must not decode")):
            summary = self.runner.run_dataset(self.config, out, prepare_only=True)
        self.assertEqual(summary["status"], "completed")
        self.assertTrue(summary["inventory_reused"])
        self.assertFalse((out / "inventory").exists())
        self.assertEqual(manifest_path.read_bytes(), before)
        prepared = read_json(out / "prepared/manifest.json")
        self.assertEqual([(row["view_id"], row["year"]) for row in prepared["images"]],
                         [(row["view_id"], row["year"]) for row in cached["images"]])
        self.assertTrue(all(row["metadata_status"] == "reviewed" and row["gold_member"]
                            and row["building_id"] == f"physical{row['image_id'] // 2}"
                            for row in prepared["images"]))
        split = read_json(out / "prepared/split.json")
        self.assertFalse(split["development_only"])
        self.assertEqual(len(split["gold_cohort"]), 20)
        self.assertEqual(len(prepared["pairs"]), 10)
        self.assertEqual(summary["preparation"]["image_splits"], {"train": 14, "val": 2, "test": 4})

    def test_preprocessing_keeps_raw_source_and_reuses_validated_inventory(self):
        coco_path = self.config.parent / "coco.json"
        coco = read_json(coco_path)
        coco["annotations"].append({**coco["annotations"][0], "id": 101, "area": 0})
        write_json(coco_path, coco)
        before = coco_path.read_bytes()
        build_manifest(self.config, self.root / "raw-inventory")
        config = read_json(self.config)
        config["manifest_path"] = str(self.root / "raw-inventory/manifest.json")
        write_json(self.config, config)
        out = self.root / "cleaned"
        with patch("facade_change.data.load_rgb", side_effect=AssertionError("Unchanged RGB decoded")):
            summary = self.runner.run_dataset(self.config, out, prepare_only=True)
        self.assertEqual(coco_path.read_bytes(), before)
        self.assertEqual(summary["annotation_preprocessing"]["summary"]["removed_annotation_count"], 1)
        index = read_json(out / summary["index_path"])
        self.assertEqual(index["source_annotations"]["original_path"], str(coco_path))
        self.assertNotEqual(index["source_annotations"]["path"], str(coco_path))
        self.assertEqual(len(read_json(index["source_annotations"]["path"])["annotations"]), 1)
        self.assertEqual(len(read_json(out / "prepared/manifest.json")["images"]), 20)

    def test_unreviewed_metadata_emits_tables_without_alignment(self):
        config = read_json(self.config)
        config["metadata_csv"] = None
        write_json(self.config, config)
        out = self.root / "review"
        with patch.object(self.runner, "run_batch", side_effect=AssertionError("Premature alignment")):
            summary = self.runner.run_dataset(self.config, out)
        self.assertEqual(summary["status"], "needs_metadata_review")
        self.assertIsNone(summary["index_path"])
        self.assertTrue((out / "prepared/metadata_review.csv").is_file())
        self.assertTrue((out / "prepared/group_review.csv").is_file())
        self.assertFalse((out / "batch").exists())
        self.assertTrue(read_json(out / "prepared/split.json")["development_only"])

    def test_unknown_temporal_metadata_is_excluded_without_blocking_confirmed_gold(self):
        inputs = self.config.parent
        Image.fromarray(np.full((384, 512, 3), 177, np.uint8)).save(inputs / "images/IMG_1000.png")
        coco = read_json(inputs / "coco.json")
        coco["images"].append({"id": 20, "file_name": "IMG_1000.png", "width": 512, "height": 384})
        write_json(inputs / "coco.json", coco)
        out = self.root / "unknown-excluded"
        summary = self.runner.run_dataset(self.config, out, prepare_only=True)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["preparation"]["image_splits"], {"train": 14, "val": 2, "test": 4, "excluded": 1})
        manifest = read_json(out / "prepared/manifest.json")
        unknown = manifest["images"][-1]
        self.assertEqual(unknown["split"], "excluded")
        self.assertFalse(unknown["gold_member"])
        self.assertIn("unknown_view", unknown["preparation_exclusion_reasons"])
        self.assertIn("unknown_or_invalid_year", unknown["preparation_exclusion_reasons"])
        split = read_json(out / "prepared/split.json")
        self.assertFalse(split["development_only"])
        self.assertEqual(len(split["gold_cohort"]), 20)
        self.assertTrue(all(row["image_id"] < 20 for row in split["gold_cohort"]))
        self.assertEqual(len(read_json(out / summary["index_path"])["pairs"]), 10)

    def test_unreviewed_named_observation_blocks_premature_partial_gold(self):
        inputs = self.config.parent
        Image.fromarray(np.full((384, 512, 3), 177, np.uint8)).save(inputs / "images/pending_2025.png")
        coco = read_json(inputs / "coco.json")
        coco["images"].append({"id": 20, "file_name": "pending_2025.png", "width": 512, "height": 384})
        write_json(inputs / "coco.json", coco)
        out = self.root / "pending-named"
        with patch.object(self.runner, "run_batch", side_effect=AssertionError("Premature alignment")):
            summary = self.runner.run_dataset(self.config, out)
        self.assertEqual(summary["status"], "needs_metadata_review")
        self.assertEqual(summary["unreviewed_ready_image_ids"], [20])
        self.assertIsNone(summary["index_path"])
        split = read_json(out / "prepared/split.json")
        self.assertTrue(split["development_only"])
        self.assertEqual(split["gold_cohort"], [])

    def test_reviewed_named_observation_without_building_still_blocks_gold(self):
        inputs = self.config.parent
        Image.fromarray(np.full((384, 512, 3), 177, np.uint8)).save(inputs / "images/pending_2025.png")
        coco = read_json(inputs / "coco.json")
        coco["images"].append({"id": 20, "file_name": "pending_2025.png", "width": 512, "height": 384})
        write_json(inputs / "coco.json", coco)
        build_manifest(self.config, self.root / "inventory")
        manifest_path = self.root / "inventory/manifest.json"
        manifest = read_json(manifest_path)
        manifest["images"][-1]["metadata_status"] = "reviewed"
        self.assertIsNone(manifest["images"][-1]["building_id"])
        write_json(manifest_path, manifest)
        config = read_json(self.config)
        config["manifest_path"] = str(manifest_path)
        write_json(self.config, config)
        out = self.root / "pending-building"
        with patch.object(self.runner, "run_batch", side_effect=AssertionError("Premature alignment")):
            summary = self.runner.run_dataset(self.config, out)
        self.assertEqual(summary["status"], "needs_metadata_review")
        self.assertEqual(summary["unreviewed_ready_image_ids"], [20])
        self.assertEqual(read_json(out / "prepared/split.json")["gold_cohort"], [])
        self.assertFalse((out / "batch").exists())

    def test_invalid_fraction_plan_is_rejected(self):
        config = read_json(self.config)
        config["split"] = {"train": .7, "val": .1, "test": .3}
        write_json(self.config, config)
        with self.assertRaisesRegex(ValueError, "sum|fraction"):
            self.runner.run_dataset(self.config, self.root / "invalid", prepare_only=True)

    def test_missing_input_is_preserved_and_reported_as_issue(self):
        coco_path = self.config.parent / "coco.json"
        coco = read_json(coco_path)
        coco["images"].append({"id": 20, "file_name": "missing_2020.png", "width": 512, "height": 384})
        write_json(coco_path, coco)
        out = self.root / "missing"
        summary = self.runner.run_dataset(self.config, out, prepare_only=True)
        self.assertEqual(summary["status"], "completed_with_issues")
        self.assertEqual(summary["preparation"]["image_splits"]["excluded"], 1)
        manifest = read_json(out / "prepared/manifest.json")
        self.assertEqual(len(manifest["images"]), 21)
        self.assertEqual(manifest["images"][-1]["image_status"], "missing")

    def test_failed_alignment_stays_in_overall_summary(self):
        config = read_json(self.config)
        config["alignment"]["limit"] = 1
        write_json(self.config, config)
        out = self.root / "failed-alignment"
        with patch("facade_change.batch.run_pair", side_effect=RuntimeError("Synthetic matcher failure")):
            summary = self.runner.run_dataset(self.config, out)
        self.assertEqual(summary["status"], "completed_with_issues")
        self.assertEqual(summary["alignment"]["eligible_pairs"], 1)
        self.assertEqual(summary["alignment"]["failed_runs"], 1)
        self.assertEqual(summary["crop_count"], 0)
        self.assertEqual(len(read_json(out / "batch/results.json")), 1)


def load_tests(loader, suite, pattern):
    # ISO dates contain hyphens, so unittest discovery needs an explicit load.
    path = Path(__file__).with_name("2026-12-21_registration.py")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    suite.addTests(loader.loadTestsFromModule(module))
    return suite


if __name__ == "__main__":
    unittest.main()
