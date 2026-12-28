"""CPU integration tests: no model loading, GT isolation, persistence and resume."""
import contextlib
import copy
import hashlib
import importlib
import importlib.util
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from facade_change.augmentations import apply_nuisance
from facade_change.methods.registry import make_method
from scripts.real_eval import real_robustness
from scripts.real_eval import robustness_prepare as prep
from scripts.real_eval import robustness_run as runner
from scripts.real_eval.robustness_common import atomic_json, atomic_npz, read_json, sha256
from tests.test_real_robustness_prepare import fixture as prepare_fixture, tree_hashes


REPO = Path(__file__).resolve().parents[1]


def fixture(root, methods=("rgb_diff", "geoscd")):
    source, prepared, snapshot = [root / name for name in ("source", "prepared", "snapshot")]
    for path in (source / "maps", source / "method_provenance", prepared / "pairs", snapshot):
        path.mkdir(parents=True)
    records, pairs = [], []
    for number in (1, 2):
        support = np.ones((3, 4), bool)
        support[-1, -1] = False
        arrays = {"reference": np.full((3, 4, 3), 10*number, np.uint8),
                  "source": np.full((3, 4, 3), 100+number, np.uint8), "support": support,
                  "labels": np.zeros((3, 4), np.uint8),
                  "reference_bits": np.ones((3, 4), np.uint16),
                  "source_bits": np.full((3, 4), 3, np.uint16),
                  "exposure": np.full((3, 4, 3), 75+number, np.uint8),
                  "shadow": np.full((3, 4, 3), 65+number, np.uint8)}
        arrays["labels"][0, 0] = 1
        arrays["labels"][~support] = 255
        path = prepared / "pairs" / f"pair-{number}.npz"
        atomic_npz(path, arrays)
        pair = {"pair_id": f"pair-{number}", "status": "ready", "sequence_id": f"sequence-{number}",
                "frame": 1, "building_id": f"facade-{number}", "artifact_path": str(path.relative_to(prepared)),
                "artifact_sha256": sha256(path), "source_unit_id": f"rgb-{number}"}
        pairs.append(pair)
        scores = np.full(support.shape, .25, np.float32)
        scores[~support] = np.nan
        original = {k: arrays[k] for k in ("reference", "source", "support")}
        original.update(scores=scores, labels=np.full(support.shape, 255, np.uint8))
        path = source / "maps" / f"rgb-{number}.npz"
        atomic_npz(path, original)
        records.append({"unit_id": f"rgb-{number}", "method": "rgb_diff", "variant": "frozen",
                        "mode": "previous", "domain": "real", "split": "val", "frame": 1,
                        "sequence_id": pair["sequence_id"], "building_id": pair["building_id"],
                        "status": "completed", "artifact_path": str(path.relative_to(source)),
                        "artifact_sha256": sha256(path), "method_metadata": metadata("rgb_diff")})
    for method in methods:
        atomic_json(source / "method_provenance" / f"full_{method}.json", metadata(method))
    config = {"device": "cpu", "method_options": {method: {} for method in methods}}
    atomic_json(source / "resolved_config.json", config)
    manifest = {"schema_version": 1, "kind": "real_robustness_prepared", "source_run": str(source),
                "snapshot": str(snapshot), "repo_path": str(REPO), "source_config": config,
                "metadata_sha256": {str(source / "resolved_config.json"): sha256(source / "resolved_config.json")},
                "conditions": ["exposure", "shadow"], "pairs": pairs, "source_records": records,
                "categories": [{"id": 0, "name": "fixture"}]}
    atomic_json(prepared / "manifest.json", manifest)
    selection = root / "selection.json"
    atomic_json(selection, {"schema_version": 1, "reviewed": True,
                           "manifest_sha256": sha256(prepared / "manifest.json"),
                           "pair_ids": [pair["pair_id"] for pair in pairs]})
    return source, prepared, selection


def metadata(method):
    return {"method": method, "fixture": True,
            "output_kind": "native_mask" if method in runner.NATIVE_METHODS else "score"}


class FakeFactory:
    def __init__(self, fail=None, bad=False, interrupt=False):
        self.calls, self.activations, self.releases = [], [], 0
        self.fail, self.bad, self.interrupt = fail, bad, interrupt

    def __call__(self, **kwargs):
        owner = self

        class FakePool:
            stderr_path = None
            process = None
            last_worker_retained = False

            def activate(self, method, options):
                owner.activations.append((method, copy.deepcopy(options)))
                return metadata(method)

            def score(self, method, options, reference, source, support):
                # Strict method signature means GT/selection cannot be passed here.
                owner.calls.append((method, reference.copy(), source.copy(), support.copy()))
                if owner.interrupt:
                    owner.interrupt = False
                    raise KeyboardInterrupt()
                if owner.fail == method:
                    owner.fail = None
                    self.last_worker_retained = True
                    raise RuntimeError("Inference worker failed during score: " + runner.RECOVERABLE_SCORE_ERROR + "; stderr log: fixture")
                scores = np.full(support.shape, .25, np.float32)
                native = np.indices(support.shape).sum(axis=0) % 2 == 0
                if method in runner.NATIVE_METHODS:
                    scores = native.astype(np.float32)
                scores[~support] = np.nan
                if owner.bad:
                    scores[support] = np.nan
                result = {"scores": scores, "metadata": metadata(method)}
                if method in runner.NATIVE_METHODS:
                    result["native_prediction"] = native
                return result

            def release(self):
                owner.releases += 1

        return FakePool()


class RobustnessRunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source, self.prepared, self.selection = fixture(self.root)
        self.out = self.root / "output"
        self.silent = contextlib.redirect_stdout(io.StringIO())
        self.silent.__enter__()
        self.gpu = patch.object(runner, "_snapshot_gpu")
        self.gpu.start()

    def tearDown(self):
        self.gpu.stop()
        self.silent.__exit__(None, None, None)
        self.temp.cleanup()

    def execute(self, factory, **kwargs):
        return runner.run(self.prepared, self.selection, self.out, methods=["rgb_diff", "geoscd"],
                          pool_factory=factory, **kwargs)

    def test_full_run_native_reuse_gt_isolation_and_resume(self):
        source_before = {str(p): sha256(p) for p in self.source.rglob("*") if p.is_file()}
        factory = FakeFactory()
        summary = self.execute(factory)
        self.assertEqual(summary["completed"], 20)
        self.assertEqual(len(factory.calls), 18)
        self.assertEqual([x[0] for x in factory.activations], ["rgb_diff", "geoscd"])
        self.assertEqual(factory.releases, 2)
        rows = summary["results"]
        h0 = next(r for r in rows if r["hypothesis"] == "H0")
        with np.load(self.out / h0["artifact_path"]) as arrays:
            self.assertTrue(np.all(arrays["labels"][arrays["support"]] == 0))
            np.testing.assert_array_equal(arrays["reference_bits"], arrays["source_bits"])
            self.assertTrue(np.all(arrays["reference"] == 101))
        h1 = next(r for r in rows if r["hypothesis"] == "H1" and r["condition"] == "original")
        self.assertEqual(h1["origin"], "reused_source")
        with np.load(self.out / h1["artifact_path"]) as arrays:
            self.assertEqual(arrays["labels"][0, 0], 1)
        factory2 = FakeFactory()
        summary2 = self.execute(factory2, resume=True)
        self.assertEqual(summary2["completed"], 20)
        self.assertEqual(factory2.calls, [])
        self.assertEqual(len(list((self.out / "attempts").glob("*.json"))), 20)
        self.assertEqual(source_before, {str(p): sha256(p) for p in self.source.rglob("*") if p.is_file()})

    def test_recoverable_geoscd_failure_retry_only_one_task(self):
        factory = FakeFactory(fail="geoscd")
        summary = self.execute(factory)
        self.assertEqual((summary["completed"], summary["failed"]), (19, 1))
        self.assertEqual([x[0] for x in factory.activations], ["rgb_diff", "geoscd"])
        failing = next(r for r in summary["results"] if r["status"] == "failed")
        self.assertNotIn("artifact_path", failing)
        self.assertFalse((self.out / "maps" / f"{failing['unit_id']}.npz").exists())
        skipped = FakeFactory()
        self.assertEqual(self.execute(skipped, resume=True)["failed"], 1)
        self.assertEqual(skipped.calls, [])
        retried = FakeFactory()
        self.assertEqual(self.execute(retried, resume=True, retry_failed=True)["completed"], 20)
        self.assertEqual(len(retried.calls), 1)
        self.assertEqual(len(list((self.out / "attempts").glob(f"{failing['unit_id']}-*.json"))), 2)

    def test_selection_change_and_unreviewed_selection_rejected(self):
        self.execute(FakeFactory())
        value = read_json(self.selection)
        value["pair_ids"] = ["pair-2"]
        atomic_json(self.selection, value)
        with self.assertRaisesRegex(ValueError, "контракт"):
            self.execute(FakeFactory(), resume=True)
        value["reviewed"] = False
        atomic_json(self.selection, value)
        with self.assertRaisesRegex(ValueError, "визуально"):
            self.execute(FakeFactory(), resume=True)

    def test_modified_artifact_fails_before_model_loading(self):
        manifest = read_json(self.prepared / "manifest.json")
        path = self.prepared / manifest["pairs"][0]["artifact_path"]
        path.write_bytes(b"modified")
        factory = FakeFactory()
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            self.execute(factory)
        self.assertEqual(factory.activations, [])

    def test_missing_gt_array_is_rejected_before_model_loading(self):
        manifest = read_json(self.prepared / "manifest.json")
        pair = manifest["pairs"][0]
        path = self.prepared / pair["artifact_path"]
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files if name != "labels"}
        atomic_npz(path, arrays)
        pair["artifact_sha256"] = sha256(path)
        atomic_json(self.prepared / "manifest.json", manifest)
        selection = read_json(self.selection)
        selection["manifest_sha256"] = sha256(self.prepared / "manifest.json")
        atomic_json(self.selection, selection)
        factory = FakeFactory()
        with self.assertRaisesRegex(ValueError, "missing required arrays"):
            self.execute(factory)
        self.assertEqual(factory.activations, [])

    def test_geoscd_overlay_reuses_only_verified_original(self):
        overlay = self.root / "geo"
        (overlay / "units").mkdir(parents=True)
        (overlay / "maps").mkdir()
        atomic_json(overlay / "run.json", {"contract": {"source_run": str(self.source)}})
        manifest = read_json(self.prepared / "manifest.json")
        original = manifest["source_records"][0]
        with np.load(self.source / original["artifact_path"], allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        arrays["native_prediction"] = np.ones(arrays["support"].shape, bool)
        arrays["scores"] = np.where(arrays["support"], 1, np.nan).astype(np.float32)
        path = overlay / "maps" / "geo.npz"
        atomic_npz(path, arrays)
        record = {**original, "unit_id": "geo", "method": "geoscd", "artifact_path": "maps/geo.npz",
                  "artifact_sha256": sha256(path), "method_metadata": metadata("geoscd")}
        atomic_json(overlay / "units" / "geo.json", record)
        factory = FakeFactory()
        summary = self.execute(factory, geoscd_run=overlay)
        self.assertEqual(len(factory.calls), 17)
        self.assertEqual(sum(row.get("origin") == "reused_geoscd" for row in summary["results"]), 1)
        # Mutated provenance cannot be reused or bypassed by silently recomputing.
        record["method_metadata"]["fixture"] = False
        atomic_json(overlay / "units" / "geo.json", record)
        self.out = self.root / "out-mutated"
        with self.assertRaisesRegex(ValueError, "происхождение"):
            self.execute(FakeFactory(), geoscd_run=overlay)

    def test_msdzip_uses_recorded_checkpoint_and_dataset_fingerprint(self):
        checkpoint = self.root / "abs.pt"
        checkpoint.write_bytes(b"never loaded in CPU fixture")
        provenance = {**metadata("msdzip_abs"), "checkpoint_path": str(checkpoint),
                      "checkpoint_sha256": sha256(checkpoint), "checkpoint_dataset_verified": True,
                      "input_sha256": {"parent_run": "frozen-dataset"}}
        atomic_json(self.source / "method_provenance" / "full_msdzip_abs.json", provenance)
        manifest = read_json(self.prepared / "manifest.json")
        contract = runner._method_contract("msdzip_abs", manifest, self.source, None)
        self.assertEqual(contract["options"]["checkpoint_path"], str(checkpoint))
        self.assertEqual(contract["options"]["dataset_fingerprint"], provenance["input_sha256"])
        checkpoint.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "отсутствует или изменился"):
            runner._method_contract("msdzip_abs", manifest, self.source, None)

    def test_invalid_scores_fail_method_not_zero_and_interrupt_preserves_cache(self):
        summary = self.execute(FakeFactory(bad=True))
        self.assertEqual(summary["status"], "completed_with_failures")
        self.assertTrue(summary["method_failures"])
        self.assertTrue(summary["unprocessed"] > 0)
        # A distinct output can be resumed after SIGINT without redoing committed maps.
        self.out = self.root / "interrupted"
        summary = self.execute(FakeFactory(interrupt=True))
        self.assertEqual(summary["status"], "interrupted")
        self.assertEqual(summary["completed"], 1)
        summary = self.execute(FakeFactory(), resume=True)
        self.assertEqual(summary["completed"], 20)

    def test_missing_msdzip_checkpoint_rejected_before_gpu(self):
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            runner.run(self.prepared, self.selection, self.out, methods=["msdzip_abs"], pool_factory=FakeFactory())

    def test_completed_map_corruption_is_not_silently_recomputed(self):
        summary = self.execute(FakeFactory())
        path = self.out / summary["results"][0]["artifact_path"]
        path.write_bytes(b"corrupt")
        factory = FakeFactory()
        with self.assertRaisesRegex(RuntimeError, "сохранённый результат"):
            self.execute(factory, resume=True)
        self.assertEqual(factory.calls, [])

    def test_real_rgb_worker_end_to_end_without_models_or_gpu(self):
        manifest = read_json(self.prepared / "manifest.json")
        manifest["source_records"] = []
        atomic_json(self.prepared / "manifest.json", manifest)
        selection = read_json(self.selection)
        selection.update(manifest_sha256=sha256(self.prepared / "manifest.json"), pair_ids=["pair-1"])
        atomic_json(self.selection, selection)
        atomic_json(self.source / "method_provenance" / "full_rgb_diff.json",
                    {"method": "rgb_diff", "output_kind": "score"})
        summary = runner.run(self.prepared, self.selection, self.out, methods=["rgb_diff"])
        self.assertEqual(summary["completed"], 5)
        self.assertEqual(summary["status"], "completed")
        row = next(row for row in summary["results"] if row["hypothesis"] == "H0" and row["condition"] == "exposure")
        with np.load(self.out / row["artifact_path"], allow_pickle=False) as arrays:
            np.testing.assert_allclose(arrays["scores"][arrays["support"]], 25/255, rtol=1e-6)


class PairRunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.controls = self.root / "controls"
        self.passport = self.controls / "fixture/x1-passport.json"

    def test_cli_parity_and_frozen_controls(self):
        matrix = runner.controls(self.controls, synthetic=True)
        local = self.controls / "fixture/local"
        before = tree_hashes(self.controls)
        routes = {
            "local": ["--prepared", str(local), "--selection",
                      str(local / "reviewed_selection.json"), "--pair-id", "local-A"],
            "x1": ["--passport", str(self.passport), "--pair-id", "pair-A"],
        }
        inputs = {}
        for route, args in routes.items():
            out = self.root / route
            with patch("facade_change.methods.registry.make_method", wraps=make_method) as factory:
                real_robustness.main(["score-pair", *args, "--fixture-run", str(self.controls),
                                      "--out", str(out)])
            self.assertEqual([call.args for call in factory.call_args_list],
                             [("rgb_diff",), ("ssim",)])
            summary = read_json(out / "summary.json")
            run = read_json(out / "run.json")
            contract = read_json(out / "experiment_contract.json")
            self.assertEqual((run["run_id"], run["status"]), (route, "completed"))
            self.assertEqual(run["artifact_sha256"]["summary.json"], sha256(out / "summary.json"))
            self.assertTrue(contract["inputs"] and contract["code_sha256"])
            self.assertTrue(run["config_sha256"])
            self.assertEqual(summary["visibility"], "unknown")
            self.assertIsNone(summary["official_score"])
            self.assertEqual(summary["mode"], route)
            if route == "x1":
                self.assertFalse(summary["x1"]["real_run_ready"])
                self.assertNotIn("building_id", summary["pair"])
                self.assertIn("visibility", summary["x1"]["unknown_fields"])
            self.assertEqual(len(summary["per_pair"]), 2)
            for row in summary["per_pair"]:
                method = row["method"]
                self.assertEqual((row["operator"], row["threshold"], row["fpr_target"]),
                                 (">", 0., .05))
                origin = next(c for c in matrix["calibration"] if c["method"] == method)
                self.assertEqual([row["calibration_unit_id"]], origin["source_unit_ids"])
                self.assertEqual(row["valid_pixels"], 383)
                expected = (4, 0, 0, 379) if method == "rgb_diff" else (4, 116, 0, 263)
                self.assertEqual(tuple(row[k] for k in ("tp", "fp", "fn", "tn")), expected)
                with np.load(out / row["artifact_path"], allow_pickle=False) as data:
                    self.assertNotIn("true_visibility", data)
                    self.assertEqual(data["reference"][3, 14].tolist(), [126, 36, 17])
                    self.assertEqual(data["source"][3, 14].tolist(), [255, 255, 255])
                    self.assertTrue(data["method_support"].all())
                    np.testing.assert_array_equal(np.argwhere(~data["evaluable"]), [[1, 2]])
                    np.testing.assert_array_equal(np.argwhere(data["labels"] == 1),
                                                  [[3, 14], [3, 15], [4, 14], [4, 15]])
                    predicted = np.zeros((16, 24), bool)
                    if method == "rgb_diff":
                        predicted[3:5, 14:16] = True
                    else:  # Radius 5 around the changed pixels, clipped at the top.
                        predicted[:10, 9:21] = True
                    np.testing.assert_array_equal(data["prediction"], predicted)
                    if route == "local":
                        inputs[method] = dict(data)
                    else:
                        self.assertEqual(data["raw_labels"][1, 2], 7)
                        for k in ("scores", "support", "evaluable", "labels", "prediction"):
                            np.testing.assert_array_equal(inputs[method][k], data[k])
        self.assertEqual(tree_hashes(self.controls), before)
        with self.assertRaises(FileExistsError):
            runner.score_pair(out, passport=self.passport, pair_id="pair-A",
                              fixture_run=self.controls)

    def test_prepared_val_without_authorised_threshold_and_ignored_transition(self):
        run, snapshot, adapter, *_ = prepare_fixture(self.root)
        prepared = self.root / "prepared"
        manifest = prep.prepare(run, snapshot, prepared, input_adapter=adapter)
        chosen = [manifest["pairs"][i]["pair_id"] for i in (0, 2)]
        selection = self.root / "selection.json"
        atomic_json(selection, dict(schema_version=1, reviewed=True, pair_ids=chosen,
                                    manifest_sha256=sha256(prepared / "manifest.json")))
        for i, pair_id in enumerate(chosen):
            out = self.root / pair_id
            real_robustness.main(["score-pair", "--prepared", str(prepared),
                                  "--selection", str(selection), "--pair-id", pair_id,
                                  "--out", str(out)])
            result = read_json(out / "summary.json")
            self.assertEqual(result["pair"]["building_id"], "A")
            self.assertEqual(result["pair"]["split"], "val")
            self.assertEqual(result["status"], "completed_with_failures" if i else "completed")
            for row in result["per_pair"]:
                self.assertIsNone(row["threshold"])
                self.assertFalse({"tp", "fp", "fn", "tn", "operator"} & row.keys())
                with np.load(out / row["artifact_path"]) as data:
                    self.assertNotIn("prediction", data)
                    self.assertTrue(np.isfinite(data["scores"][data["support"]]).all())
                    self.assertTrue(np.isnan(data["scores"][:, -1]).all())
                    self.assertEqual(int(data["evaluable"].sum()), 0 if i else 84)
                if i:
                    self.assertEqual(row["reason"], "empty_evaluation_support")
                    self.assertIsNone(row["average_precision"])
                else:
                    self.assertEqual(row["threshold_reason"], "no_authorised_frozen_threshold")
                    self.assertIsNotNone(row["average_precision"])
        with self.assertRaisesRegex(ValueError, "domain"):
            runner.score_pair(self.root / "reject", prepared=prepared, selection=selection,
                              pair_id=chosen[0], fixture_run=self.controls)

    def test_external_failures_precede_scoring_even_with_a_valid_list_hash(self):
        runner.controls(self.controls, synthetic=True)
        doc = read_json(self.passport)
        directory = self.root / "assets"
        x1 = importlib.import_module("scripts.real_eval.2026-12-16_x1_pair")
        path = x1.write_fixture(directory)
        split = directory / "train.txt"
        split.write_text("unrelated-pair\n")
        evidence = dict(split="train", path=split.name, sha256=sha256(split))
        protocol = dict(doc["protocol"], license_confirmed=True, official_split=evidence)
        for case, fields in [
                ("test", dict(split="test")), ("val", dict(split="val")),
                ("codes", dict(mask_codes=dict(stable=[0], change=[255], ignore=[3]))),
                ("hash", dict(labels=dict(doc["labels"], sha256="0" * 64))),
                ("real", dict(dataset="VL-CMU-CD", protocol=protocol)),
                ("spoof", dict(dataset="PSCD", protocol=protocol))]:
            atomic_json(path, dict(doc, **fields))
            out = self.root / case
            with self.subTest(case=case), patch(
                    "facade_change.methods.registry.make_method", side_effect=AssertionError
            ), self.assertRaises(ValueError):
                runner.score_pair(out, pair_id="pair-A", passport=path,
                                  fixture_run=None if case == "real" else self.controls)
            run = read_json(out / "run.json")
            self.assertEqual(run["status"], "failed")
            self.assertTrue(run["inputs"] and run["code_sha256"] and run["config_sha256"])
            if case == "real":
                self.assertIn("split_membership_unverified", run["error"])
            self.assertFalse((out / "maps").exists())

    def test_rehashed_rgb_and_changed_calibration_are_rejected(self):
        runner.controls(self.controls, synthetic=True)
        doc = read_json(self.passport)
        a = self.passport.parent / "a.png"
        original = a.read_bytes()
        a.write_bytes((a.parent / "b.png").read_bytes())
        changed = copy.deepcopy(doc)
        changed["observations"][0]["sha256"] = sha256(a)
        atomic_json(self.passport, changed)
        with self.assertRaisesRegex(ValueError, "synthetic fixture"):
            runner.score_pair(self.root / "rehash", pair_id="pair-A", passport=self.passport,
                              fixture_run=self.controls)
        a.write_bytes(original)
        atomic_json(self.passport, doc)
        atomic_json(self.controls / "thresholds.json", [])
        with self.assertRaisesRegex(ValueError, "Hash mismatch"):
            runner.score_pair(self.root / "changed", pair_id="pair-A", passport=self.passport,
                              fixture_run=self.controls)

    def test_training_or_disturbed_map_cannot_supply_a_threshold(self):
        controls = runner.controls(self.controls, synthetic=True)
        thresholds = controls["calibration"]
        row = next(r for r in controls["per_pair"] if r["hypothesis"] == "H0"
                   and r["method"] == thresholds[0]["method"] and r["condition"] == "shadow")
        thresholds[0]["source_unit_ids"] = [row["unit_id"]]
        path = self.controls / "thresholds.json"
        atomic_json(path, thresholds)
        run = read_json(self.controls / "run.json")
        run["artifact_sha256"][path.name] = sha256(path)
        atomic_json(self.controls / "run.json", run)
        with self.assertRaisesRegex(ValueError, "Invalid frozen synthetic control"):
            runner.score_pair(self.root / "disturbed", pair_id="pair-A", passport=self.passport,
                              fixture_run=self.controls)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional torch dependency is unavailable")
class LayerRunTests(unittest.TestCase):
    weights = (.125, .125, .25, .5)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.controls = self.root / "controls"
        self.out = self.root / "layers"

    def test_mean_pixel_rounding_and_input_identity(self):
        support = np.array([[True, True, False]])
        row = dict(pair_id="A", run_id="test", condition="shift_0", extraction_id="one",
                   input_sha256="rgb-and-support", padding={}, patch_grid_hw=[1, 1])
        half_eps = np.finfo(np.float32).eps / 2
        sources = [
            (dict(row, block_index=i, variant=f"block_{i}"), np.array([[a, b, np.nan]], "f4"))
            for i, a, b in zip((2, 5, 8, 11), (0, .25, .5, 1), (1, half_eps, half_eps, 0))
        ]
        scores = runner._mean_scores(sources, row, support)
        self.assertEqual(scores.dtype, np.float32)
        self.assertEqual(scores[0, 0], .4375)
        # Both half-epsilons would be lost by sequential float32 additions to 1.
        self.assertEqual(scores[0, 1], (1 + 2 * half_eps) / 4)
        self.assertTrue(np.isnan(scores[0, 2]))
        weighted = dict(row, **runner._weighted_spec(self.weights))
        self.assertEqual(runner._mean_scores(sources, weighted, support)[0, 0], .65625)
        quarters = dict(row, **runner._weighted_spec([.25] * 4))
        final = dict(row, **runner._weighted_spec([0, 0, 0, 1]))
        np.testing.assert_array_equal(runner._mean_scores(sources, quarters, support), scores)
        np.testing.assert_array_equal(runner._mean_scores(sources, final, support), sources[-1][1])
        # Forming these products in float32 would give 0.10000001.
        decimal = dict(row, **runner._weighted_spec([.1, .2, .3, .4]))
        constant = [(unit, np.where(support, .1, np.nan).astype("f4")) for unit, _ in sources]
        self.assertEqual(runner._mean_scores(constant, decimal, support)[0, 0], np.float32(.1))
        with self.assertRaisesRegex(ValueError, "specification"):
            runner._mean_scores(sources, dict(weighted, weights=quarters["weights"]), support)
        with self.assertRaisesRegex(ValueError, "identity"):
            bad = dict(sources[0][0], variant="block_5")
            runner._mean_scores([(bad, sources[0][1]), *sources[1:]], final, support)
        for key in row:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "identity"):
                runner._mean_scores(sources, {**row, key: "different"}, support)
        for invalid in (sources[:-1], sources[::-1]):
            with self.assertRaisesRegex(ValueError, "order"):
                runner._mean_scores(invalid, row, support)
        for invalid in (np.zeros((1, 2), "f4"), np.array([[0, np.inf, np.nan]], "f4")):
            with self.assertRaisesRegex(ValueError, "support"):
                runner._mean_scores([(sources[0][0], invalid), *sources[1:]], row, support)

    def test_layer_weights_rejected_before_scoring_and_never_rescaled(self):
        close = [.125, .125, .25, .5 + 5e-13]
        spec = runner._weighted_spec(close)
        self.assertEqual(spec["weights"], close)
        self.assertNotEqual(spec["variant"], runner._weighted_spec(self.weights)["variant"])
        invalid = ([], [1, 0, 0], [1, 0, 0, 0, 0], [0, -.1, .2, .9],
                   [0, 0, 0, np.inf], [np.nan, 0, 0, 1], [.25] * 3 + [.25000000001])
        with patch.object(runner, "_cpu_run", side_effect=AssertionError):
            for values in invalid:
                with self.subTest(values=values), self.assertRaises(runner.LayerWeightError):
                    runner.compare_layers(self.out, controls_run=self.controls,
                                          layer_weights=values)
            flag = ["--layer-weights", "1", "0", "0", "0"]
            for args in [flag * 2, *[["--layer-weights", *map(str, v)] for v in invalid]]:
                with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit):
                    real_robustness.main(["compare-layers", "--controls-run", str(self.controls),
                                          "--out", str(self.out), *args])
        self.assertFalse(self.out.exists())

    def test_layer_head_rejects_unknown_or_repeated_selections_before_scoring(self):
        with patch.object(runner, "_cpu_run", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "layer-head"):
                runner.compare_layers(self.out, controls_run=self.controls, layer_head="other")
            for flags in (["--layer-head", "other"], ["--layer-head", "diagnostic"] * 2):
                with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit):
                    real_robustness.main(["compare-layers", "--controls-run", str(self.controls),
                                          "--out", str(self.out), *flags])
        self.assertFalse(self.out.exists())

    def test_head_logits_gradients_and_fixed_parameters(self):
        import torch

        head = runner._diagnostic_head()
        pixels = torch.tensor([[0., .25, .5, 1.], [1., .25, .5, 0.]])
        x = pixels.T.reshape(1, 4, 1, 2)
        self.assertEqual(x.mean(dim=1).tolist(), [[[.4375, .4375]]])
        self.assertEqual(sum(p.numel() for p in head.parameters()), 13)
        before = [p.detach().numpy().tobytes() for p in head.parameters()]
        self.assertEqual(head.logits(x).flatten().tolist(), [1., -1.])
        scores = head(x).flatten()
        np.testing.assert_allclose(scores.detach().numpy(), [.73105858, .26894142], atol=1e-7)
        scores[0].backward()
        for p in head.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertTrue(p.grad.any())
        self.assertAlmostEqual(head.output.bias.grad.item(), .19661193, places=7)
        self.assertEqual([p.detach().numpy().tobytes() for p in head.parameters()], before)

    def test_head_checks_order_parameters_and_support_without_clipping(self):
        import torch

        head = runner._diagnostic_head()
        support = np.array([[True, False]])
        identity = dict(pair_id="A", run_id="test", condition="shift_0", extraction_id="one",
                        input_sha256="rgb-and-support", padding={}, patch_grid_hw=[1, 1])
        row = dict(identity, **runner._head_spec())
        sources = [(dict(identity, block_index=i, variant=f"block_{i}"),
                    np.array([[x, np.nan]], "f4"))
                   for i, x in zip((2, 5, 8, 11), (0, .25, .5, 1))]
        with patch.object(head, "forward", wraps=head.forward) as forward:
            scores = runner._head_scores(sources, row, support, head)
            self.assertTrue(torch.isfinite(forward.call_args.args[0]).all())
        self.assertAlmostEqual(scores[0, 0], .73105858, places=7)
        self.assertTrue(np.isnan(scores[0, 1]))
        self.assertTrue(all(np.isnan(a[0, 1]) for _, a in sources))
        with self.assertRaisesRegex(ValueError, "order"):
            runner._head_scores(sources[::-1], row, support, head)
        with self.assertRaisesRegex(ValueError, "identity"):
            runner._head_scores(sources, dict(row, extraction_id="other"), support, head)
        with self.assertRaisesRegex(ValueError, "specification"):
            runner._head_scores(sources, dict(row, parameter_sha256="changed"), support, head)
        with patch.object(head.output, "bias", torch.nn.Parameter(torch.zeros(1))), \
                self.assertRaisesRegex(RuntimeError, "parameters changed"):
            runner._head_scores(sources, row, support, head)
        for value in (1.1, float("nan")):
            with patch.object(head, "forward", return_value=torch.full((1, 1, 1, 2), value)), \
                    self.assertRaisesRegex(ValueError, "diagnostic head"):
                runner._head_scores(sources, row, support, head)

    def test_mean_cli_reuses_maps_and_freezes_its_own_threshold(self):
        import torch

        runner.controls(self.controls, synthetic=True)
        before = tree_hashes(self.controls)
        plain = self.root / "plain"
        original = runner.compare_layers(plain, controls_run=self.controls)
        self.assertEqual(len(original["per_pair"]), 24)
        self.assertEqual(len(list((plain / "maps").glob("*.npz"))), 28)
        model = runner._layer_fixture_backbone()
        with patch.object(runner, "_layer_fixture_backbone", return_value=model), patch.object(
                model, "forward_features", wraps=model.forward_features) as forward:
            real_robustness.main(["compare-layers", "--include-mean",
                                  "--controls-run", str(self.controls), "--out", str(self.out)])
        self.assertEqual(forward.call_count, 14)
        self.assertEqual(tree_hashes(self.controls), before)
        summary = read_json(self.out / "summary.json")
        run = read_json(self.out / "run.json")
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["environment"]["torch_version"], torch.__version__)
        capability = getattr(getattr(torch.backends, "cpu", None), "get_cpu_capability", None)
        if capability:
            self.assertEqual(run["environment"]["torch_cpu_capability"], capability())
        self.assertEqual(summary["layers"], original["layers"])
        self.assertEqual(summary["parity"], original["parity"])
        self.assertEqual(len(summary["extractions"]), 7)
        self.assertEqual(len(summary["per_pair"]), 30)
        self.assertEqual(len(list((self.out / "maps").glob("*.npz"))), 35)
        frozen = read_json(self.out / "thresholds.json")
        self.assertEqual(frozen[:-1], read_json(plain / "thresholds.json"))
        mean = frozen[-1]
        self.assertEqual(mean["variant"], "mean_2_5_8_11")
        self.assertNotIn("block_index", mean)
        calibration_id, = mean["source_unit_ids"]
        choice, = mean["choices"]
        self.assertEqual(choice["fpr_target"], .05)
        self.assertLessEqual(choice["h0_pixel_fpr"], .05)
        calibration = read_json(self.out / "units" / f"{calibration_id}.json")
        self.assertEqual((calibration["split"], calibration["hypothesis"],
                          calibration["condition"]), ("val", "H0", "shift_0"))
        self.assertEqual(choice["h0_pixel_fpr"], calibration["fp"] / 1499)
        means = [r for r in summary["per_pair"] if r["variant"] == mean["variant"]]
        self.assertEqual(len(means), 6)
        for row in [calibration, *means]:
            self.assertEqual((row["operator"], row["threshold"], row["calibration_unit_id"]),
                             (">", choice["threshold"], calibration_id))
            self.assertNotIn("block_index", row)
            self.assertEqual(row["weights"], [.25] * 4)
            self.assertGreaterEqual(row["aggregation_seconds"], 0)
            self._check_saved_mean(row, plain)

    def _check_saved_mean(self, row, plain):
        blocks = []
        for unit_id in row["input_unit_ids"]:
            unit = read_json(self.out / "units" / f"{unit_id}.json")
            for key in ("pair_id", "condition", "input_sha256", "extraction_id", "padding"):
                self.assertEqual(unit[key], row[key])
            with np.load(self.out / unit["artifact_path"]) as data, np.load(
                    plain / unit["artifact_path"]) as baseline:
                np.testing.assert_array_equal(data["scores"], baseline["scores"])
                blocks.append((unit["block_index"], data["scores"]))
        self.assertEqual([index for index, _ in blocks], [2, 5, 8, 11])
        expected = np.mean([a for _, a in blocks], axis=0, dtype=np.float64).astype(np.float32)
        self._check_saved_scores(row, expected)

    def _check_saved_scores(self, row, expected, atol=0):
        with np.load(self.out / row["artifact_path"]) as data:
            scores, support = data["scores"], data["support"]
            self.assertEqual(scores.dtype, np.float32)
            np.testing.assert_allclose(scores, expected, rtol=0, atol=atol)
            np.testing.assert_array_equal(np.isfinite(scores), support)
            self.assertTrue(np.isnan(scores[~support]).all())
            self.assertEqual(row["scores_sha256"], hashlib.sha256(scores.tobytes()).hexdigest())
            self.assertEqual(row["support_sha256"], hashlib.sha256(support.tobytes()).hexdigest())
            hits = scores > np.float32(row["threshold"])
            np.testing.assert_array_equal(hits, data["prediction"])
            stable = data["labels"] == 0
            if row["cohort"] == "calibration":
                values = np.sort(scores[stable])
                self.assertEqual(values[-1 - int(.05 * len(values))], row["threshold"])
            self.assertEqual((row["fp"], row["negative_pixels"]),
                             (hits[stable].sum(), stable.sum()))
            self.assertEqual(row["fpr"], hits[stable].mean())
            if row["hypothesis"] == "H1":
                self.assertEqual(row["recall_small"], hits[10:12, 34:36].mean())
                self.assertIsNotNone(row["average_precision"])
            else:
                self.assertIsNone(row["recall_small"])
                self.assertIsNone(row["average_precision"])

    def test_weighted_cli_preserves_controls_and_freezes_one_independent_cutoff(self):
        runner.controls(self.controls, synthetic=True)
        before = tree_hashes(self.controls)
        mean = self.root / "mean"
        control = runner.compare_layers(mean, controls_run=self.controls, include_mean=True)
        original = tree_hashes(mean)
        model = runner._layer_fixture_backbone()
        with patch.object(runner, "_layer_fixture_backbone", return_value=model), patch.object(
                model, "forward_features", wraps=model.forward_features) as forward:
            real_robustness.main(["compare-layers", "--controls-run", str(self.controls),
                                  "--include-mean", "--layer-weights", *map(str, self.weights),
                                  "--out", str(self.out)])
        self.assertEqual(forward.call_count, 14)
        run = read_json(self.out / "run.json")
        summary = read_json(self.out / "summary.json")
        self.assertEqual(run["status"], "completed")
        self.assertEqual(summary["parity"], control["parity"])
        self.assertEqual(len(summary["extractions"]), 7)
        self.assertEqual(len(summary["per_pair"]), 36)
        self.assertEqual(len(list((self.out / "maps").glob("*.npz"))), 42)
        spec = run["config"]["weighted"]
        self.assertEqual(spec["weights"], list(self.weights))
        self.assertEqual(spec["input_blocks"], [2, 5, 8, 11])
        self.assertEqual(spec["weight_source"], "user_supplied")
        self.assertEqual(spec["weight_purpose"], "fixed_diagnostic")
        frozen = read_json(self.out / "thresholds.json")
        self.assertEqual(len(frozen), 6)
        self.assertEqual(frozen[:-1], read_json(mean / "thresholds.json"))
        for path in (mean / "maps").glob("*.npz"):
            with np.load(path) as a, np.load(self.out / "maps" / path.name) as b:
                np.testing.assert_array_equal(a["scores"], b["scores"])
                np.testing.assert_array_equal(a["prediction"], b["prediction"])
        weighted = frozen[-1]
        self.assertEqual(weighted["variant"], spec["variant"])
        source, = weighted["source_unit_ids"]
        calibration = read_json(self.out / "units" / f"{source}.json")
        self.assertEqual((calibration["split"], calibration["hypothesis"],
                          calibration["condition"]), ("val", "H0", "shift_0"))
        with np.load(self.out / calibration["artifact_path"], allow_pickle=False) as arrays:
            expected = runner._clean_calibration(calibration, arrays, .05)
        for key, value in expected.items():
            self.assertEqual(weighted[key], value, key)
        self.assertEqual(weighted["map_aggregation"], "weighted_sum")
        self.assertEqual(spec["aggregation"], "weighted_sum")
        self.assertNotIn("map_aggregation", spec)
        choice, = weighted["choices"]
        self.assertLessEqual(choice["h0_pixel_fpr"], .05)
        self.assertEqual(choice["h0_pixel_fpr"], calibration["fp"] / 1499)
        cases = [r for r in summary["per_pair"] if r["variant"] == spec["variant"]]
        self.assertEqual(len(cases), 6)
        for row in [calibration, *cases]:
            self.assertTrue(all(row[k] == v for k, v in spec.items()))
            self.assertEqual(row["torch_cpu_capability"],
                             run["environment"]["torch_cpu_capability"])
            self.assertGreaterEqual(row["aggregation_seconds"], 0)
            self.assertEqual((row["operator"], row["threshold"], row["calibration_unit_id"]),
                             (">", choice["threshold"], source))
            self._check_weighted_map(row)

        self._check_hidden_labels(frozen, layer_weights=self.weights)
        self.assertEqual(tree_hashes(self.controls), before)
        self.assertEqual(tree_hashes(mean), original)

    def _check_hidden_labels(self, frozen, **options):
        # Withhold only evaluation labels, after the unchanged inputs have been authenticated.
        score = runner._score_layers

        def unlabelled(store, scorer, meta, inputs, frozen, summary, **kwargs):
            if meta["cohort"] == "matrix":
                inputs = dict(inputs, labels=np.full_like(inputs["labels"], 255),
                              evaluable=np.zeros_like(inputs["support"]))
            score(store, scorer, meta, inputs, frozen, summary, **kwargs)

        hidden = self.root / "unlabelled"
        with patch.object(runner, "_score_layers", unlabelled):
            result = runner.compare_layers(hidden, controls_run=self.controls, **options)
        self.assertEqual(result["status"], "completed_with_failures")
        self.assertEqual(read_json(hidden / "thresholds.json"), frozen)
        self.assertEqual(len(result["per_pair"]), 6 * len(frozen))
        for row in result["per_pair"]:
            self.assertEqual(row["reason"], "empty_evaluation_support")
            path = row["artifact_path"]
            with np.load(hidden / path) as a, np.load(self.out / path) as b:
                np.testing.assert_array_equal(a["scores"], b["scores"])

    def _saved_blocks(self, row):
        maps = []
        for i, unit_id in enumerate(row["input_unit_ids"]):
            block = read_json(self.out / "units" / f"{unit_id}.json")
            self.assertEqual(block["block_index"], (2, 5, 8, 11)[i])
            self.assertEqual(block["extraction_id"], row["extraction_id"])
            path = self.out / block["artifact_path"]
            self.assertEqual(sha256(path), row["input_artifact_sha256"][i])
            with np.load(path) as data:
                maps.append(data["scores"])
                self.assertEqual(prep.array_sha256(maps[-1]), row["input_scores_sha256"][i])
        self.assertEqual(len(maps), 4)
        return np.asarray(maps, dtype=np.float64)

    def _check_weighted_map(self, row):
        # Independent binary-fraction calculation on the saved maps, no production reducer.
        a, b, c, d = self._saved_blocks(row)
        expected = ((a + b + 2 * c + 4 * d) / 8).astype(np.float32)
        self._check_saved_scores(row, expected)

    def test_head_cli_shared_extraction_frozen_threshold_and_saved_maps(self):
        runner.controls(self.controls, synthetic=True)
        parent = self.root / "weighted"
        runner.compare_layers(parent, controls_run=self.controls, layer_weights=self.weights)
        model = runner._layer_fixture_backbone()
        head = runner._diagnostic_head()
        before = [p.detach().numpy().tobytes() for p in head.parameters()]
        with patch.object(runner, "_layer_fixture_backbone", return_value=model), \
                patch.object(model, "forward_features", wraps=model.forward_features) as calls, \
                patch.object(runner, "_diagnostic_head", return_value=head), \
                patch.object(head, "forward", wraps=head.forward) as fusion:
            real_robustness.main(["compare-layers", "--controls-run", str(self.controls),
                                  "--layer-weights", *map(str, self.weights),
                                  "--layer-head", "diagnostic", "--out", str(self.out)])
        self.assertEqual((calls.call_count, fusion.call_count), (14, 7))
        self.assertEqual([p.detach().numpy().tobytes() for p in head.parameters()], before)
        run = read_json(self.out / "run.json")
        summary = read_json(self.out / "summary.json")
        spec = run["config"]["head"]
        self.assertEqual(run["status"], "completed")
        self.assertEqual(spec["purpose"], "fixed_diagnostic")
        self.assertEqual(spec["input_blocks"], [2, 5, 8, 11])
        values = np.array([0, -.5, -1, 0, 0, 1, 0, 1, 1, 0, -.75, 2, -1], dtype="<f4")
        self.assertEqual(spec["parameter_sha256"], hashlib.sha256(values.tobytes()).hexdigest())
        self.assertEqual(len(summary["extractions"]), 7)
        self.assertEqual(len(summary["per_pair"]), 42)
        self.assertEqual(len(list((self.out / "maps").glob("*.npz"))), 49)
        original = list((parent / "maps").glob("*.npz"))
        self.assertEqual(len(original), 42)
        for path in original:
            self.assertEqual(sha256(path), sha256(self.out / "maps" / path.name))
        frozen = read_json(self.out / "thresholds.json")
        self.assertEqual(len(frozen), 7)
        self.assertEqual(frozen[:-1], read_json(parent / "thresholds.json"))
        point = frozen[-1]
        self.assertEqual(point["aggregation"], "mean units within facade, then mean facades")
        self.assertEqual(point["map_aggregation"], "pointwise_head")
        self.assertEqual(point["variant"], spec["variant"])
        source, = point["source_unit_ids"]
        choice, = point["choices"]
        self.assertEqual(choice["fpr_target"], .05)
        calibration = read_json(self.out / "units" / f"{source}.json")
        self.assertEqual((calibration["split"], calibration["hypothesis"],
                          calibration["condition"]), ("val", "H0", "shift_0"))
        self.assertEqual(choice["h0_pixel_fpr"], calibration["fp"] / 1499)
        rows = [r for r in summary["per_pair"] if r["variant"] == point["variant"]]
        self.assertEqual(len(rows), 6)
        for row in [calibration, *rows]:
            self.assertTrue(all(row[k] == v for k, v in spec.items()))
            self.assertEqual(row["torch_cpu_capability"],
                             run["environment"]["torch_cpu_capability"])
            self.assertGreaterEqual(row["head_seconds"], 0)
            self.assertEqual((row["operator"], row["threshold"], row["calibration_unit_id"]),
                             (">", choice["threshold"], source))
            a, b, c, d = self._saved_blocks(row)
            z = 2 * np.maximum(0, d - a) - np.maximum(0, b + c - .5) - .75
            self._check_saved_scores(row, 1 / (1 + np.exp(-z)), atol=1e-6)
            if row["hypothesis"] == "H1":
                with np.load(self.out / row["artifact_path"]) as data:
                    known = data["labels"] != 255
                    x, y = data["scores"][known], data["labels"][known]
                # Each positive gets the precision at the end of its entire tie group.
                ap = np.mean([y[x >= value].mean() for value in x[y == 1]])
                self.assertAlmostEqual(row["average_precision"], ap)
        self._check_hidden_labels(frozen, layer_weights=self.weights, layer_head="diagnostic")

    def _mock_condition_pair(self):
        import torch

        source, snapshot, adapter, *_ = prepare_fixture(self.root)
        args = self._local_baseline("reviewed", source, snapshot, adapter)
        model = runner._layer_fixture_backbone()
        model.register_buffer("fixture", torch.ones(1))
        args["source_root"].mkdir()
        (args["source_root"] / "hubconf.py").write_text("# offline mock")
        torch.save(model.state_dict(), args["checkpoint_path"])
        args.update(include_mean=True, layer_weights=self.weights, layer_head="diagnostic")
        return args, model

    def test_all_conditions_mocked_local_no_cutoffs(self):
        args, model = self._mock_condition_pair()
        before = tree_hashes(args["pair_run"])
        clean = self.root / "clean"
        with patch("torch.hub.load", return_value=model):
            single = runner.compare_layers(clean, **args)
            with patch.object(model, "forward_features", wraps=model.forward_features) as calls, \
                    contextlib.redirect_stdout(io.StringIO()):
                real_robustness.main([
                    "compare-layers", "--pair-run", str(args["pair_run"]),
                    "--pair-id", args["pair_id"], "--source-root", str(args["source_root"]),
                    "--checkpoint-path", str(args["checkpoint_path"]), "--all-conditions",
                    "--include-mean", "--layer-weights", *map(str, self.weights),
                    "--layer-head", "diagnostic", "--out", str(self.out)])
                summary = read_json(self.out / "summary.json")
        self.assertEqual(calls.call_count, 20)
        self.assertEqual(summary["status"], "completed")
        self.assertIs(summary["substitute"], False)
        self.assertEqual(summary["mode"], "local")
        self.assertEqual(summary["work"]["reused_baselines"], 2)
        self.assertEqual(len(summary["per_pair"]), 90)
        self.assertEqual(summary["calibration"], [])
        self.assertFalse((self.out / "thresholds.json").exists())
        contract = read_json(self.out / "experiment_contract.json")
        self.assertEqual(contract["model"]["checkpoint"]["sha256"],
                         sha256(args["checkpoint_path"]))
        self.assertEqual(contract["model"]["checkpoint_loading"], "weights_only")
        paths = {r["variant"]: clean / r["artifact_path"] for r in single["per_pair"]}
        paths.update({r["method"]: args["pair_run"] / r["artifact_path"]
                      for r in single["baselines"]})
        with np.load(paths["rgb_diff"]) as saved:
            joint, labels, source = saved["support"], saved["labels"], saved["source"]
        for row in summary["per_pair"]:
            self.assertIsNone(row["threshold"])
            self.assertEqual(row["threshold_reason"], "no_authorised_frozen_threshold")
            self.assertEqual(row["support_policy"], "joint_intersection_shifted_joint")
            self.assertFalse({"hypothesis", "small_pixels", "recall_small", "operator",
                              "fp", "tp", "tn", "fn", "fpr"} & row.keys())
            self.assertIsNone(row["visible_pixels"])
            with np.load(row["score_path"]) as data:
                self.assertFalse({"small_change", "true_visibility", "reference_opaque",
                                  "source_opaque", "prediction"} & set(data))
                g = joint
                if row["condition"].startswith("shift_"):
                    dx = row["nuisance_parameters"]["dx"]
                    shifted = np.zeros_like(joint)
                    shifted[:, dx:] = joint[:, :joint.shape[1] - dx]
                    g = joint & shifted
                    np.testing.assert_array_equal(data["source"][:, dx:],
                                                  source[:, :joint.shape[1] - dx])
                np.testing.assert_array_equal(data["support"], g)
                if row["condition"] == "shift_0":
                    with np.load(paths[row["variant"]]) as original:
                        for key in ("scores", "labels", "method_support", "evaluable"):
                            np.testing.assert_array_equal(data[key], original[key])
                # Verified score-pair archives predate the introduced occlusion mask.
                occluded = (np.zeros_like(joint) if row.get("reused")
                            else data["synthetic_occlusion"])
                self.assertEqual(occluded.any(), row["condition"] == "occlusion")
                valid = g & (labels != 255) & ~occluded
                np.testing.assert_array_equal(data["evaluable"], valid)
                np.testing.assert_array_equal(data["labels"], np.where(valid, labels, 255))
                x = data["scores"][valid & (labels == 0)]
                self.assertEqual(row["stable_scores"]["p95"], np.quantile(x, .95))
                self.assertEqual(row["average_precision"] is None,
                                 not (valid & (labels == 1)).any())
        self.assertEqual(tree_hashes(args["pair_run"]), before)
        with patch("torch.hub.load", return_value=model), \
                patch("facade_change.methods.dinov2._checkpoint",
                      return_value=(model.state_dict(), "unverified")), \
                patch.object(model, "forward_features", side_effect=AssertionError), \
                self.assertRaisesRegex(ValueError, "Unverified local DINOv2 loader"):
            runner.compare_layers(self.root / "unsafe", all_conditions=True, **args)

    def _matrix_cli(self, out, controls=None):
        with contextlib.redirect_stdout(io.StringIO()):
            real_robustness.main([
                "compare-layers", "--controls-run", str(controls or self.controls),
                "--all-conditions", "--include-mean", "--layer-weights", *map(str, self.weights),
                "--layer-head", "diagnostic", "--out", str(out)])

    def test_all_conditions_matrix_and_unchanged_subset(self):
        import csv

        runner.controls(self.controls, synthetic=True)
        original = tree_hashes(self.controls)
        subset = self.root / "subset"
        old = runner.compare_layers(subset, controls_run=self.controls, layer_weights=self.weights,
                                    layer_head="diagnostic")
        self.assertEqual({r["condition"] for r in old["per_pair"]},
                         {"shift_0", "shift_1", "shadow"})
        self.assertEqual(len(old["per_pair"]), 42)
        model = runner._layer_fixture_backbone()
        score, save = runner._score_layers, runner._save_layer

        def blind(store, scorer, meta, inputs, *args, **kwargs):
            # Withhold all annotations from extraction and fusion. Reattach only for evaluation.
            def evaluate(owner, method, row, spec, arrays, *rest):
                return save(owner, method, row, spec, dict(inputs, **arrays), *rest)

            with patch.object(runner, "_save_layer", evaluate):
                rgb = {k: inputs[k] for k in ("reference", "source", "support")}
                score(store, scorer, meta, rgb, *args, **kwargs)

        with patch.object(runner, "_layer_fixture_backbone", return_value=model), \
                patch.object(model, "forward_features", wraps=model.forward_features) as forward, \
                patch.object(runner, "_score_layers", blind), \
                patch.object(runner, "_clean_calibration",
                             wraps=runner._clean_calibration) as calibrate:
            self._matrix_cli(self.out)
        self.assertEqual((forward.call_count, calibrate.call_count), (42, 7))
        result = read_json(self.out / "summary.json")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["visibility"], "known_per_condition")
        self.assertEqual(result["matched"]["building_count"], 1)
        self.assertEqual(result["matched"]["case_count"], 20)
        self.assertEqual(result["work"]["reused_baselines"], 40)
        self.assertEqual(len(result["extractions"]), 21)
        self.assertEqual(len(result["calibration"]), 9)
        for unit in result["calibration"]:
            self.assertEqual((unit["split"], unit["hypothesis"], unit["condition"]),
                             ("val", "H0", "shift_0"))
            self.assertEqual(sha256(unit["score_path"]), unit["artifact_sha256"])
        frozen = read_json(self.out / "thresholds.json")
        self.assertEqual(frozen[2:], read_json(subset / "thresholds.json"))
        self.assertEqual([r["choices"] for r in frozen[:2]],
                         [r["choices"] for r in read_json(self.controls / "thresholds.json")])
        points = {r["variant"]: r for r in frozen}
        rows = result["per_pair"]
        with (self.out / "per_pair.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 180)
        expected = {(h, s["id"], v) for h in ("H0", "H1") for s in prep.CONTROL_SPECS
                    for v in result["variants"]}
        self.assertEqual(len(rows), 180)
        self.assertEqual({(r["hypothesis"], r["condition"], r["variant"]) for r in rows}, expected)
        shared = {r["unit_id"]: r for r in old["per_pair"]}
        counts = {"shift_0": (1500, 1500, 1499, 1392, 107, 4),
                  "shift_1": (1468, 1468, 1467, 1360, 107, 4),
                  "occlusion": (1500, 1338, 1337, 1234, 103, 0)}
        for row in rows:
            self.assertEqual(row["cohort"], "matrix")
            point = points[row["variant"]]
            self.assertEqual(row["calibration_unit_id"], point["source_unit_ids"][0])
            self.assertEqual(row["operator"], ">")
            self.assertEqual(row["threshold"], point["choices"][0]["threshold"])
            self.assertEqual(row["fpr"], row["fp"] / row["stable_pixels"])
            self.assertEqual(sha256(row["score_path"]), row["artifact_sha256"])
            if row["hypothesis"] == "H0":
                self.assertEqual(row["positive_pixels"], 0)
                self.assertIsNone(row["average_precision"])
                self.assertEqual(row["average_precision_reason"], "no_changed_pixels")
                self.assertIsNone(row["recall_small"])
            elif row["condition"] in counts:
                fields = ("geometric_pixels", "visible_pixels", "valid_pixels",
                          "stable_pixels", "positive_pixels", "small_pixels")
                self.assertEqual(tuple(row[k] for k in fields), counts[row["condition"]])
                if row["condition"] == "occlusion":
                    self.assertIsNone(row["recall_small"])
                    self.assertTrue(row["recall_small_reason"])
            if row["unit_id"] in shared:
                previous = shared.pop(row["unit_id"])
                self.assertEqual(row["threshold"], previous["threshold"])
                with np.load(subset / previous["artifact_path"]) as a, \
                        np.load(row["score_path"]) as b:
                    for key in a.files:
                        np.testing.assert_array_equal(a[key], b[key])
        self.assertFalse(shared)
        self.assertEqual(tree_hashes(self.controls), original)

    def test_all_conditions_reject_invalid_sources_before_scoring(self):
        baseline = runner.controls(self.controls, synthetic=True)
        target = next(r for r in baseline["per_pair"] if r["condition"] == "jpeg")
        path = self.controls / target["artifact_path"]
        options = dict(controls_run=self.controls, all_conditions=True,
                       include_mean=True, layer_weights=self.weights, layer_head="diagnostic")
        with patch.object(runner, "_layer_fixture_backbone", side_effect=AssertionError):
            for i, change in enumerate((dict(include_mean=False), dict(layer_head=None),
                                        dict(layer_weights=[.25] * 4))):
                out = self.root / f"wrong-{i}"
                with self.assertRaisesRegex(ValueError, "CD-008 requires"):
                    runner.compare_layers(out, **dict(options, **change))
                self.assertEqual(read_json(out / "run.json")["status"], "failed")
            invalid = self.root / "invalid"
            with self.assertRaises(runner.LayerWeightError):
                runner.compare_layers(invalid, **dict(options, layer_weights=[.1] * 4))
            self.assertEqual(read_json(invalid / "run.json")["status"], "failed")
            original = path.read_bytes()
            path.rename(path.with_suffix(".saved"))
            with self.assertRaises(FileNotFoundError):
                self._matrix_cli(self.out)
            failed = read_json(self.out / "run.json")
            self.assertEqual(failed["status"], "failed")
            self.assertIn(path.name, failed["error"])
            path.write_bytes(original + b"stale")
            changed = self.root / "changed"
            with self.assertRaisesRegex(ValueError, "Hash mismatch"):
                self._matrix_cli(changed)
            self.assertIn(path.name, read_json(changed / "run.json")["error"])
            path.write_bytes(original)
            with (self.controls / "thresholds.json").open("ab") as stream:
                stream.write(b" ")
            with self.assertRaisesRegex(ValueError, "Hash mismatch.*thresholds.json"):
                self._matrix_cli(self.root / "stale-thresholds")

    def test_all_conditions_reject_unbound_controls(self):
        baseline = runner.controls(self.controls, synthetic=True)
        row = baseline["per_pair"][-1]
        marker = f"units/{row['unit_id']}.json"
        fields = ("config_sha256", row["artifact_path"], marker, "thresholds.json",
                  "summary.json", "request.json", "reference_image_id", "source_image_id",
                  "view_id", "history.tracks")
        for i, field in enumerate(fields):
            with self.subTest(field=field):
                folder = self.root / str(i)
                src = shutil.copytree(self.controls, folder / "controls")
                run = read_json(src / "run.json")
                hashes = run["artifact_sha256"]
                if field == "config_sha256":
                    run[field] = "0" * 64
                elif field == "summary.json":
                    del hashes[field]
                elif field == "request.json":
                    hashes[field] = "z" * 64
                elif field in hashes:
                    hashes[field] = None
                else:
                    path = src / "experiment_contract.json"
                    contract = read_json(path)
                    if field == "history.tracks":
                        contract["history"]["tracks"][0]["last_pair"].reverse()
                        summary = read_json(src / "summary.json")
                        summary["history"] = contract["history"]
                        atomic_json(src / "summary.json", summary)
                        hashes["summary.json"] = sha256(src / "summary.json")
                    else:
                        pair, = [p for p in contract["pairs"] if p["pair_id"] == "fixture-train-H1"]
                        pair[field] = (pair["reference_image_id"] if field == "source_image_id"
                                       else "fixture-val-t2")
                    atomic_json(path, contract)
                    hashes[path.name] = sha256(path)
                atomic_json(src / "run.json", run)
                with patch.object(runner, "_layer_fixture_backbone", side_effect=AssertionError), \
                        self.assertRaises(ValueError):
                    self._matrix_cli(folder / "matrix", src)
                failure = read_json(folder / "matrix/run.json")
                self.assertEqual(failure["status"], "failed")
                self.assertIn(field, failure["error"])

    def test_all_conditions_reject_unbound_local_before_loading(self):
        args, model = self._mock_condition_pair()
        original = args.pop("pair_run")
        marker = next((original / "units").glob("*.json")).relative_to(original).as_posix()
        for i, field in enumerate(("config_sha256", marker)):
            with self.subTest(field=field):
                folder = self.root / str(i)
                src = shutil.copytree(original, folder / original.name)
                run = read_json(src / "run.json")
                if field == "config_sha256":
                    run[field] = "0" * 64
                else:
                    run["artifact_sha256"][marker] = None
                atomic_json(src / "run.json", run)
                with patch("torch.hub.load", return_value=model) as load, \
                        patch.object(model, "forward_features") as forward, \
                        self.assertRaises(ValueError):
                    runner.compare_layers(folder / "matrix", pair_run=src, all_conditions=True,
                                          **args)
                load.assert_not_called()
                forward.assert_not_called()
                failure = read_json(folder / "matrix/run.json")
                self.assertEqual(failure["status"], "failed")
                self.assertIn(field, failure["error"])

    def test_all_conditions_require_complete_pair_inputs(self):
        args, model = self._mock_condition_pair()
        base = args.pop("pair_run")
        before = tree_hashes(base)
        original = read_json(base / "experiment_contract.json")
        selection = original["config"]["selection"]
        faults = [(path, "omit") for path in original["inputs"]]
        faults.extend((selection, value) for value in (None, "z" * 64, "0" * 64))
        faults.append((str(base / "request.json"), sha256(base / "request.json")))
        for i, (path, value) in enumerate(faults):
            with self.subTest(path=path, value=value):
                folder = self.root / str(i)
                src = shutil.copytree(base, folder / base.name)
                contract = copy.deepcopy(original)
                if value == "omit":
                    del contract["inputs"][path]
                else:
                    contract["inputs"][path] = value
                doc = src / "experiment_contract.json"
                atomic_json(doc, contract)
                run = read_json(src / "run.json")
                run["artifact_sha256"][doc.name] = sha256(doc)
                atomic_json(src / "run.json", run)
                out = folder / "matrix"
                with patch("torch.hub.load", return_value=model) as load, \
                        patch.object(model, "forward_features") as forward, \
                        patch.object(runner, "control_output") as score, \
                        self.assertRaises(ValueError):
                    runner.compare_layers(out, pair_run=src, all_conditions=True, **args)
                load.assert_not_called()
                forward.assert_not_called()
                score.assert_not_called()
                failure = read_json(out / "run.json")
                self.assertEqual(failure["status"], "failed")
                self.assertIn(path, failure["error"])
        self.assertEqual(tree_hashes(base), before)

    def test_all_conditions_accept_explicit_manifest(self):
        args, model = self._mock_condition_pair()
        config = read_json(args["pair_run"] / "request.json")
        args["pair_run"] = self.root / "explicit"
        runner.score_pair(args["pair_run"], prepared=Path(config["prepared"]) / "manifest.json",
                          selection=config["selection"], pair_id=args["pair_id"])
        with patch("torch.hub.load", return_value=model):
            summary = runner.compare_layers(self.out, all_conditions=True, **args)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(len(summary["per_pair"]), 90)
        inputs = read_json(self.out / "experiment_contract.json")["inputs"]
        source = read_json(args["pair_run"] / "experiment_contract.json")["inputs"]
        self.assertEqual(len(source), 3)
        self.assertLessEqual(source.items(), inputs.items())
        for name in ("request.json", "experiment_contract.json"):
            self.assertNotIn(str(self.out / name), inputs)

    def test_all_conditions_recheck_issued_documents(self):
        runner.controls(self.controls, synthetic=True)
        before = tree_hashes(self.controls)
        join = runner._join_conditions

        def change(store, summary, frozen):
            path = store.out / name
            if fault == "after_join":
                join(store, summary, frozen)
                with path.open("ab") as stream:
                    stream.write(b" ")
                return
            if fault == "missing":
                path.rename(store.out / "removed.json")
            else:
                doc = read_json(path)
                if name == "request.json":
                    doc["conditions"].remove("jpeg")
                else:
                    case = doc["cases"][-1]
                    case["source_image_id"] = case["reference_image_id"]
                atomic_json(path, doc)
            join(store, summary, frozen)

        for fault in ("request", "contract", "missing", "after_join"):
            name = "request.json" if fault == "request" else "experiment_contract.json"
            out = self.root / fault
            with self.subTest(fault=fault), patch.object(runner, "_join_conditions", change):
                with self.assertRaises((ValueError, FileNotFoundError)):
                    self._matrix_cli(out)
                failure = read_json(out / "run.json")
                self.assertEqual(failure["status"], "failed")
                self.assertIn(name, failure["error"])
                self.assertFalse((out / "summary.json").exists())
                self.assertEqual(len(list((out / "units").glob("*.json"))), 147)
        self.assertEqual(tree_hashes(self.controls), before)

    def test_all_conditions_recheck_local_baselines_after_join(self):
        args, model = self._mock_condition_pair()
        before = tree_hashes(args["pair_run"])
        join = runner._join_conditions

        def lose_map(store, summary, frozen):
            join(store, summary, frozen)
            row = next(r for r in summary["baselines"] if not r["reused"])
            Path(row["score_path"]).rename(store.out / "removed.npz")

        with patch("torch.hub.load", return_value=model), \
                patch.object(runner, "_join_conditions", lose_map), \
                self.assertRaisesRegex(ValueError, "Missing.*maps/"):
            runner.compare_layers(self.out, all_conditions=True, **args)
        self.assertEqual(read_json(self.out / "run.json")["status"], "failed")
        self.assertFalse((self.out / "summary.json").exists())
        self.assertEqual(tree_hashes(args["pair_run"]), before)

    def test_all_conditions_reject_late_unit_changes(self):
        runner.controls(self.controls, synthetic=True)
        join = runner._join_conditions

        def corrupt(store, summary, frozen):
            cohort = "calibration" if fault == "threshold" else "matrix"
            unit, = [u for u in map(read_json, (store.out / "units").glob("*.json"))
                     if (u["cohort"], u["variant"], u["hypothesis"], u["condition"])
                     == (cohort, "block_2", "H0", "shift_0")]
            marker = store.out / "units" / (unit["unit_id"] + ".json")
            path = store.out / unit["artifact_path"]
            if fault == "after_join":
                join(store, summary, frozen)
                marker.rename(store.out / "removed.json")
                return
            if fault == "both":
                with np.load(path, allow_pickle=False) as saved:
                    arrays = dict(saved)
                arrays["scores"][1, 2] = .75
                unit["artifact_sha256"] = atomic_npz(path, arrays)
            else:
                unit[fault] = .875 if fault == "threshold" else "fixture-train-H1"
            atomic_json(marker, unit)
            join(store, summary, frozen)

        for fault in ("threshold", "pair_id", "both", "after_join"):
            out = self.root / fault
            with self.subTest(fault=fault), patch.object(runner, "_join_conditions", corrupt):
                with self.assertRaises(ValueError):
                    self._matrix_cli(out)
                failure = read_json(out / "run.json")
                self.assertEqual(failure["status"], "failed")
                self.assertIn("units/", failure["error"])
                self.assertFalse((out / "summary.json").exists())
                self.assertEqual(len(list((out / "maps").glob("*.npz"))), 147)

    def test_all_conditions_reject_parity_and_report_missing_support(self):
        from facade_change.methods.dinov2 import DINOv2Scorer

        runner.controls(self.controls, synthetic=True)
        original = DINOv2Scorer.compare_layers

        def corrupt(scorer, *args, **kwargs):
            maps, reference = original(scorer, *args, **kwargs)
            corrupt.calls += 1
            if corrupt.calls == 2:  # First evaluation case after the separate clean calibration.
                if corrupt.parity:
                    maps[11][0, 0] += .01
                else:
                    maps[5][1, 1] = np.nan  # Ignored, still part of G.
            return maps, reference

        with patch.object(DINOv2Scorer, "compare_layers", corrupt):
            corrupt.calls, corrupt.parity = 0, True
            with self.assertRaisesRegex(ValueError, "final layer parity failed"):
                self._matrix_cli(self.out)
            self.assertEqual(read_json(self.out / "run.json")["status"], "failed")
            self.assertEqual(len(list((self.out / "maps").glob("*.npz"))), 7)
            corrupt.calls, corrupt.parity = 0, False
            out = self.root / "gap"
            with self.assertRaises(SystemExit) as caught:
                self._matrix_cli(out)
            self.assertEqual(caught.exception.code, 1)
        summary = read_json(out / "summary.json")
        self.assertEqual(summary["status"], "completed_with_failures")
        self.assertEqual(summary["matched"]["case_count"], 19)
        missing = [r for r in summary["per_pair"] if r["status"] == "unavailable"]
        self.assertEqual(len(missing), 4)
        block, *aggregates = missing
        self.assertEqual((block["lost_geometric_pixels"], block["lost_valid_pixels"]), (1, 0))
        for row in aggregates:
            self.assertNotIn("artifact_path", row)
            self.assertIn("block_5", row["reason"])
            self.assertIsNone(row["fpr"])

    def test_invalid_head_calibration_keeps_completed_controls(self):
        import torch

        head = runner._diagnostic_head()

        def invalid(x):
            return torch.full_like(x[:, :1], float("nan"))

        with patch.object(runner, "_diagnostic_head", return_value=head), \
                patch.object(head, "forward", invalid):
            self._check_head_failure("fixture-val-H0", "shift_0", ValueError, "diagnostic head",
                                     prior_heads=0)

    def test_late_head_failure_keeps_completed_controls(self):
        import torch

        original = runner._head_scores

        def corrupt(sources, row, support, head):
            if row["hypothesis"] == "H1" and row["condition"] == "shadow":
                with torch.no_grad():
                    head.output.bias.zero_()
            return original(sources, row, support, head)

        with patch.object(runner, "_head_scores", corrupt):
            self._check_head_failure("fixture-train-H1", "shadow", RuntimeError,
                                     "parameters changed", prior_heads=6)

    def _check_head_failure(self, pair_id, condition, error, message, prior_heads):
        runner.controls(self.controls, synthetic=True)
        with self.assertRaisesRegex(error, message) as caught:
            runner.compare_layers(self.out, controls_run=self.controls, layer_weights=self.weights,
                                  layer_head="diagnostic")
        run = read_json(self.out / "run.json")
        self.assertEqual(run["status"], "failed")
        self.assertFalse((self.out / "thresholds.json").exists())
        units = [read_json(p) for p in (self.out / "units").glob("*.json")]
        case = [u for u in units if (u["pair_id"], u["condition"]) == (pair_id, condition)]
        config = run["config"]
        self.assertEqual(sum(u["variant"] == config["head"]["variant"] for u in units),
                         prior_heads)
        self.assertCountEqual([u["variant"] for u in case], [
            "block_2", "block_5", "block_8", "block_11",
            config["mean"]["variant"], config["weighted"]["variant"]])
        for unit in case:
            self.assertEqual(unit["status"], "completed")
            self.assertEqual(sha256(self.out / unit["artifact_path"]), unit["artifact_sha256"])
        self.assertCountEqual([p.stem for p in (self.out / "maps").glob("*.npz")],
                              [u["unit_id"] for u in units])
        events = [json.loads(s) for s in (self.out / "events.jsonl").read_text().splitlines()]
        completed = [e["unit_id"] for e in events if e["event_type"] == "unit_completed"]
        self.assertCountEqual(completed, [u["unit_id"] for u in units])
        self.assertEqual(events[-1]["event_type"], "failed")
        unavailable = [e for e in events if e["event_type"].endswith("_unavailable")]
        self.assertEqual([(e["event_type"], e["pair_id"], e["condition"]) for e in unavailable],
                         [("head_unavailable", pair_id, condition)])
        self.assertEqual(unavailable[0]["reason"], str(caught.exception))

    def test_cli_frozen_controls_and_shared_extraction(self):
        runner.controls(self.controls, synthetic=True)
        before = tree_hashes(self.controls)
        model = runner._layer_fixture_backbone()
        with patch.object(runner, "_layer_fixture_backbone", return_value=model), patch.object(
                model, "forward_features", wraps=model.forward_features) as forward, patch(
                "torch.hub.load", side_effect=AssertionError):
            real_robustness.main(["compare-layers", "--controls-run", str(self.controls),
                                  "--out", str(self.out)])
        self.assertEqual(forward.call_count, 14)  # 7 pairs, no repeat per layer or for parity.
        self.assertEqual(tree_hashes(self.controls), before)
        summary = read_json(self.out / "summary.json")
        run = read_json(self.out / "run.json")
        self.assertTrue(summary["substitute"] and run["config"]["substitute"])
        self.assertEqual(run["status"], "completed")
        self.assertEqual(len(summary["baselines"]), 14)
        for row in summary["baselines"]:
            self.assertEqual(row["average_precision"] is None, row["hypothesis"] == "H0")
            self.assertEqual(row["artifact_sha256"], sha256(self.controls / row["artifact_path"]))
        self.assertEqual(len(summary["extractions"]), 7)
        self.assertEqual(len(summary["per_pair"]), 24)
        self.assertTrue(all(p["passed"] and p["shared_pixels"] == p["geometric_pixels"]
                            for p in summary["parity"]))
        frozen = {p["block_index"]: p for p in read_json(self.out / "thresholds.json")}
        self.assertEqual(list(frozen), [2, 5, 8, 11])
        self.assertEqual([p["relative_depth"] for p in frozen.values()], [.25, .5, .75, 1.])
        for index, point in frozen.items():
            source, = point["source_unit_ids"]
            marker = read_json(self.out / "units" / f"{source}.json")
            self.assertEqual((marker["block_index"], marker["split"], marker["hypothesis"],
                              marker["condition"]), (index, "val", "H0", "shift_0"))
            choice, = point["choices"]
            self.assertEqual(choice["fpr_target"], .05)
            self.assertLessEqual(choice["h0_pixel_fpr"], .05)
            self.assertEqual(choice["h0_pixel_fpr"], marker["fp"] / 1499)
        for row in summary["per_pair"]:
            point = frozen[row["block_index"]]
            self.assertEqual([row["calibration_unit_id"]], point["source_unit_ids"])
            self.assertEqual((row["operator"], row["threshold"]),
                             (">", point["choices"][0]["threshold"]))
            self.assertEqual(row["patch_grid_hw"], [3, 4])
            self.assertEqual(row["padding"]["padded_shape"], [42, 56])
            self.assertEqual(row["lost_valid_pixels"], 0)
            self.assertEqual(row["split"], "train")
            shifted = row["condition"] == "shift_1"
            changed = row["hypothesis"] == "H1"
            self.assertEqual(row["negative_pixels"], (1467 if shifted else 1499)
                             - (107 if changed else 0))
            with np.load(self.out / row["artifact_path"]) as data:
                stable = data["labels"] == 0
                hits = data["scores"] > row["threshold"]
                self.assertEqual(row["fp"], int(hits[stable].sum()))
                self.assertAlmostEqual(row["fpr"], hits[stable].mean())
                if changed:
                    self.assertEqual(row["small_pixels"], 4)
                    self.assertEqual(row["recall_small"], hits[10:12, 34:36].mean())
                    self.assertIsNotNone(row["average_precision"])
                else:
                    self.assertIsNone(row["average_precision"])
                    self.assertIsNone(row["recall_small"])
                    self.assertEqual(row["recall_small_reason"], "no_small_changed_pixels")

    def test_rejects_changed_baseline_before_backbone_construction(self):
        controls = runner.controls(self.controls, synthetic=True)
        row = next(r for r in controls["per_pair"] if r["condition"] == "shift_1")
        with (self.controls / row["artifact_path"]).open("ab") as stream:
            stream.write(b"changed")
        for weights in (None, self.weights):
            with patch.object(runner, "_layer_fixture_backbone", side_effect=AssertionError), \
                    self.assertRaisesRegex(ValueError, "Hash mismatch"):
                runner.compare_layers(self.root / f"tampered-{bool(weights)}",
                                      controls_run=self.controls, layer_weights=weights)

    def test_zero_weight_and_ignored_label_still_require_geometric_support(self):
        from facade_change.methods.dinov2 import DINOv2Scorer

        runner.controls(self.controls, synthetic=True)
        original = DINOv2Scorer.compare_layers
        weights = (.25, 0, .25, .5)

        def missing(scorer, *args, **kwargs):
            maps, reference = original(scorer, *args, **kwargs)
            if missing.enabled:
                maps[5][1, 1] = np.nan
            missing.enabled = True
            return maps, reference

        missing.enabled = False  # Leave calibration complete on the first run.
        options = dict(controls_run=self.controls, layer_weights=weights, layer_head="diagnostic")
        with patch.object(DINOv2Scorer, "compare_layers", missing):
            summary = runner.compare_layers(self.out, **options)
            failed = self.root / "bad-calibration"
            with self.assertRaisesRegex(ValueError, "complete clean synthetic VAL H0"):
                runner.compare_layers(failed, **options)
        self.assertEqual(read_json(failed / "run.json")["status"], "failed")
        self.assertFalse((failed / "thresholds.json").exists())
        self.assertEqual(summary["status"], "completed_with_failures")
        missing_maps = [r for r in summary["per_pair"] if "block_index" not in r]
        self.assertEqual(len(missing_maps), 18)
        self.assertEqual(sum(r.get("aggregation") == "pointwise_head" for r in missing_maps), 6)
        events = [json.loads(s) for s in (self.out / "events.jsonl").read_text().splitlines()]
        affected = [(r["pair_id"], r["condition"]) for r in summary["per_pair"]
                    if r.get("block_index") == 5]
        for name in ("mean", "weighted", "head"):
            self.assertCountEqual([(e["pair_id"], e["condition"]) for e in events
                                   if e["event_type"] == f"{name}_unavailable"], affected)
        for row in missing_maps:
            self.assertEqual(row["status"], "unavailable")
            self.assertIn("block_5", row["reason"])
            self.assertNotIn("artifact_path", row)
            self.assertIsNone(row["fpr"])
        for row in summary["per_pair"]:
            if row.get("block_index") == 5:
                self.assertEqual((row["lost_geometric_pixels"], row["lost_valid_pixels"]), (1, 0))

    def test_missing_coverage_is_reported_without_shrinking_the_denominator(self):
        from facade_change.methods.dinov2 import DINOv2Scorer

        runner.controls(self.controls, synthetic=True)
        original = DINOv2Scorer.compare_layers

        def partial(scorer, *args, **kwargs):
            maps, reference = original(scorer, *args, **kwargs)
            if partial.called:
                maps[2][10, 34] = np.nan
            partial.called = True
            return maps, reference

        partial.called = False
        with patch.object(DINOv2Scorer, "compare_layers", partial):
            summary = runner.compare_layers(self.out, controls_run=self.controls)
        self.assertEqual(summary["status"], "completed_with_failures")
        row = next(r for r in summary["per_pair"] if r["block_index"] == 2
                   and r["hypothesis"] == "H1" and r["condition"] == "shift_0")
        self.assertEqual(row["reason"], "incomplete_method_support")
        self.assertEqual((row["valid_pixels"], row["lost_valid_pixels"]), (1499, 1))
        self.assertIsNone(row["average_precision"])
        self.assertIsNone(row["recall_small"])
        self.assertNotIn("fpr", row)

        partial.called = False
        out = self.root / "with-mean"
        with patch.object(DINOv2Scorer, "compare_layers", partial):
            summary = runner.compare_layers(out, controls_run=self.controls, include_mean=True)
        self.assertEqual(summary["status"], "completed_with_failures")
        means = [r for r in summary["per_pair"] if r["variant"] == "mean_2_5_8_11"]
        self.assertEqual(len(means), 6)
        for mean in means:
            self.assertEqual(mean["status"], "unavailable")
            self.assertIn("block_2", mean["reason"])
            self.assertIn("support", mean["reason"])
            self.assertIsNone(mean["average_precision"])
            self.assertNotIn("artifact_path", mean)
            self.assertFalse((out / "maps" / f"{mean['unit_id']}.npz").exists())

    def test_mean_requires_full_final_parity_even_within_tolerance(self):
        from facade_change.methods.dinov2 import DINOv2Scorer
        from scripts.real_eval.robustness_report import final_layer_parity

        support = np.ones((2, 3), bool)
        scores = np.zeros(support.shape, np.float32)
        for reference in (scores[:, :-1], np.full_like(scores, np.nan)):
            check = final_layer_parity(scores, reference, support, 1e-6)
            self.assertFalse(check["passed"])
            self.assertIsNone(check["max_abs_error"])
        empty = np.full_like(scores, np.nan)
        self.assertFalse(final_layer_parity(empty, empty, ~support, 1e-6)["passed"])

        runner.controls(self.controls, synthetic=True)
        original = DINOv2Scorer.compare_layers

        def missing_pixel(scorer, *args, **kwargs):
            maps, reference = original(scorer, *args, **kwargs)
            maps[11][10, 34] = np.nan
            return maps, reference

        with patch.object(DINOv2Scorer, "compare_layers", missing_pixel), patch.object(
                runner, "_mean_scores", side_effect=AssertionError), self.assertRaisesRegex(
                ValueError, "parity failed"):
            runner.compare_layers(self.out, controls_run=self.controls, include_mean=True)
        self.assertEqual(read_json(self.out / "run.json")["status"], "failed")
        self.assertFalse((self.out / "maps").exists())
        self.assertFalse((self.out / "thresholds.json").exists())
        events = [json.loads(s) for s in (self.out / "events.jsonl").read_text().splitlines()]
        parity = next(e for e in events if e["event_type"] == "final_layer_parity")
        self.assertFalse(parity["passed"])
        self.assertEqual(parity["shared_pixels"], parity["geometric_pixels"] - 1)
        self.assertLessEqual(parity["max_abs_error"], parity["atol"])

    def test_parity_failure_stops_before_metrics_and_records_coverage(self):
        runner.controls(self.controls, synthetic=True)
        model = runner._layer_fixture_backbone()
        original = model.forward_features

        def corrupt_final(image):
            result = original(image)
            result["x_norm_patchtokens"].zero_()
            return result

        with patch.object(runner, "_layer_fixture_backbone", return_value=model), patch.object(
                model, "forward_features", corrupt_final), patch.object(
                runner, "_mean_scores", side_effect=AssertionError), patch.object(
                runner, "_head_scores", side_effect=AssertionError), self.assertRaisesRegex(
                ValueError, "parity failed"):
            runner.compare_layers(self.out, controls_run=self.controls, layer_weights=self.weights,
                                  layer_head="diagnostic")
        self.assertEqual(read_json(self.out / "run.json")["status"], "failed")
        self.assertFalse((self.out / "maps").exists())
        events = [json.loads(s) for s in (self.out / "events.jsonl").read_text().splitlines()]
        parity = next(e for e in events if e["event_type"] == "final_layer_parity")
        self.assertGreater(parity["max_abs_error"], parity["atol"])
        self.assertEqual(parity["shared_pixels"], 1500)
        unavailable = [e["event_type"] for e in events if e["event_type"].endswith("_unavailable")]
        self.assertEqual(unavailable,
                         ["mean_unavailable", "weighted_unavailable", "head_unavailable"])

    def _local_baseline(self, name, source, snapshot, adapter):
        prepared, baseline = self.root / f"prepared-{name}", self.root / f"baseline-{name}"
        manifest = prep.prepare(source, snapshot, prepared, input_adapter=adapter)
        pair_id = manifest["pairs"][0]["pair_id"]
        selection = prepared / "reviewed_selection.json"
        atomic_json(selection, dict(schema_version=1, reviewed=True, pair_ids=[pair_id],
                                    manifest_sha256=sha256(prepared / "manifest.json")))
        runner.score_pair(baseline, prepared=prepared, selection=selection, pair_id=pair_id)
        return dict(pair_run=baseline, pair_id=pair_id, source_root=self.root / "dino",
                    checkpoint_path=self.root / "substitute.pth")

    def test_mocked_local_parity_no_threshold_and_label_independence(self):
        self._check_mocked_local(include_mean=False)

    def test_mocked_local_mean_no_threshold_and_label_independence(self):
        self._check_mocked_local(include_mean=True)

    def test_mocked_local_weights_imply_mean_without_threshold_or_label_access(self):
        self._check_mocked_local(include_mean=False, weights=self.weights)

    def test_mocked_local_head_implies_mean_without_weights_threshold_or_label_access(self):
        self._check_mocked_local(include_mean=False, head=True)

    def test_mocked_local_head_with_weighted_control(self):
        self._check_mocked_local(include_mean=False, weights=self.weights, head=True)

    def _check_mocked_local(self, include_mean, weights=None, head=False):
        import torch

        source, snapshot, adapter, frames, records, _ = prepare_fixture(self.root)
        first = self._local_baseline("first", source, snapshot, adapter)
        frames[(records[0]["sequence_id"], 1)]["packed"][1:4, 2:5] = 1
        second = self._local_baseline("second", source, snapshot, adapter)
        first["source_root"].mkdir()
        (first["source_root"] / "hubconf.py").write_text("# test substitute")
        model = runner._layer_fixture_backbone()
        model.register_buffer("fixture", torch.ones(1))
        torch.save(model.state_dict(), first["checkpoint_path"])
        maps = []
        flags = ["--include-mean"] if include_mean else []
        if weights:
            flags.extend(["--layer-weights", *map(str, weights)])
        if head:
            flags.extend(["--layer-head", "diagnostic"])
        for i, args in enumerate((first, second)):
            out = self.root / f"mocked-{i}"
            with patch("torch.hub.load", return_value=model), patch.object(
                    model, "forward_features", wraps=model.forward_features) as forward:
                real_robustness.main([
                    "compare-layers", *flags, "--pair-run", str(args["pair_run"]),
                    "--pair-id", args["pair_id"], "--source-root", str(args["source_root"]),
                    "--checkpoint-path", str(args["checkpoint_path"]), "--out", str(out)])
            self.assertEqual(forward.call_count, 2)
            summary = read_json(out / "summary.json")
            self.assertEqual(summary["status"], "completed")
            self.assertFalse((out / "thresholds.json").exists())
            self.assertEqual(summary["parity"][0]["shared_pixels"], 88)
            contract = read_json(out / "experiment_contract.json")
            self.assertEqual(contract["model"]["checkpoint"]["sha256"],
                             sha256(first["checkpoint_path"]))
            self.assertTrue(contract["model"]["sources"]["python_tree_sha256"])
            has_mean = bool(include_mean or weights or head)
            expected = 4 + has_mean + bool(weights) + head
            self.assertEqual(len(summary["per_pair"]), expected)
            if has_mean:
                self.assertEqual(summary["per_pair"][4]["variant"], "mean_2_5_8_11")
            if weights:
                self.assertEqual(summary["per_pair"][5]["weights"], list(weights))
            if head:
                self.assertEqual("weighted" in contract["config"], bool(weights))
                self.assertEqual(summary["per_pair"][-1]["variant"],
                                 runner._head_spec()["variant"])
            for row in summary["per_pair"]:
                self.assertEqual(row["threshold_reason"], "no_authorised_frozen_threshold")
                self.assertIsNone(row["threshold"])
                self.assertFalse({"tp", "fp", "fn", "tn", "fpr", "operator"} & row.keys())
                self.assertEqual(row["average_precision"] is None, bool(i))
                with np.load(out / row["artifact_path"]) as data:
                    self.assertNotIn("prediction", data)
                    if not i:
                        maps.append(data["scores"])
                    else:
                        np.testing.assert_array_equal(maps.pop(0), data["scores"])

    def test_missing_checkpoint_test_and_x1_fail_closed(self):
        source, snapshot, adapter, *_ = prepare_fixture(self.root)
        args = self._local_baseline("local", source, snapshot, adapter)
        with patch("torch.hub.load", side_effect=AssertionError), self.assertRaisesRegex(
                FileNotFoundError, "checkpoint"):
            runner.compare_layers(self.out, **args)
        self.assertEqual(read_json(self.out / "run.json")["status"], "failed")
        prepared = self.root / "prepared-local"
        manifest = read_json(prepared / "manifest.json")
        manifest["source_records"][0]["split"] = "test"
        atomic_json(prepared / "manifest.json", manifest)
        selection = prepared / "reviewed_selection.json"
        atomic_json(selection, dict(read_json(selection),
                                    manifest_sha256=sha256(prepared / "manifest.json")))
        with patch.object(prep, "load_pair", side_effect=AssertionError), self.assertRaisesRegex(
                ValueError, "split"):
            runner.compare_layers(self.root / "test-rejected", **args)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            real_robustness.main(["compare-layers", "--controls-run", str(self.controls),
                                  "--passport", "x1.json", "--out", "unused"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional torch dependency is unavailable")
class BatchPairTests(unittest.TestCase):
    """Generated VAL transitions with a mocked local backbone, never real-model evidence."""

    def setUp(self):
        import torch

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source, self.snapshot, self.adapter, self.frames, self.records, _ = prepare_fixture(
            self.root)
        self.model = runner._layer_fixture_backbone()
        self.model.register_buffer("fixture", torch.ones(1))
        self.dino = self.root / "mock-dino"
        self.dino.mkdir()
        (self.dino / "hubconf.py").write_text("# offline mock")
        self.checkpoint = self.root / "mock.pth"
        torch.save(self.model.state_dict(), self.checkpoint)
        hub = patch("torch.hub.load", return_value=self.model)
        hub.start()
        self.addCleanup(hub.stop)
        self.out = self.root / "mock-batch"
        self.options = self._prepared("prepared")

    def _prepared(self, name):
        root = self.root / name
        with contextlib.redirect_stdout(io.StringIO()):
            manifest = prep.prepare(self.source, self.snapshot, root, input_adapter=self.adapter)
        ids = [p["pair_id"] for p in manifest["pairs"]
               if p["source_unit_id"] in ("rgb-0-1", "rgb-1-2")]
        self.assertEqual(len(ids), 2)
        selection = root / "reviewed_selection.json"
        atomic_json(selection, dict(schema_version=1, reviewed=True, pair_ids=ids,
                                    manifest_sha256=sha256(root / "manifest.json")))
        return dict(prepared=root, selection=selection, pair_ids=ids, source_root=self.dino,
                    checkpoint_path=self.checkpoint, layer_weights=LayerRunTests.weights,
                    layer_head="diagnostic")

    def _condition_fixture(self):
        """Keep the reviewed source chain, with one regular and one ragged grid."""
        rng = np.random.default_rng(42)
        shapes = [(48, 64), (45, 59)]
        original = self.adapter

        def adapter(*args):
            sequences, loader, provenance = original(*args)
            for seq, (h, w) in zip(sequences.values(), shapes):
                seq["crop_xywh"] = [0, 0, w, h]
            return sequences, loader, provenance

        self.adapter = adapter
        for (seq, i), frame in self.frames.items():
            h, w = shapes[int(seq.split("-")[1], 16)]
            rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            rgb[0, 0] = 0 if i == 0 else 255
            packed = np.ones((h, w), np.uint16)
            packed[6:9, 9:13] = 0
            if i > 0:
                packed[12:15, 20:23] = 3
            support = np.ones((h, w), bool)
            support[:, -1] = False
            frame.update(rgb=rgb, support=support, packed=packed)
        self._prepare_frames("matrix-prepared")

    def _prepare_frames(self, name):
        for row in self.records[:6]:
            seq, i = row["sequence_id"], row["frame"]
            a, b = self.frames[seq, i - 1], self.frames[seq, i]
            row["artifact_sha256"] = atomic_npz(
                self.source / row["artifact_path"],
                dict(reference=a["rgb"], source=b["rgb"],
                     support=a["support"] & b["support"]))
        atomic_json(self.snapshot / "2026-10-17_source_units.json",
                    self.records)
        self.options = self._prepared(name)

    def _prepare_equal_archives(self):
        first, second = self.records[0], self.records[4]
        a, b = first["sequence_id"], second["sequence_id"]
        for i in (0, 1):
            for key in ("rgb", "packed", "support"):
                self.frames[b, i + 1][key] = self.frames[a, i][key].copy()
        self._prepare_frames("equal")

    def _assert_matrix_rejected(self, out, reason, *extra):
        with patch.object(runner, "score_pair", side_effect=AssertionError), \
                patch.object(self.model, "forward_features",
                             side_effect=AssertionError), \
                self.assertRaisesRegex(ValueError, reason) as exc:
            self._cli(out, "--all-conditions", *extra)
        self.assertEqual(read_json(out / "run.json")["status"], "failed")
        self.assertNotIn("pair_reused", (out / "events.jsonl").read_text())
        self.assertFalse((out / "summary.json").exists())
        return str(exc.exception)

    def _compress(self, out, batch=None, *extra):
        from facade_change.methods.msdzip import MSDZipScorer

        args = ["score-compression", "--batch-run",
                str((batch or self.out) / "run.json"), "--out", str(out)]
        with patch.object(self.model, "forward_features",
                          side_effect=AssertionError) as backbone, \
                patch.object(MSDZipScorer, "__call__",
                             side_effect=AssertionError) as msd, \
                patch("torch.hub.load", side_effect=AssertionError) as hub, \
                patch("torch.load", side_effect=AssertionError) as load, \
                contextlib.redirect_stdout(io.StringIO()):
            real_robustness.main([*args, *extra])
        backbone.assert_not_called()
        msd.assert_not_called()
        hub.assert_not_called()
        load.assert_not_called()
        return read_json(out / "summary.json")

    def _window_table(self, out, summary):
        path = out / summary["windows"]["path"]
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_c25_saved_windows(self):
        import lzma

        self._condition_fixture()
        self._cli(self.out, "--all-conditions")
        original = tree_hashes(self.out)
        out = self.root / "coded"
        summary = self._compress(out)
        self.assertEqual(original, tree_hashes(self.out))
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["comparisons"]["five_variants"],
                         "unavailable")
        self.assertEqual(summary["msdzip"]["reason"], "no_msdzip_run")
        self.assertEqual(summary["comparisons"]["full_groups"], 0)
        self.assertEqual(summary["comparisons"]["reduced_groups"], 20)
        windows = self._window_table(out, summary)
        self.assertEqual(len({r["window_id"] for r in windows}), 120)
        self.assertEqual(sum(r["padded"] for r in windows), 40)
        self.assertEqual(sum(r["eligible"] for r in windows), 45)
        self.assertEqual(len(summary["per_pair"]), 20)
        paired = summary["by_condition"][0]["building_means"]
        self.assertEqual(paired["mean_delta_bytes"]["count"], 2)
        self.assertEqual(set(paired["mean_delta_bytes"]["means"]),
                         set(summary["windows"]["codecs"]))
        for item in summary["windows"]["codecs"].values():
            self.assertEqual(item["round_trips"], 165)
        index = read_json(out / "run.json")["artifact_sha256"]
        for name, checksum in index.items():
            self.assertEqual(sha256(out / name), checksum)
        batch = read_json(self.out / "summary.json")
        for i, pair in enumerate(batch["pairs"]):
            plan = read_json(pair["c25"]["path"])
            group = plan["conditions"]["shift_0"]
            with np.load(plan["reference"]["path"]) as data:
                early = data["reference"].astype(np.int16)
            with np.load(group["source"]["path"]) as data:
                residual = np.abs(data["source"] - early).astype(np.uint8)
            with np.load(group["masks"]["path"]) as data:
                visible = data["support"] & ~data["synthetic_occlusion"]
            residual[~visible] = 0
            saved = [r for r in windows if r["grid_id"] == group["grid_id"]]
            self.assertEqual(len(saved), 6)
            if i == 0:
                self.assertEqual(residual[0, 0].tolist(), [255] * 3)
                self.assertFalse(any(r["padded"] for r in saved))
            else:
                self.assertEqual(saved[-1]["xywh"], [32, 16, 27, 29])
                self.assertEqual(saved[-1]["pad_right"], 5)
                self.assertEqual(saved[-1]["pad_bottom"], 3)
            values = np.zeros(visible.shape)
            counts = np.zeros(visible.shape, np.uint16)
            for row, expected in zip(saved, group["windows"]):
                self.assertEqual(row["window_id"], expected["window_id"])
                x, y, w, h = row["xywh"]
                area = np.s_[y:y + h, x:x + w]
                tile = np.zeros((32, 32, 3), np.uint8)
                tile[:h, :w] = residual[area]
                raw = tile.tobytes()
                self.assertEqual(row["input_sha256"],
                                 hashlib.sha256(raw).hexdigest())
                self.assertEqual(row["visible_fraction"],
                                 visible[area].sum() / 1024)
                frame = lzma.compress(raw, format=lzma.FORMAT_XZ,
                                      preset=3, check=lzma.CHECK_CRC64)
                size = row["measurements"]["xz"]["original"]["bytes"]
                self.assertEqual(len(frame), size)
                values[area] += 8 * size / 3072
                counts[area] += visible[area]
            self.assertEqual(counts.max(), 4)
            entry = summary["per_pair"][10 * i]
            with np.load(out / entry["artifact_path"]) as maps:
                np.testing.assert_array_equal(maps["counts"], counts)
                self.assertTrue(np.isnan(maps["xz"][~visible]).all())
                np.testing.assert_allclose(maps["xz"][visible],
                                           values[visible] / counts[visible])
                self.assertNotIn("prediction", maps)
                self.assertNotIn("msdzip_nll", maps)
                if "zstd_interleaved" in maps:
                    combined = (maps["b11"] - np.expm1(
                        -maps["zstd_interleaved"] / 8)) / 2
                    np.testing.assert_allclose(maps["b11_zstd"], combined)
        with self.assertRaises(FileExistsError):
            self._compress(out)

    def test_c25_labels_cannot_change_signals(self):
        self._condition_fixture()
        self._cli(self.out, "--all-conditions")
        first = self.root / "first"
        a = self._compress(first)
        for frame in self.frames.values():
            frame["packed"].fill(1)
        self._prepare_frames("without-events")
        updated = self.root / "updated"
        self._cli(updated, "--all-conditions")
        second = self.root / "second"
        b = self._compress(second, updated)
        self.assertTrue(any(row["metrics"]["b11"]["ap"] is not None
                            for row in a["per_pair"]))
        for x, y in zip(a["per_pair"], b["per_pair"]):
            with np.load(first / x["artifact_path"]) as old, \
                    np.load(second / y["artifact_path"]) as new:
                for name in x["metrics"]:
                    self.assertIsNone(y["metrics"][name]["ap"])
                    np.testing.assert_array_equal(old[name], new[name])
        tables = []
        for directory, summary in ((first, a), (second, b)):
            table = self._window_table(directory, summary)
            for row in table:
                del row["origin"]
                for item in row["measurements"].values():
                    for part in ("original", "permuted"):
                        if part in item:
                            del item[part]["encode_seconds"]
                            del item[part]["decode_seconds"]
            tables.append(table)
        self.assertEqual(*tables)

    def test_c25_rejects_changed_inputs_before_coding(self):
        from facade_change.methods import compression

        self._cli(self.out, "--all-conditions")
        summary = read_json(self.out / "summary.json")
        pair = summary["pairs"][1]
        row = summary["per_pair"][-1]
        child = Path(pair["children"]["layers"]["path"])
        csv = child / "per_pair.csv"
        plan = Path(pair["c25"]["path"])
        marker = self.out / "run.json"
        original = marker.read_bytes()
        cases = [
            ("npz", Path(row["artifact_path"]), "Stale unit or map"),
            ("absent", Path(row["artifact_path"]), "No such file"),
            ("unit", Path(row["unit_path"]), "Stale unit or map"),
            ("document", child / "request.json", "Stale layers request"),
            ("missing", marker, "Owner index mismatch"),
            ("conflict", marker, "Owner index mismatch"),
            ("xywh", plan, "Changed C2.5 windows"),
            ("grid", plan, "Changed C2.5 windows"),
        ]
        for tag, path, reason in cases:
            with self.subTest(tag=tag):
                payload = path.read_bytes()
                record = json.loads(original)
                index = record["artifact_sha256"]
                try:
                    if path == plan:
                        data = read_json(path)
                        group = data["conditions"]["shift_0"]
                        if tag == "xywh":
                            group["windows"][0]["xywh"][0] += 1
                        else:
                            group["grid_id"] = "a" * 64
                        atomic_json(plan, data)
                        index[str(path.relative_to(self.out))] = sha256(path)
                        atomic_json(marker, record)
                    elif path == marker:
                        key = str(csv.relative_to(self.out))
                        if tag == "missing":
                            del index[key]
                        else:
                            index[key] = "0" * 64
                        atomic_json(marker, record)
                    elif tag == "absent":
                        path.unlink()
                    else:
                        path.write_bytes(payload + b" ")
                    frozen = tree_hashes(self.out)
                    out = self.root / tag
                    with patch.object(compression, "compression_maps",
                                      side_effect=AssertionError), \
                            self.assertRaisesRegex(ValueError, reason) as exc:
                        self._compress(out)
                    if path == marker:
                        self.assertIn(key, str(exc.exception))
                    self.assertEqual(frozen, tree_hashes(self.out))
                    self.assertFalse((out / "summary.json").exists())
                    self.assertEqual(read_json(out / "run.json")["status"],
                                     "failed")
                finally:
                    path.write_bytes(payload)
                    marker.write_bytes(original)

    def test_c25_recovers_inherited_windows_and_optional_absence(self):
        from facade_change.methods import compression

        original = runner.score_pair

        def interrupt(path, **kw):
            if kw["pair_id"] == self.options["pair_ids"][1]:
                raise KeyboardInterrupt
            return original(path, **kw)

        with patch.object(runner, "score_pair", interrupt), \
                self.assertRaises(KeyboardInterrupt):
            self._cli(self.out, "--all-conditions")
        self.assertEqual(len(read_json(self.out / "run.json")[
            "artifact_sha256"]), 4)
        with self.assertRaisesRegex(ValueError, "completed CD-010"):
            self._compress(self.root / "premature")
        retry = self.root / "retry"
        self._cli(retry, "--all-conditions", "--resume-from", str(self.out))
        borrower = self.root / "borrower"
        self._cli(borrower, "--all-conditions", "--resume-from", str(retry))
        original = [tree_hashes(p) for p in (self.out, retry, borrower)]
        out = self.root / "coded"
        with patch.object(compression, "_openzl",
                          side_effect=ImportError("test unavailable")):
            saved = self._compress(out, borrower, "--msdzip-run",
                                   str(retry / "run.json"))
        self.assertFalse(saved["msdzip"]["available"])
        self.assertIn("reason", saved["msdzip"])
        self.assertEqual(saved["comparisons"]["c25"], "incomplete")
        self.assertEqual(saved["comparisons"]["c25a"], "unavailable")
        self.assertEqual(saved["windows"]["eligible"], 0)
        self.assertEqual({r["origin"] for r in saved["per_pair"]},
                         {str(self.out), str(retry)})
        for row in saved["per_pair"]:
            self.assertNotIn("b11_openzl", row["variants"])
            self.assertNotIn("b11_msdzip", row["variants"])
            self.assertIn("xz", row["metrics"])
        self.assertEqual(original, [tree_hashes(p) for p in
                                    (self.out, retry, borrower)])

    def test_c25_rechecks_after_summary_and_fails_bad_stream(self):
        self._cli(self.out, "--all-conditions")
        source = read_json(self.out / "summary.json")["pairs"][0]
        path = Path(source["c25"]["path"])
        original = path.read_bytes()
        before = tree_hashes(self.out)
        for tag in ("input", "map", "table", "summary"):
            out = self.root / tag

            def damage(file, value):
                atomic_json(file, value)
                if file == out / "summary.json":
                    target = {
                        "input": path,
                        "map": out / value["per_pair"][0]["artifact_path"],
                        "table": out / value["windows"]["path"],
                        "summary": file,
                    }[tag]
                    target.write_bytes(target.read_bytes() + b"x")

            try:
                with self.subTest(tag=tag), \
                        patch.object(runner, "atomic_json", damage), \
                        self.assertRaisesRegex(
                            ValueError, "Input changed|Changed committed|"
                            "Invalid committed"):
                    self._compress(out)
            finally:
                path.write_bytes(original)
            self.assertFalse((out / "summary.json").exists())
            self.assertEqual(read_json(out / "run.json")["status"], "failed")
        with patch("facade_change.methods.compression._decode_xz",
                   return_value=b"bad"), \
                self.assertRaisesRegex(ValueError, "xz original.*round trip"):
            self._compress(self.root / "corrupt")
        self.assertFalse((self.root / "corrupt" / "summary.json").exists())
        self.assertEqual(tree_hashes(self.out), before)

    def _msdzip_fixture(self, tag, tasks, *, condition="original",
                        wrong_model=False, event="started"):
        """Issue an independent producer record for a single H1 NLL map."""
        module = importlib.import_module("facade_change.2026-10-04_msdzip_h0")
        batch = read_json(self.out / "experiment_contract.json")
        case = read_json(self.out / "summary.json")["pairs"][0]
        plan = read_json(case["c25"]["path"])
        key = "shift_0" if condition == "original" else condition
        group = plan["conditions"][key]
        pair = batch["pairs"][0]
        pid = pair["pair_id"]
        method = "msdzip_abs"
        uid = runner.digest([pid, method, "H1", condition])[:32]
        root = self.root / f"nll-{tag}"
        with np.load(plan["reference"]["path"]) as data:
            arrays = dict(reference=data["reference"])
        with np.load(group["source"]["path"]) as data:
            arrays.update(source=data["source"], support=data["support"])
        self.assertEqual(runner.payload_sha256(arrays), group["input_sha256"])
        raw = np.where(arrays["support"], 4., np.nan).astype(np.float32)
        arrays.update(scores=-np.expm1(-raw / 8), raw_scores=raw)
        model = dict(schema_version=1, kind="original_msdzip_h0_frozen",
                     representation="abs", checkpoint_path="procedural",
                     checkpoint_sha256="a" * 64, protocol=(
                         module.BLOCK_PROTOCOL if tag == "blocks9" else module.PROTOCOL),
                     source_commit=module.SOURCE_COMMIT,
                     source_sha256=module.SOURCE_SHA256)
        path = f"maps/{uid}.npz"
        row = dict(pair, unit_id=uid, hypothesis="H1", condition=condition,
                   method=method, variant="current_train", status="completed",
                   output_kind="score", method_metadata=model,
                   input_sha256=group["input_sha256"],
                   source_input_unit_id=pair["source_unit_id"],
                   source_artifact_sha256=pair["artifact_sha256"],
                   artifact_path=path,
                   artifact_sha256=atomic_npz(root / path, arrays))
        contract = dict(
            methods=[method], pair_ids=[pid], code_sha256={"mock": "b" * 64},
            manifest_sha256=batch["inputs"][str(
                self.options["prepared"] / "manifest.json")],
            selection_sha256=batch["inputs"][str(self.options["selection"])],
            models={method: dict(expected_metadata=model,
                                 model_files_sha256={"procedural": "a" * 64})})
        if tasks is not None:
            contract["tasks"] = tasks
        if wrong_model:
            row["method_metadata"] = dict(model, checkpoint_sha256="d" * 64)
        marker = root / "run.json"
        atomic_json(marker, dict(schema_version=1, kind="real_robustness_run",
                                 status="completed", contract=contract))
        runner._event(root, event, contract_sha256=runner.digest(contract))
        atomic_json(root / f"units/{uid}.json", row)
        atomic_json(root / "summary.json", dict(
            status="completed", pair_ids=[pid], results=[row]))
        return marker, root / path, raw

    def test_c25_rejects_transient_scoring_inputs(self):
        """A replacement confined to one read evades later path checks."""
        self._condition_fixture()
        self._cli(self.out, "--all-conditions")
        marker, nll, _ = self._msdzip_fixture("accepted", [["H1", "original"]])
        summary = read_json(self.out / "summary.json")
        windows = summary["pairs"][0]["c25"]
        plan = read_json(windows["path"])
        group = plan["conditions"]["shift_1"]
        b11 = next(r for r in summary["per_pair"]
                   if r["unit_id"] == group["units"]["block_11"])
        with np.load(group["masks"]["path"]) as masks:
            self.assertTrue(masks["support"][5, 5])
            self.assertFalse(masks["synthetic_occlusion"][5, 5])
        targets = {
            "plan": windows["path"],
            "source": group["source"]["path"],
            "reference": plan["reference"]["path"],
            "synthetic_occlusion": group["masks"]["path"],
            "scores": b11["artifact_path"],
            "raw_scores": nll,
        }
        read = runner._compression_bytes
        for key, path in targets.items():
            with self.subTest(key=key):
                out = self.root / f"transient-{key}"
                target = Path(path)
                original = target.read_bytes()
                expected = sha256(target)
                if key == "plan":
                    changed = copy.deepcopy(plan)
                    first = changed["conditions"]["shift_1"]["windows"][0]
                    first["window_id"] = "7" * 64
                    replacement = json.dumps(changed).encode()
                else:
                    with np.load(target, allow_pickle=False) as data:
                        arrays = dict(data)
                    if key in ("source", "reference"):
                        arrays[key][5, 5, 0] ^= 255
                    elif key == "synthetic_occlusion":
                        arrays[key][5, 5] = True
                    elif key == "scores":
                        arrays[key][5, 5] = float(arrays[key][5, 5] < .5)
                    else:
                        arrays[key][5, 5] = 6.
                        arrays["scores"][5, 5] = -np.expm1(-6. / 8)
                    buffer = io.BytesIO()
                    np.savez_compressed(buffer, **arrays)
                    replacement = buffer.getvalue()
                self.assertNotEqual(hashlib.sha256(replacement).hexdigest(),
                                    expected)
                hits = []

                def swap(file, checksum):
                    # Let MSDZip pass optional validation before substitution.
                    issued = (out / "experiment_contract.json").is_file()
                    if Path(file) != target or (key != "plan" and not issued):
                        return read(file, checksum)
                    hits.append(checksum)
                    try:
                        target.write_bytes(replacement)
                        return read(file, checksum)
                    finally:
                        target.write_bytes(original)

                with patch.object(runner, "_compression_bytes", swap), \
                        self.assertRaisesRegex(ValueError, "hash mismatch"):
                    self._compress(out, self.out, "--msdzip-run", str(marker))
                self.assertEqual(hits, [expected])
                self.assertEqual(sha256(target), expected)
                record = read_json(out / "run.json")
                self.assertEqual(record["status"], "failed")
                self.assertIn(str(target), record["error"])
                self.assertFalse((out / "summary.json").exists())

    def test_c25_only_compatible_saved_msdzip(self):
        self._cli(self.out, "--all-conditions")
        task = ["H1", "original"]
        marker, _, raw = self._msdzip_fixture("compatible", [task])
        saved = self._compress(self.root / "compatible", self.out,
                               "--msdzip-run", str(marker))
        first = saved["per_pair"][0]
        self.assertEqual(first["condition"], "shift_0")
        self.assertEqual([r for r in saved["per_pair"]
                          if "b11_msdzip" in r["variants"]], [first])
        if all(spec["available"] for spec in saved["codecs"].values()):
            self.assertEqual(first["comparison"], "full_five")
            self.assertEqual(saved["comparisons"]["full_groups"], 1)
        self.assertEqual(saved["comparisons"]["five_variants"], "unavailable")
        with np.load(self.root / "compatible" / first["artifact_path"]) as m:
            np.testing.assert_array_equal(m["msdzip_nll"], raw)
            np.testing.assert_allclose(m["b11_msdzip"],
                                       (m["b11"] - np.expm1(-raw / 8)) / 2)
        marker, _, _ = self._msdzip_fixture(
            "both", [["H0", "exposure"], ["H1", "exposure"]],
            condition="exposure", event="resumed")
        both = self._compress(self.root / "both", self.out,
                              "--msdzip-run", str(marker))
        self.assertEqual([(r["pair_id"], r["condition"])
                          for r in both["per_pair"]
                          if "b11_msdzip" in r["variants"]],
                         [(first["pair_id"], "exposure")])

        cases = [
            ("missing", None, "Missing MSDZip tasks"),
            ("empty", [], "nonempty list"),
            ("unrelated", [["H1", "exposure"]], "Undeclared"),
            ("h0", [["H0", "original"]], "Undeclared"),
            ("malformed", [task, ["H1"]], "Malformed"),
            ("duplicate", [task, task], "Duplicate"),
            ("wrong-model", [task], "checkpoint_sha256"),
            ("blocks9", [task], "Incompatible MSDZip"),
        ]
        for tag, tasks, reason in cases:
            with self.subTest(tag=tag):
                marker, _, _ = self._msdzip_fixture(
                    tag, tasks, wrong_model=tag == "wrong-model")
                out = self.root / tag
                invalid = self._compress(out, self.out, "--msdzip-run",
                                         str(marker))
                self.assertEqual(invalid["status"], "completed")
                self.assertFalse(invalid["msdzip"]["available"])
                self.assertEqual(invalid["comparisons"]["full_groups"], 0)
                self.assertEqual(invalid["comparisons"]["reduced_groups"], 20)
                row = invalid["per_pair"][0]
                self.assertIn(reason, row["unavailable"]["msdzip_nll"])
                self.assertFalse(any("msdzip" in v for v in row["variants"]))
                with np.load(out / row["artifact_path"]) as data:
                    self.assertIn("xz", data)
                    self.assertFalse(any("msdzip" in k for k in data.files))

    def test_c25_common_populations_weight_buildings_equally(self):
        rows = []
        for i, (building, value) in enumerate((("a", 0.), ("a", 1.),
                                              ("b", 1.))):
            metrics = {k: dict(ap=value, ap_delta_vs_b11=0., median=None,
                               median_delta_vs_b11=None,
                               mean_abs_delta_vs_shift_0=0.)
                       for k in ("b11", "b11_zstd")}
            rows.append(dict(pair_id=str(i), condition="shift_1",
                             variants=list(metrics), building_id=building,
                             comparison="reduced", metrics=metrics))
        result, = runner._comparison_groups(rows)
        self.assertEqual(result["buildings"]["a"]["ap"]["pair_ids"],
                         ["0", "1"])
        self.assertEqual(result["building_means"]["ap"]["count"], 2)
        self.assertEqual(result["building_means"]["ap"]["means"]["b11"], .75)
        self.assertIsNone(result["building_means"]["median"]["means"])

    def test_matrix_distinguishes_archives_even_with_identical_rgb(self):
        self._prepare_equal_archives()
        first, second = self.records[0], self.records[4]
        records = self.snapshot / "2026-10-17_source_units.json"
        result = runner.score_pairs(self.out, all_conditions=True,
                                    **self.options)
        self.assertEqual(result["matched"]["case_count"], 20)
        left, right = result["pairs"]
        self.assertEqual(left["input_sha256"], right["input_sha256"])

        for tag, prefix in (("same", ""), ("alias", "./")):
            second.update(artifact_path=prefix + first["artifact_path"],
                          artifact_sha256=first["artifact_sha256"])
            atomic_json(records, self.records)
            opts = self._prepared(tag)
            with self.subTest(tag=tag), patch.object(
                    runner, "score_pair", side_effect=AssertionError):
                with self.assertRaises(ValueError) as exc:
                    runner.score_pairs(self.root / (tag + "-out"),
                                       all_conditions=True, **opts)
                for label in (*opts["pair_ids"], first["artifact_path"]):
                    self.assertIn(label, str(exc.exception))

    def test_matrix_rejects_links_only_between_selected_archives(self):
        self._prepare_equal_archives()
        ids = self.options["pair_ids"]
        prepared = self.options["prepared"]
        pairs = read_json(prepared / "manifest.json")["pairs"]
        selected = {p["pair_id"]: p for p in pairs}
        for root, rows in ((self.source, (self.records[0], self.records[4])),
                           (prepared, [selected[i] for i in ids])):
            src, dst = (root / row["artifact_path"] for row in rows)
            self.assertFalse(src.samefile(dst))
            self.assertEqual(sha256(src), sha256(dst))
            for link in (os.link, os.symlink):
                with self.subTest(root=root, link=link):
                    dst.unlink()
                    link(src, dst)
                    self.assertTrue(src.samefile(dst))
                    if link == os.link:
                        self.assertNotEqual(src.resolve(), dst.resolve())
                        subset = dict(self.options, pair_ids=ids[:1])
                        result = runner.score_pairs(
                            self.root / f"single-{root.name}",
                            all_conditions=True, **subset)
                        self.assertEqual(len(result["per_pair"]), 90)
                    out = self.root / f"{root.name}-{link.__name__}"
                    error = self._assert_matrix_rejected(out, "same archive")
                    for label in (*ids, str(src), str(dst)):
                        self.assertIn(label, error)
            dst.unlink()
            shutil.copyfile(src, dst)

    def test_matrix_checks_prepared_alias_and_native_crop_before_scoring(self):
        manifest = read_json(self.options["prepared"] / "manifest.json")
        first = next(p for p in manifest["pairs"]
                     if p["source_unit_id"] == "rgb-0-1")
        with patch.object(runner, "score_pair", side_effect=AssertionError):
            self._select_frames(
                manifest, (1, 2), artifact_path="./" + first["artifact_path"],
                artifact_sha256=first["artifact_sha256"])
            with self.assertRaisesRegex(ValueError, first["artifact_path"]):
                self._cli(self.root / "alias", "--all-conditions")
            for i, crop in enumerate(([0, 0, 1, 1], [40, 0, 12, 8],
                                      [False, 0, 12, 8], [0, 0, 12., 8],
                                      [0, -1, 12, 8], [0, 0, 12])):
                with self.subTest(crop=crop):
                    self._select_frames(manifest, (1, 2), crop_xywh=crop)
                    with self.assertRaisesRegex(ValueError, "crop_xywh"):
                        self._cli(self.root / f"crop-{i}", "--all-conditions")

    def test_all_conditions_batch_parity_and_resume(self):
        import csv
        from facade_change.methods.dinov2 import DINOv2Scorer

        self._condition_fixture()
        ids = self.options["pair_ids"]
        original = DINOv2Scorer.compare_layers
        attempted = []

        def fail_second(scorer, *args, **kwargs):
            maps, final = original(scorer, *args, **kwargs)
            attempted.append(1)
            if len(attempted) == 11:
                maps[11][0, 0] += .01
            return maps, final

        with patch.object(DINOv2Scorer, "compare_layers", fail_second), \
                self.assertRaises(SystemExit) as exc:
            self._cli(self.out, "--all-conditions")
        self.assertEqual(exc.exception.code, 1)
        failed = read_json(self.out / "summary.json")
        self.assertEqual(failed["status"], "completed_with_failures")
        self.assertEqual(failed["work"]["backbone_passes"], 22)
        self.assertEqual([r["pair_id"] for r in failed["per_pair"]], [ids[0]] * 90)
        self.assertIn("parity failed", failed["pairs"][1]["reason"])
        for matched in failed["matched"]["by_condition"]:
            self.assertEqual((matched["requested"], matched["pair_ids"]), (2, ids[:1]))
        discarded = Path(failed["pairs"][1]["children"]["pair"]["path"])
        next((discarded / "maps").glob("*.npz")).unlink()
        frozen = tree_hashes(self.out)
        retry = self.root / "resume-matrix"
        with patch.object(self.model, "forward_features",
                          wraps=self.model.forward_features) as calls:
            self._cli(retry, "--all-conditions", "--resume-from", str(self.out))
        result = read_json(retry / "summary.json")
        self.assertEqual((calls.call_count, result["work"]["backbone_passes"]), (20, 20))
        self.assertEqual((result["work"]["reused"], result["work"]["extractions"]), (1, 10))
        self.assertEqual(tree_hashes(self.out), frozen)
        self.assertEqual(result["status"], "completed")
        self.assertEqual([p["reused"] for p in result["pairs"]], [True, False])
        self.assertEqual(result["matched"]["case_count"], 20)
        for matched in result["matched"]["by_condition"]:
            self.assertEqual((matched["pair_ids"], matched["building_count"]), (ids, 2))
        keys = [(pid, spec["id"], v) for pid in ids for spec in prep.CONTROL_SPECS
                for v in result["variants"]]
        with (retry / "per_pair.csv").open(encoding="utf-8") as stream:
            for rows in (result["per_pair"], csv.DictReader(stream)):
                self.assertEqual([(r["pair_id"], r["condition"], r["variant"]) for r in rows], keys)
        self.assertEqual(len(set(keys)), 180)
        legacy = runner.score_pairs(self.root / "classic", **self.options)
        self.assertEqual(sum(len(p["maps"]) for p in legacy["pairs"]), 18)
        self.assertNotIn("all_conditions", read_json(self.root / "classic/request.json"))
        for i, pair in enumerate(result["pairs"]):
            self.assertEqual(len(pair["parity"]), 10)
            self.assertTrue(all(p["passed"] and p["max_abs_error"] <= 1e-6 and p["shared_pixels"]
                                for p in pair["parity"]))
            rgb = self.root / f"single-rgb-{i}"
            runner.score_pair(rgb, pair_id=ids[i], prepared=self.options["prepared"],
                              selection=self.options["selection"])
            single = runner.compare_layers(
                self.root / f"single-layers-{i}", pair_run=rgb, pair_id=ids[i],
                source_root=self.dino, checkpoint_path=self.checkpoint, include_mean=True,
                layer_head="diagnostic", layer_weights=self.options["layer_weights"],
                all_conditions=True)
            self.assertEqual(sha256(pair["c25"]["path"]), pair["c25"]["sha256"])
            plan = read_json(pair["c25"]["path"])
            self._check_windows(plan, i)
            batch = [r for r in result["per_pair"] if r["pair_id"] == ids[i]]
            self.assertEqual(len(batch), 90)
            for actual, expected in zip(batch, single["per_pair"]):
                name, condition = expected["variant"], expected["condition"]
                group = plan["conditions"][condition]
                self.assertEqual(actual["grid_id"], group["grid_id"])
                self.assertEqual(group["units"][name], actual["unit_id"])
                for key in ("pair_id", "condition", "variant", "status", "reason", "unit_id",
                            "input_sha256", "scores_sha256", "support_sha256", "evaluable_sha256",
                            "average_precision", "average_precision_reason", "stable_scores",
                            "valid_pixels", "stable_pixels", "positive_pixels", "known_pixels",
                            "synthetic_occluded_pixels", "threshold_reason"):
                    self.assertEqual(actual.get(key), expected.get(key), key)
                self.assertIsNone(actual["threshold"])
                self.assertIsNone(actual["visible_pixels"])
                self.assertFalse({"fp", "fpr", "tp", "fn", "tn", "operator"} & actual.keys())
                with np.load(actual["artifact_path"]) as a, np.load(expected["score_path"]) as b:
                    self.assertNotIn("prediction", a)
                    if condition != "shift_0" or name not in ("rgb_diff", "ssim"):
                        self.assertNotIn("reference", a)
                        self.assertEqual("source" in a, name == "rgb_diff")
                    for key in b.files:
                        if key in ("reference", "source"):
                            ref = plan["reference"] if key == "reference" else group["source"]
                            with np.load(ref["path"]) as data:
                                np.testing.assert_array_equal(data[key], b[key])
                        else:
                            np.testing.assert_array_equal(a[key], b[key])
                    g = a["support"]
                    self.assertTrue(np.isfinite(a["scores"][g]).all())
                    self.assertTrue(np.isnan(a["scores"][~g]).all())
                    np.testing.assert_array_equal(a["method_support"], g)
                    base = legacy["pairs"][i]["maps"][name]
                    with np.load(base["artifact_path"]) as clean:
                        if condition == "shift_0":
                            for key in ("scores", "support", "evaluable",
                                        "method_support", "labels"):
                                np.testing.assert_array_equal(a[key], clean[key])
                        common = g & clean["support"]
                        if condition == "occlusion":
                            common &= ~a["synthetic_occlusion"]
                        delta = np.abs(a["scores"][common] - clean["scores"][common])
                        self.assertEqual(actual["common_pixels"], int(common.sum()))
                        self.assertEqual(actual["valid_loss_vs_shift_0"],
                                         int(clean["evaluable"].sum() - a["evaluable"].sum()))
                        self.assertEqual(actual["mean_abs_delta_vs_shift_0"],
                                         float(delta.mean(dtype=np.float64)))

    def _check_windows(self, plan, index):
        reference = plan["reference"]
        with np.load(reference["path"]) as data:
            early = data["reference"]
        self.assertEqual(early.dtype, np.uint8)
        self.assertEqual(hashlib.sha256(early.tobytes()).hexdigest(), reference["array_sha256"])
        for condition, group in plan["conditions"].items():
            for key in ("source", "masks"):
                self.assertEqual(sha256(group[key]["path"]), group[key]["sha256"])
            with np.load(group["source"]["path"]) as data:
                late = data["source"]
            self.assertEqual(hashlib.sha256(late.tobytes()).hexdigest(),
                             group["source"]["array_sha256"])
            with np.load(group["masks"]["path"]) as data:
                for key, expected in group["masks"]["arrays"].items():
                    self.assertEqual(hashlib.sha256(data[key].tobytes()).hexdigest(), expected)
                valid = data["support"] & ~data["synthetic_occlusion"]
            windows = {r["window_id"]: r for r in group["windows"]}
            self.assertEqual(len(windows), 6)
            for y in (0, 16):
                for x in (0, 16, 32):
                    key = json.dumps([group["grid_id"], x, y], separators=(",", ":"))
                    uid = hashlib.sha256(key.encode()).hexdigest()[:32]
                    window = windows[uid]
                    region = np.s_[y:y + 32, x:x + 32]
                    h, w = valid[region].shape
                    self.assertEqual(window["xywh"], [x, y, w, h])
                    self.assertEqual((window["pad_right"], window["pad_bottom"]), (32 - w, 32 - h))
                    self.assertEqual(window["valid_fraction"], valid[region].sum() / 1024)
                    if not index:
                        self.assertEqual((h, w), (32, 32))
                    diff = np.abs(late[region].astype(np.int16) - early[region])
                    if not index and not x and not y and condition == "shift_0":
                        self.assertTrue(valid[0, 0])
                        self.assertEqual(diff[0, 0, 0], 255)
        if index:
            self.assertEqual((w, h), (27, 29))

    def test_matrix_rechecks_frozen_inputs_and_resume_identity(self):
        self._condition_fixture()
        opts = dict(self.options, all_conditions=True)
        result = runner.score_pairs(self.out, **opts)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["work"]["backbone_passes"], 40)
        pair = result["pairs"][0]
        plan = read_json(pair["c25"]["path"])
        archive = plan["conditions"]["jpeg"]["source"]["path"]
        row = result["per_pair"][-1]
        selection = opts["selection"]
        frozen = tree_hashes(self.out)
        with patch.object(self.model, "forward_features", side_effect=AssertionError):
            for tag, change in (("order", dict(pair_ids=opts["pair_ids"][::-1])),
                                ("mode", dict(all_conditions=False))):
                with self.subTest(tag=tag), self.assertRaisesRegex(ValueError, "batch history"):
                    runner.score_pairs(self.root / tag, resume_from=self.out,
                                       **dict(opts, **change))
            with self.assertRaisesRegex(ValueError, "selection order"):
                reversed_ids = opts["pair_ids"][::-1]
                runner.score_pairs(self.root / "reversed", **dict(opts, pair_ids=reversed_ids))
            for tag, file in (("rgb", archive), ("windows", pair["c25"]["path"]),
                              ("map", row["artifact_path"]), ("selection", selection)):
                path = Path(file)
                original = path.read_bytes()
                try:
                    if tag == "rgb":
                        with np.load(path) as data:
                            arrays = dict(data)
                        arrays["source"][0, 0, 0] ^= 1
                        atomic_npz(path, arrays)
                    elif tag == "windows":
                        changed = copy.deepcopy(plan)
                        changed["conditions"]["shift_0"]["windows"][1]["xywh"][0] += 1
                        atomic_json(path, changed)
                    else:
                        path.write_bytes(original + b" ")
                    with self.subTest(tag=tag), self.assertRaises(ValueError):
                        runner.score_pairs(self.root / tag, resume_from=self.out, **opts)
                finally:
                    path.write_bytes(original)
            clean = runner.score_pairs(self.root / "all-reused", resume_from=self.out, **opts)
        self.assertEqual((clean["work"]["reused"], clean["work"]["backbone_passes"]), (2, 0))
        self.assertTrue(all(row["reused"] for row in clean["per_pair"]))
        self.assertEqual(tree_hashes(self.out), frozen)

    def test_matrix_rejects_wrong_owner_index_before_retry(self):
        opts = dict(self.options, all_conditions=True)
        original = runner.score_pair

        def fail_second(path, **kw):
            if kw["pair_id"] == opts["pair_ids"][1]:
                raise ValueError("second pair needs retry")
            return original(path, **kw)

        with patch.object(runner, "score_pair", fail_second):
            partial = runner.score_pairs(self.out, **opts)
        self.assertEqual(partial["status"], "completed_with_failures")
        pair = partial["pairs"][0]
        row = partial["per_pair"][-1]
        self._check_owner_rejections([
            pair["c25"]["path"], row["artifact_path"], row["unit_path"],
            Path(pair["children"]["layers"]["path"]) / "per_pair.csv"])

    def test_matrix_checks_second_pair_documents_before_any_reuse(self):
        self._cli(self.out, "--all-conditions")
        second = read_json(self.out / "summary.json")["pairs"][1]
        documents = []
        for child in second["children"].values():
            root = Path(child["path"])
            files = read_json(root / "run.json")["artifact_sha256"]
            documents.extend(root / key for key in files
                             if len(Path(key).parts) == 1)
        self.assertEqual(len(documents), 7)
        self._check_owner_rejections(documents)

    def _check_owner_rejections(
            self, files, actions=("missing", "wrong", "malformed")):
        marker = self.out / "run.json"
        saved = marker.read_bytes()
        try:
            for i, path in enumerate(files):
                name = str(Path(path).relative_to(self.out))
                for action in actions:
                    with self.subTest(name=name, action=action):
                        changed = json.loads(saved)
                        index = changed["artifact_sha256"]
                        if action == "missing":
                            del index[name]
                        else:
                            index[name] = "0" * 64 if action == "wrong" else 1
                        atomic_json(marker, changed)
                        out = self.root / f"retry-{i}-{action}"
                        frozen = tree_hashes(self.out)
                        error = self._assert_matrix_rejected(
                            out, "Owner index mismatch",
                            "--resume-from", str(self.out))
                        self.assertIn(name, error)
                        self.assertEqual(tree_hashes(self.out), frozen)
        finally:
            marker.write_bytes(saved)

    def test_matrix_reuses_sparse_interruption_through_three_generations(self):
        opts = dict(self.options, all_conditions=True)
        original = runner.score_pair

        def interrupt(path, **kw):
            if kw["pair_id"] == opts["pair_ids"][1]:
                raise KeyboardInterrupt
            return original(path, **kw)

        with patch.object(runner, "score_pair", interrupt), \
                self.assertRaises(KeyboardInterrupt):
            runner.score_pairs(self.out, **opts)
        saved = read_json(self.out / "summary.json")
        self.assertEqual(saved["status"], "interrupted")
        self.assertEqual(len(saved["per_pair"]), 90)
        entries = read_json(self.out / "run.json")["artifact_sha256"]
        self.assertEqual(set(entries), {"request.json", "summary.json",
                                        "experiment_contract.json",
                                        "per_pair.csv"})
        child = saved["pairs"][0]["children"]["pair"]
        self._check_owner_rejections([Path(child["path"]) / "summary.json"],
                                     actions=("wrong",))
        previous = self.out
        for i, expected in enumerate((20, 0, 0)):
            frozen = tree_hashes(previous)
            out = self.root / f"continuation-{i}"
            with patch.object(self.model, "forward_features",
                              wraps=self.model.forward_features) as calls:
                result = runner.score_pairs(out, resume_from=previous, **opts)
            self.assertEqual(calls.call_count, expected)
            self.assertEqual(result["work"]["backbone_passes"], expected)
            self.assertEqual(result["work"]["reused"], 2 if i else 1)
            self.assertEqual(result["pairs"][0]["origin"], str(self.out))
            self.assertEqual(tree_hashes(previous), frozen)
            previous = out

    def test_matrix_late_changes_and_shared_selection(self):
        first, second = self.options["pair_ids"]
        real = runner.score_pair
        selection = self.options["selection"]

        def change(path, **kwargs):
            if kwargs["pair_id"] == second:
                if kind == "selection":
                    target = selection
                elif kind == "windows":
                    target, = (out / "windows").glob("*.json")
                else:
                    layers, = (out / "children").glob(f"*-{first}-layers")
                    row = next(r for r in read_json(layers / "summary.json")["per_pair"]
                               if r["condition"] == "blur" and r["variant"] == kind)
                    target = Path(row["score_path"])
                with target.open("ab") as stream:
                    stream.write(b" ")
            return real(path, **kwargs)

        for kind in ("windows", "rgb_diff", "block_8", "selection"):
            out = self.root / kind
            with self.subTest(kind=kind), patch.object(runner, "score_pair", change):
                if kind == "selection":
                    with self.assertRaisesRegex(ValueError, "reviewed_selection"):
                        self._cli(out, "--all-conditions")
                    self.assertEqual(read_json(out / "run.json")["status"], "failed")
                    self.assertFalse((out / "summary.json").exists())
                    continue
                with self.assertRaises(SystemExit) as exc:
                    self._cli(out, "--all-conditions")
                self.assertEqual(exc.exception.code, 1)
                result = read_json(out / "summary.json")
                self.assertEqual(result["status"], "completed_with_failures")
                self.assertIn("Hash mismatch", result["pairs"][0]["reason"])
                self.assertEqual([r["pair_id"] for r in result["per_pair"]], [second] * 90)
                self.assertEqual(result["matched"]["case_count"], 10)

    def test_matrix_rechecks_published_links_after_csv(self):
        original = runner._finish_matrix

        def change_after_join(store, index):
            original(store, index)
            path = Path(index["pairs"][0]["c25"]["path"])
            path.write_bytes(path.read_bytes() + b" ")

        with patch.object(runner, "_finish_matrix", change_after_join), self.assertRaisesRegex(
                ValueError, "Hash mismatch.*windows"):
            self._cli(self.out, "--all-conditions")
        self.assertEqual(read_json(self.out / "run.json")["status"], "failed")
        self.assertFalse((self.out / "summary.json").exists())

    def test_matrix_rejects_short_csv_before_commit(self):
        from scripts.real_eval import robustness_report as report

        write = report.write_csv
        path = self.out / "per_pair.csv"

        def truncate(target, rows):
            write(target, rows[:-1] if target == path else rows)

        with patch.object(report, "write_csv", truncate), \
                self.assertRaisesRegex(ValueError, "per_pair.csv"):
            self._cli(self.out, "--all-conditions")
        self.assertEqual(read_json(self.out / "run.json")["status"], "failed")
        self.assertFalse((self.out / "summary.json").exists())
        self.assertTrue(path.is_file())

    def test_matrix_rechecks_summary_and_links_at_publication(self):
        write = runner.atomic_json
        for kind in ("summary", "map", "window", "request", "selection"):
            out = self.root / kind
            changed = []

            def corrupt(path, obj):
                write(path, obj)
                if path != out / "summary.json":
                    return
                target = {
                    "summary": path,
                    "map": Path(obj["per_pair"][0]["artifact_path"]),
                    "window": Path(obj["pairs"][0]["c25"]["path"]),
                    "request": out / "request.json",
                    "selection": self.options["selection"],
                }[kind]
                changed.append(target)
                if kind == "summary":
                    doc = read_json(path)
                    doc["matched"]["case_count"] = 999
                    write(path, doc)
                elif kind == "map":
                    target.unlink()
                else:
                    with target.open("ab") as stream:
                        stream.write(b" ")

            with self.subTest(kind=kind), patch.object(
                    runner, "atomic_json", corrupt):
                with self.assertRaises((OSError, ValueError)):
                    self._cli(out, "--all-conditions")
                run = read_json(out / "run.json")
                self.assertEqual(run["status"], "failed")
                self.assertEqual(len(changed), 1)
                self.assertIn(changed[0].name, run["error"])
                self.assertFalse((out / "summary.json").exists())
                self.assertTrue((out / "children").is_dir())

    def test_matrix_gap_excludes_only_the_affected_nine(self):
        from facade_change.methods.dinov2 import DINOv2Scorer

        self._condition_fixture()
        compare = DINOv2Scorer.compare_layers
        calls = []

        def gap(scorer, *args, **kwargs):
            maps, final = compare(scorer, *args, **kwargs)
            calls.append(1)
            if len(calls) == 1:
                maps[5][6, 9] = np.nan  # Geometric support with an unknown label.
            return maps, final

        with patch.object(DINOv2Scorer, "compare_layers", gap):
            result = runner.score_pairs(self.out, all_conditions=True, **self.options)
        self.assertEqual(result["status"], "completed_with_failures")
        self.assertEqual(result["matched"]["case_count"], 19)
        self.assertEqual(result["matched"]["by_condition"][0]["pair_count"], 1)
        self.assertEqual(len(result["per_pair"]), 180)
        first = result["per_pair"][:9]
        self.assertEqual(first[3]["lost_geometric_pixels"], 1)
        self.assertEqual(first[3]["lost_valid_pixels"], 0)
        self.assertTrue(all(row["status"] == "unavailable" for row in first[-3:]))
        self.assertTrue(all(row["mean_abs_delta_vs_shift_0"] is None
                            for row in result["per_pair"][15:18]))
        ids = self.options["pair_ids"]
        shift = result["matched"]["by_condition"][1]
        self.assertEqual(shift["pair_ids"], ids)
        field = "mean_abs_delta_vs_shift_0"
        self.assertEqual(shift["paired_ids"][field], ids[1:])
        self.assertEqual(shift["paired_ids"]["delta_ap_vs_shift_0"], [])
        stable = "delta_stable_median_vs_shift_0"
        self.assertEqual(shift["paired_ids"][stable], ids[1:])
        paired = [r for r in result["per_pair"] if r["pair_id"] == ids[1]
                  and r["condition"] == "shift_1"]
        self.assertEqual(len(paired), 9)
        for row in paired:
            values = shift["maps"][row["variant"]]
            for metric in (field, stable):
                self.assertEqual(values[metric + "_building_count"], 1)
                self.assertEqual(values["building_mean_" + metric],
                                 row[metric])
            self.assertIsNone(values["building_mean_delta_ap_vs_shift_0"])
            self.assertEqual(values["valid_loss_vs_shift_0_building_count"], 2)

    def test_matrix_averages_changes_within_each_building_first(self):
        self._condition_fixture()
        manifest = read_json(self.options["prepared"] / "manifest.json")
        units = {p["source_unit_id"]: p["pair_id"] for p in manifest["pairs"]}
        ids = [units[k] for k in ("rgb-0-1", "rgb-0-2", "rgb-1-2")]
        selection = self.options["selection"]
        atomic_json(selection, dict(read_json(selection), pair_ids=ids))
        self.options["pair_ids"] = ids
        result = runner.score_pairs(self.out, all_conditions=True,
                                    **self.options)
        rows = result["per_pair"]
        self.assertEqual(len(rows), 270)
        field = "mean_abs_delta_vs_shift_0"
        for group in result["matched"]["by_condition"]:
            self.assertEqual(group["paired_ids"][field], ids)
            for variant, values in group["maps"].items():
                a, b, c = [r[field] for r in rows if r["variant"] == variant
                           and r["condition"] == group["condition"]]
                self.assertEqual(values[field + "_building_count"], 2)
                self.assertAlmostEqual(values["building_mean_" + field],
                                       ((a + b) / 2 + c) / 2, places=14)

    def test_two_mocked_chains_match_all_nine_maps(self):
        originals = []
        for i, pair_id in enumerate(self.options["pair_ids"]):
            rgb, layers = self.root / f"rgb-{i}", self.root / f"layers-{i}"
            baseline = runner.score_pair(rgb, pair_id=pair_id, prepared=self.options["prepared"],
                                         selection=self.options["selection"])
            comparison = runner.compare_layers(
                layers, pair_run=rgb, pair_id=pair_id, source_root=self.dino,
                checkpoint_path=self.checkpoint, layer_weights=LayerRunTests.weights,
                layer_head="diagnostic")
            originals.append([(rgb, r) for r in baseline["per_pair"]] +
                             [(layers, r) for r in comparison["per_pair"]])
        with patch.object(self.model, "forward_features",
                          wraps=self.model.forward_features) as calls:
            result = runner.score_pairs(self.out, **self.options)
        self.assertEqual(calls.call_count, 4)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["work"]["backbone_passes"], 4)
        self.assertEqual(set(result["work"]["separate_map_seconds"]),
                         set(result["variants"][:2] + result["variants"][-3:]))
        self.assertEqual(len(result["pairs"]), 2)
        for i, case in enumerate(result["pairs"]):
            self.assertEqual(case["pair_id"], self.options["pair_ids"][i])
            self.assertEqual(len(case["maps"]), 9)
            for root, row in originals[i]:
                name = row.get("variant", row["method"])
                item = case["maps"][name]
                self.assertEqual(item["unit_id"], row["unit_id"])
                self.assertEqual(item["input_sha256"], row["input_sha256"])
                self.assertEqual(item["threshold_reason"], "no_authorised_frozen_threshold")
                self.assertFalse({"fp", "fn", "tp", "fpr", "tn"} & item.keys())
                source = root / row["artifact_path"]
                with np.load(source) as a, np.load(item["artifact_path"]) as b:
                    self.assertNotIn("prediction", b)
                    for key in ("scores", "support", "evaluable", "labels", "method_support"):
                        np.testing.assert_array_equal(a[key], b[key])
                    y, x = b["labels"], b["scores"]
                    np.testing.assert_array_equal(np.isfinite(x), b["support"])
                    np.testing.assert_array_equal(b["evaluable"], b["support"] & (y != 255))
                    self.assertEqual(item["positive_pixels"], (y == 1).sum())
                    self.assertEqual(item["valid_pixels"], (y != 255).sum())
                    self.assertEqual(item["stable_pixels"], (y == 0).sum())
                    for field, q in (("median", .5), ("p95", .95), ("p99", .99)):
                        self.assertEqual(item["stable_scores"][field], np.quantile(x[y == 0], q))
                    if i == 1:
                        if name == "rgb_diff":
                            self.assertLess(np.unique(x[y == 0]).size, item["stable_pixels"])
                        self.assertIsNone(item["average_precision"])
                        self.assertEqual(item["average_precision_reason"], "no_changed_pixels")
                    else:
                        ap = np.mean([y[(x >= s) & (y != 255)].mean() for s in x[y == 1]])
                        self.assertAlmostEqual(item["average_precision"], ap)
        self.assertEqual(result["matched"]["pair_count"], 2)
        self.assertEqual(result["matched"]["building_count"], 2)
        self.assertEqual(result["matched"]["ap_pair_count"], 1)
        self.assertEqual(result["matched"]["ap_building_count"], 1)
        self.assertEqual(result["matched"]["stable_pair_count"], 2)
        positive = result["pairs"][0]["maps"]
        for name, row in result["matched"]["maps"].items():
            self.assertEqual(row["building_mean_ap"], positive[name]["average_precision"])
            self.assertEqual(row["delta_ap_vs_rgb_diff"], positive[name]["average_precision"]
                             - positive["rgb_diff"]["average_precision"])

    def _cli(self, out, *extra):
        opts = self.options
        with contextlib.redirect_stdout(io.StringIO()):
            real_robustness.main([
                "score-pairs", "--prepared", str(opts["prepared"]),
                "--selection", str(opts["selection"]), "--pair-ids", *opts["pair_ids"],
                "--source-root", str(self.dino), "--checkpoint-path", str(self.checkpoint),
                "--layer-weights", *map(str, opts["layer_weights"]), "--layer-head", "diagnostic",
                "--out", str(out), *extra])

    def test_rejects_bad_requests_before_scoring_and_preserves_broad_defaults(self):
        ids = self.options["pair_ids"]
        with patch.object(runner, "score_pair", side_effect=AssertionError), \
                patch.object(runner, "compare_layers", side_effect=AssertionError):
            invalid = [dict(pair_ids=[]), dict(pair_ids=ids * 2),
                       dict(pair_ids=[ids[0], "unreviewed"]), dict(layer_head=None),
                       dict(layer_weights=[.25] * 4)]
            for i, changes in enumerate(invalid):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    runner.score_pairs(self.root / f"bad-{i}", **dict(self.options, **changes))
            for flags in (("--passport", "x1"), ("--fixture-run", "controls"),
                          ("--pair-ids", ids[0]), ("--layer-head", "diagnostic")):
                with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit):
                    self._cli(self.out, *flags)
        with patch.object(runner, "run", return_value={}) as broad, \
                contextlib.redirect_stdout(io.StringIO()):
            real_robustness.main(["run", "--prepared", "p", "--selection", "s", "--out", "out"])
        broad.assert_called_once_with("p", "s", "out", methods=None, geoscd_run=None,
                                      resume=False, retry_failed=False, device=None)
        self.assertEqual(runner.DEFAULT_METHODS, ("rgb_diff", "ssim", "lpips", "dinov2",
                                                 "semantic_dino", "anychange", "geoscd",
                                                 "msdzip_abs"))

    def test_preflight_all_pairs_before_any_owner(self):
        import shutil

        for change in ("test", "view", "time", "unit", "pair", "payload", "selection", "source"):
            with self.subTest(change=change), patch.object(runner, "score_pair",
                                                           side_effect=AssertionError):
                root = self.root / f"bad-{change}"
                shutil.copytree(self.options["prepared"], root)
                path = root / "manifest.json"
                manifest = read_json(path)
                selection = root / "reviewed_selection.json"
                doc = read_json(selection)
                pair = next(r for r in manifest["pairs"] if r["pair_id"] == doc["pair_ids"][1])
                if change == "test":
                    pair["split"] = "test"
                elif change == "view":
                    pair["view_id"] = ""
                elif change == "time":
                    pair["source_year"] = pair["reference_year"]
                elif change == "unit":
                    pair["source_unit_id"] = "rgb-0-1"
                elif change == "pair":
                    pair["pair_id"] = doc["pair_ids"][1] = "pair-stale"
                elif change == "payload":
                    artifact = root / pair["artifact_path"]
                    with np.load(artifact) as saved:
                        data = dict(saved)
                    data["source"][0, 0, 0] ^= 1
                    pair["artifact_sha256"] = atomic_npz(artifact, data)
                elif change == "selection":
                    doc["reviewed"] = False
                elif change == "source":
                    manifest["source_records"][0]["artifact_sha256"] = "0" * 64
                atomic_json(path, manifest)
                doc["manifest_sha256"] = sha256(path)
                atomic_json(selection, doc)
                atomic_json(root / "run.json", dict(read_json(root / "run.json"),
                                                    manifest_sha256=doc["manifest_sha256"]))
                opts = dict(self.options, prepared=root, selection=selection,
                            pair_ids=doc["pair_ids"])
                with self.assertRaises(ValueError):
                    runner.score_pairs(self.root / f"out-{change}", **opts)

    def _select_frames(self, manifest, frames, **changes):
        root = self.options["prepared"]
        data = copy.deepcopy(manifest)
        by_unit = {p["source_unit_id"]: p for p in data["pairs"]}
        pairs = [by_unit[f"rgb-0-{frame}"] for frame in frames]
        pairs[-1].update(changes)
        atomic_json(root / "manifest.json", data)
        digest = sha256(root / "manifest.json")
        ids = self.options["pair_ids"] = [p["pair_id"] for p in pairs]
        selection = self.options["selection"]
        atomic_json(selection, dict(read_json(selection), manifest_sha256=digest, pair_ids=ids))
        state = root / "run.json"
        atomic_json(state, dict(read_json(state), manifest_sha256=digest))

    def test_adjacent_transitions_share_one_frame(self):
        self._select_frames(read_json(self.options["prepared"] / "manifest.json"), (1, 2))
        with patch.object(self.model, "forward_features",
                          wraps=self.model.forward_features) as calls:
            self._cli(self.out)
        result = read_json(self.out / "summary.json")
        self.assertEqual((result["status"], calls.call_count), ("completed", 4))
        first, second = result["pairs"]
        self.assertEqual(first["source_image_id"], second["reference_image_id"])
        self.assertEqual(first["source_year"], second["reference_year"])
        self.assertEqual(result["matched"]["pair_count"], 2)
        self.assertEqual(result["matched"]["building_count"], 1)

    def test_conflicting_sequence_positions_precede_both_owners(self):
        manifest = read_json(self.options["prepared"] / "manifest.json")
        cases = [
            (2, dict(reference_image_id=999), "image ID or year"),
            (2, dict(reference_image_id=999, view_id="other-view"), "building, view or crop"),
            (2, dict(reference_image_id=999, reference_year=1999, years=[1999, 2002]),
             "image ID or year"),
            (2, dict(crop_xywh=[1, 0, 12, 8]), "building, view or crop"),
            (3, dict(reference_year=2000, years=[2000, 2003]), "Non-increasing years"),
        ]
        with patch.object(runner, "score_pair", wraps=runner.score_pair) as rgb, \
                patch.object(runner, "compare_layers", wraps=runner.compare_layers) as layers:
            for i, (frame, changes, reason) in enumerate(cases):
                with self.subTest(changes=changes):
                    self._select_frames(manifest, (1, frame), **changes)
                    with self.assertRaisesRegex(ValueError, reason):
                        self._cli(self.root / f"conflict-{i}")
                    rgb.assert_not_called()
                    layers.assert_not_called()

    def test_nonconsecutive_transitions_and_shared_images_in_distinct_crops(self):
        self.frames[(self.records[0]["sequence_id"], 3)]["packed"][:] = 1
        self.options = self._prepared("sparse")
        self._select_frames(read_json(self.options["prepared"] / "manifest.json"), (3, 1))
        self._cli(self.out)
        self.assertEqual(read_json(self.out / "summary.json")["status"], "completed")

        adapter = self.adapter

        def crops(*args):
            sequences, loader, provenance = adapter(*args)
            first, second = sequences.values()
            second.update(building_id=first["building_id"], view_id=first["view_id"],
                          frames=first["frames"], crop_xywh=[1, 0, 12, 8])
            return sequences, loader, provenance

        for row in self.records:
            if row["unit_id"].startswith("rgb-1-"):
                row["building_id"] = self.records[0]["building_id"]
        atomic_json(self.snapshot / "2026-10-17_source_units.json", self.records)
        self.adapter = crops
        result = runner.score_pairs(self.root / "two-crops", **self._prepared("crops"))
        self.assertEqual(result["status"], "completed")
        a, b = result["pairs"]
        self.assertEqual(a["source_image_id"], b["reference_image_id"])
        self.assertNotEqual(a["crop_xywh"], b["crop_xywh"])

    def test_labels_only_change_metrics_and_stable_summaries_can_be_missing(self):
        before = runner.score_pairs(self.out, **self.options)
        self.frames[(self.records[0]["sequence_id"], 1)]["packed"][:] = 2
        after = runner.score_pairs(self.root / "relabeled", **self._prepared("changed"))
        a, b = before["pairs"][0], after["pairs"][0]
        self.assertEqual(a["input_sha256"], b["input_sha256"])
        for name, row in a["maps"].items():
            other = b["maps"][name]
            self.assertEqual(row["scores_sha256"], other["scores_sha256"])
            self.assertEqual(other["stable_pixels"], 0)
            self.assertIsNone(other["stable_scores"])
            self.assertNotEqual(row["positive_pixels"], other["positive_pixels"])

    def test_empty_evaluable_pair_stops_before_layers_and_keeps_other_pair(self):
        self.frames[(self.records[0]["sequence_id"], 1)]["packed"][:] = 0
        self.options = self._prepared("empty")
        with patch.object(runner, "compare_layers", wraps=runner.compare_layers) as layers, \
                self.assertRaises(SystemExit) as caught:
            self._cli(self.out)
        self.assertNotEqual(caught.exception.code, 0)
        self.assertEqual(layers.call_count, 1)
        result = read_json(self.out / "summary.json")
        self.assertEqual(result["status"], "completed_with_failures")
        self.assertEqual(result["matched"]["pair_count"], 1)
        first, second = result["pairs"]
        self.assertEqual(second["status"], "completed")
        self.assertEqual(len(first["maps"]), 2)
        for row in first["maps"].values():
            self.assertEqual(row["reason"], "empty_evaluation_support")
            self.assertEqual(row["valid_pixels"], 0)
            self.assertIsNone(row["average_precision"])

    def test_swapped_baseline_or_stale_artifact_cannot_reach_layers(self):
        import shutil

        original = runner.score_pair
        for change in ("id", "directory", "hash"):
            dest = self.root / change

            def corrupt(path, **options):
                result = original(path, **options)
                if options["pair_id"] == self.options["pair_ids"][0]:
                    corrupt.first = path
                elif change == "id":
                    result["pair"]["pair_id"] = self.options["pair_ids"][0]
                elif change == "directory":
                    shutil.move(path, dest / "displaced")
                    shutil.copytree(corrupt.first, path)
                else:
                    with (path / result["per_pair"][1]["artifact_path"]).open("ab") as stream:
                        stream.write(b"stale")
                return result

            with self.subTest(change=change), patch.object(runner, "score_pair", corrupt), \
                    patch.object(runner, "compare_layers", wraps=runner.compare_layers) as layers:
                result = runner.score_pairs(dest, **self.options)
                self.assertEqual(result["status"], "completed_with_failures")
                self.assertEqual(layers.call_count, 1)
                first, second = result["pairs"]
                self.assertEqual(first["status"], "completed")
                self.assertEqual(layers.call_args.kwargs["pair_run"], corrupt.first)
                self.assertEqual(layers.call_args.kwargs["pair_id"], first["pair_id"])
                self.assertEqual(second["status"], "failed")
                self.assertTrue(second["reason"])

    def _damage_after_first_chain(self, out, role, target, *, previous=None):
        original = runner.score_pair
        first, second = self.options["pair_ids"]
        origin = previous or out
        damaged = []

        def damage(path, **kwargs):
            if kwargs["pair_id"] == second:
                child, = (origin / "children").glob(f"*-{first}-{role}")
                rows = read_json(child / "summary.json")["per_pair"]
                if target in ("missing", "modified"):
                    row = next(r for r in rows if r["variant"] == "block_8")
                    file = child / row["artifact_path"]
                    self.assertEqual(sha256(file), row["artifact_sha256"])
                elif target == "unit":
                    file = child / "units" / (rows[0]["unit_id"] + ".json")
                else:
                    file = child / target
                self.assertTrue(file.is_file())
                damaged.append(file)
                if target == "missing":
                    file.rename(file.with_suffix(".saved"))
                else:
                    with file.open("ab") as stream:
                        stream.write(b" ")
            return original(path, **kwargs)

        extra = ("--resume-from", str(previous)) if previous else ()
        with patch.object(runner, "score_pair", side_effect=damage) as rgb, \
                patch.object(self.model, "forward_features",
                             wraps=self.model.forward_features) as calls, \
                self.assertRaises(SystemExit) as caught:
            self._cli(out, *extra)
        self.assertEqual(caught.exception.code, 1)
        self.assertEqual(rgb.call_count, 1 if previous else 2)
        self.assertEqual(calls.call_count, 2 * rgb.call_count)
        file, = damaged
        result = read_json(out / "summary.json")
        run = read_json(out / "run.json")
        self.assertEqual(run["status"], "completed_with_failures")
        self.assertEqual(result["status"], run["status"])
        failed, good = result["pairs"]
        self.assertEqual((failed["status"], good["status"]), ("failed", "completed"))
        self.assertIn(str(file), failed["reason"])
        self.assertIn("FileNotFoundError" if target == "missing" else "Hash mismatch",
                      failed["reason"])
        self.assertEqual(result["work"]["completed"], 1)
        self.assertEqual(result["matched"]["pair_count"], 1)
        self.assertEqual(result["matched"]["building_count"], 1)
        self.assertEqual(result["matched"]["ap_pair_count"], 0)
        self.assertEqual(len(good["maps"]), 9)
        if not previous:
            self.assertNotIn(str(file.relative_to(out)), run["artifact_sha256"])
        return failed, good

    def test_late_map_loss_and_mutation_preserve_the_other_pair(self):
        for change in ("missing", "modified"):
            with self.subTest(change=change):
                out = self.root / change
                failed, good = self._damage_after_first_chain(out, "layers", change)
                self.assertEqual(failed["maps"]["block_8"]["status"], "unavailable")
                before = tree_hashes(out)
                with patch.object(self.model, "forward_features",
                                  wraps=self.model.forward_features) as calls:
                    result = runner.score_pairs(self.root / f"retry-{change}", resume_from=out,
                                                **self.options)
                self.assertEqual(tree_hashes(out), before)
                self.assertEqual(calls.call_count, 2)
                self.assertEqual(result["work"]["extractions"], 1)
                self.assertEqual(result["work"]["reused"], 1)
                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["pairs"][1]["maps"], good["maps"])
                self.assertEqual(result["matched"]["pair_count"], 2)

    def test_late_child_records_and_markers_are_rechecked(self):
        for target in ("run.json", "request.json", "summary.json", "experiment_contract.json",
                       "events.jsonl", "unit"):
            with self.subTest(target=target):
                self._damage_after_first_chain(self.root / target, "rgb", target)

    def test_reused_child_changed_during_retry_is_pair_local(self):
        original = runner.score_pair

        def fail_second(path, **kwargs):
            if kwargs["pair_id"] == self.options["pair_ids"][1]:
                raise RuntimeError("mocked failure on second pair")
            return original(path, **kwargs)

        with patch.object(runner, "score_pair", fail_second):
            partial = runner.score_pairs(self.out, **self.options)
        self.assertIn("mocked failure on second pair", partial["pairs"][1]["reason"])
        retry = self.root / "retry"
        _, good = self._damage_after_first_chain(retry, "layers", "modified", previous=self.out)
        result = runner.score_pairs(self.root / "next", resume_from=retry, **self.options)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["work"]["backbone_passes"], 2)
        self.assertEqual(result["pairs"][1]["maps"], good["maps"])

    def test_ignored_support_gap_withholds_every_aggregate(self):
        from facade_change.methods.dinov2 import DINOv2Scorer

        original = DINOv2Scorer.compare_layers

        def gap(scorer, *args, **kw):
            maps, final = original(scorer, *args, **kw)
            maps[5][6, 9] = np.nan
            return maps, final

        with patch.object(DINOv2Scorer, "compare_layers", gap):
            result = runner.score_pairs(self.out, **self.options)
        self.assertEqual(result["status"], "completed_with_failures")
        self.assertEqual(result["matched"]["pair_count"], 0)
        for case in result["pairs"]:
            block = case["maps"]["block_5"]
            self.assertEqual((block["lost_geometric_pixels"], block["lost_valid_pixels"]), (1, 0))
            for name in result["variants"][-3:]:
                row = case["maps"][name]
                self.assertEqual(row["status"], "unavailable")
                self.assertIn("block_5", row["reason"])
                self.assertNotIn("artifact_path", row)

    def test_parity_error_on_second_pair_then_resume_only_that_pair(self):
        from facade_change.methods.dinov2 import DINOv2Scorer

        original = DINOv2Scorer.compare_layers

        def drift(scorer, *args, **kw):
            maps, final = original(scorer, *args, **kw)
            if drift.called:
                maps[11][0, 0] += .01
            drift.called = True
            return maps, final

        drift.called = False
        with patch.object(DINOv2Scorer, "compare_layers", drift), \
                patch.object(runner, "_head_scores", wraps=runner._head_scores) as head, \
                self.assertRaises(SystemExit) as exit_code:
            self._cli(self.out)
        self.assertNotEqual(exit_code.exception.code, 0)
        self.assertEqual(head.call_count, 1)
        summary = read_json(self.out / "summary.json")
        first, second = summary["pairs"]
        self.assertEqual((len(first["maps"]), len(second["maps"])), (9, 2))
        self.assertEqual(summary["work"]["backbone_passes"], 4)
        self.assertEqual(summary["matched"]["pair_count"], 1)
        self.assertIn("parity failed", second["reason"])
        self.assertGreater(second["final_layer_parity"]["max_abs_error"], 1e-6)
        self.assertFalse((Path(second["children"]["layers"]["path"]) / "maps").exists())
        frozen = tree_hashes(self.out)
        retry = self.root / "resume"
        with patch.object(self.model, "forward_features",
                          wraps=self.model.forward_features) as calls:
            self._cli(retry, "--resume-from", str(self.out))
        self.assertEqual(calls.call_count, 2)
        self.assertEqual(tree_hashes(self.out), frozen)
        result = read_json(retry / "summary.json")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["work"]["extractions"], 1)
        self.assertEqual(result["work"]["reused"], 1)
        self.assertEqual(result["pairs"][0]["maps"], first["maps"])
        self.assertEqual(result["matched"]["building_count"], 2)
        with patch.object(runner, "score_pair", side_effect=AssertionError):
            again = runner.score_pairs(self.root / "again", resume_from=retry, **self.options)
        self.assertEqual(again["work"]["backbone_passes"], 0)
        self.assertEqual(again["work"]["extraction_seconds"], 0)
        self.assertEqual(again["work"]["separate_map_seconds"], {})

    def test_interrupt_retains_previous_pair(self):
        original = runner.score_pair

        def interrupt(out, **options):
            if options["pair_id"] == self.options["pair_ids"][1]:
                raise KeyboardInterrupt
            return original(out, **options)

        with patch.object(runner, "score_pair", interrupt), self.assertRaises(KeyboardInterrupt):
            runner.score_pairs(self.out, **self.options)
        self.assertEqual(read_json(self.out / "run.json")["status"], "interrupted")
        self.assertEqual(read_json(self.out / "summary.json")["matched"]["pair_count"], 1)
        before = tree_hashes(self.out)
        result = runner.score_pairs(self.root / "continued", resume_from=self.out, **self.options)
        self.assertEqual(result["work"]["reused"], 1)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(tree_hashes(self.out), before)

    def test_resume_history_is_read_only_across_generations(self):
        a, b, c = (self.root / name for name in ("first", "second", "third"))
        runner.score_pairs(a, **self.options)
        original = tree_hashes(a)
        with patch.object(self.model, "forward_features",
                          wraps=self.model.forward_features) as calls:
            runner.score_pairs(b, resume_from=a, **self.options)
            saved = tree_hashes(b)
            for previous in (a, b):
                with self.subTest(previous=previous), \
                        self.assertRaisesRegex(ValueError, "Keep batch outputs separate"):
                    self._cli(a / "nested", "--resume-from", str(previous))
                self.assertFalse((a / "nested").exists())
                self.assertEqual(tree_hashes(a), original)
                self.assertEqual(tree_hashes(b), saved)
            result = runner.score_pairs(c, resume_from=b, **self.options)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["work"]["reused"], 2)
            self.assertEqual(result["work"]["backbone_passes"], 0)
            self.assertTrue(all(p["origin"] == str(a) for p in result["pairs"]))
            # B is still protected even when C links both pairs directly to A.
            with self.assertRaisesRegex(ValueError, "Keep batch outputs separate"):
                runner.score_pairs(b / "nested", resume_from=c, **self.options)
            self.assertFalse((b / "nested").exists())
            self.assertEqual(tree_hashes(a), original)
            self.assertEqual(tree_hashes(b), saved)
            calls.assert_not_called()

    def test_resume_rejects_invalid_history_before_output_creation(self):
        a, b = self.root / "first", self.root / "second"
        runner.score_pairs(a, **self.options)
        runner.score_pairs(b, resume_from=a, **self.options)
        summary = read_json(b / "summary.json")
        for change, reason in (("cycle", "Cyclic batch history"), ("hash", "Hash mismatch"),
                               ("origin", "Mismatched child origin")):
            with self.subTest(change=change):
                altered = copy.deepcopy(summary)
                if change == "cycle":
                    altered["resume_from"]["path"] = str(b)
                elif change == "hash":
                    altered["resume_from"]["run_sha256"] = "0" * 64
                else:
                    altered["pairs"][0]["origin"] = str(self.root / "unrelated")
                atomic_json(b / "summary.json", altered)
                marker = read_json(b / "run.json")
                marker["artifact_sha256"]["summary.json"] = sha256(b / "summary.json")
                atomic_json(b / "run.json", marker)
                dest = self.root / change
                before = tree_hashes(a), tree_hashes(b)
                with self.assertRaisesRegex(ValueError, reason):
                    runner.score_pairs(dest, resume_from=b, **self.options)
                self.assertFalse(dest.exists())
                self.assertEqual((tree_hashes(a), tree_hashes(b)), before)

    def test_resume_rejects_stale_inputs_code_model_or_child_before_scoring(self):
        result = runner.score_pairs(self.out, **self.options)
        first = result["pairs"][0]
        marker = self.out / "run.json"
        with patch.object(runner, "score_pair", side_effect=AssertionError), \
                patch.object(runner, "compare_layers", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                runner.score_pairs(self.root / "changed-ids", resume_from=self.out,
                                   **dict(self.options, pair_ids=self.options["pair_ids"][::-1]))
            for key in ("environment", "code_sha256", "config"):
                original = marker.read_bytes()
                run = read_json(marker)
                run[key]["tampered"] = True
                try:
                    atomic_json(marker, run)
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        runner.score_pairs(self.root / key, resume_from=self.out, **self.options)
                finally:
                    marker.write_bytes(original)
            targets = [self.checkpoint, self.dino / "hubconf.py", self.options["selection"],
                       Path(first["maps"]["ssim"]["artifact_path"]),
                       Path(first["maps"]["block_11"]["unit_path"]),
                       Path(first["children"]["layers"]["path"]) / "summary.json"]
            for i, path in enumerate(targets):
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b" ")
                    with self.subTest(path=path), self.assertRaises(ValueError):
                        runner.score_pairs(self.root / f"stale-{i}", resume_from=self.out,
                                           **self.options)
                finally:
                    path.write_bytes(original)
        with self.assertRaises((ValueError, FileExistsError)):
            runner.score_pairs(self.out, resume_from=self.out, **self.options)

    def test_rehashed_layer_summary_cannot_change_route_or_block_inputs(self):
        original = runner.compare_layers
        options = dict(self.options, pair_ids=self.options["pair_ids"][:1])
        for change in ("mode", "substitute", "weights", "input_scores_sha256"):

            def corrupt(root, **kw):
                summary = original(root, **kw)
                run = read_json(root / "run.json")
                if change in ("mode", "substitute"):
                    summary[change] = "x1" if change == "mode" else 0
                else:
                    row = summary["per_pair"][4 if change == "weights" else 6]
                    row[change][0] = 0 if change == "weights" else "0" * 64
                    path = f"units/{row['unit_id']}.json"
                    unit = read_json(root / path)
                    unit[change] = row[change]
                    atomic_json(root / path, unit)
                    run["artifact_sha256"][path] = sha256(root / path)
                atomic_json(root / "summary.json", summary)
                run["artifact_sha256"]["summary.json"] = sha256(root / "summary.json")
                atomic_json(root / "run.json", run)
                return summary

            with self.subTest(change=change), patch.object(runner, "compare_layers", corrupt):
                result = runner.score_pairs(self.root / change, **options)
                self.assertEqual(result["status"], "completed_with_failures")
                self.assertEqual(result["pairs"][0]["status"], "failed")
                self.assertEqual(result["matched"]["pair_count"], 0)
                self.assertIsNone(result["matched"]["maps"]["rgb_diff"]["building_mean_ap"])

    def test_shared_selection_change_stops_all_remaining_work(self):
        original = runner.score_pair

        def changed(root, **kw):
            result = original(root, **kw)
            with self.options["selection"].open("ab") as stream:
                stream.write(b" ")
            return result

        with patch.object(runner, "score_pair", side_effect=changed) as owner, \
                patch.object(runner, "compare_layers", side_effect=AssertionError), \
                self.assertRaisesRegex(ValueError, "Input changed"):
            runner.score_pairs(self.out, **self.options)
        self.assertEqual(owner.call_count, 1)
        self.assertEqual(read_json(self.out / "run.json")["status"], "failed")
        self.assertFalse((self.out / "summary.json").exists())

    def test_parity_requires_nan_beyond_support(self):
        from scripts.real_eval.robustness_report import final_layer_parity

        g = np.array([[True, False]])
        valid = np.array([[.5, np.nan]], "f4")
        invalid = np.array([[.5, np.inf]], "f4")
        for a, b in ((valid, invalid), (invalid, valid)):
            self.assertFalse(final_layer_parity(a, b, g, 1e-6)["passed"])


class ControlRunTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_cli_modes_and_read_only_preflight(self):
        root = self.root
        adapter = importlib.import_module("scripts.real_eval.2026-12-16_x1_pair")
        passport = adapter.write_fixture(root / "assets")
        args = ["controls", "--out", str(root / "out")]
        for extra in ([], ["--synthetic", "--preflight"], ["--preflight"],
                      ["--synthetic", "--passport", str(passport)]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                real_robustness.main([*args, *extra])
            self.assertEqual(exc.exception.code, 2)
        original = tree_hashes(passport.parent)
        with patch("facade_change.methods.registry.make_method", side_effect=AssertionError):
            real_robustness.main([*args, "--preflight", "--passport", str(passport)])
        self.assertEqual(original, tree_hashes(passport.parent))
        self.assertFalse((root / "out/maps").exists())
        summary = read_json(root / "out/summary.json")
        self.assertTrue(summary["no_model_inference"])
        self.assertFalse(summary["x1"]["real_run_ready"])
        self.assertIn("visibility", summary["x1"]["unknown_fields"])
        self.assertNotIn("per_pair", summary)
        (passport.parent / "a.png").write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "Hash mismatch"):
            runner.controls(root / "failed", synthetic=False, passport=passport)
        self.assertEqual(read_json(root / "failed/run.json")["status"], "failed")
        self.assertFalse((root / "failed/summary.json").exists())

    def test_preflight_rechecks_fingerprints_before_success(self):
        adapter = importlib.import_module("scripts.real_eval.2026-12-16_x1_pair")
        passport = adapter.write_fixture(self.root / "assets")
        original = adapter.read_pair

        def mutate_after_read(path, fingerprints):
            output = original(path, fingerprints)
            with path.open("a") as stream:
                stream.write(" ")
            return output

        out = self.root / "check"
        with patch.object(adapter, "read_pair", mutate_after_read), self.assertRaisesRegex(ValueError, "changed"):
            runner.controls(out, synthetic=False, passport=passport)
        self.assertEqual(read_json(out / "run.json")["status"], "failed")
        self.assertFalse((out / "summary.json").exists())

    def test_fresh_late_rgb_only_no_wrap_or_gt_motion(self):
        _, pair = next((m, p) for m, p in prep.synthetic_pairs(42) if m["pair_id"] == "fixture-train-H1")
        before = copy.deepcopy(pair)
        a, b = pair["reference_opaque"], pair["source_opaque"]
        for spec in prep.CONTROL_SPECS:
            arrays, params = prep.control_arrays(pair, spec)
            np.testing.assert_array_equal(arrays["reference"], pair["reference"])
            np.testing.assert_array_equal(arrays["target"], pair["target"])
            np.testing.assert_array_equal(arrays["known"], pair["known"])
            np.testing.assert_array_equal(arrays["labels"] != 255,
                                          arrays["support"] & arrays["true_visibility"] & pair["known"])
            if spec["kind"] == "shift_x":
                dx = spec["dx"]
                self.assertFalse(arrays["source"][:, :dx].any())
                self.assertFalse(arrays["support"][:, :dx].any())
                width = b.shape[1] - dx
                np.testing.assert_array_equal(arrays["source"][:, dx:], pair["source"][:, :width])
                np.testing.assert_array_equal(arrays["support"][:, dx:], a[:, dx:] & b[:, :width])
            else:
                expected = apply_nuisance(pair["source"], a & b, spec)
                np.testing.assert_array_equal(arrays["source"], expected["rgb"])
                np.testing.assert_array_equal(arrays["support"], a & b)
                for key in ("true_visibility", "actual_change_mask", "nuisance_mask", "alpha"):
                    np.testing.assert_array_equal(arrays[key], expected[key])
                self.assertEqual(params, expected["parameters"])
        for key in pair:
            np.testing.assert_array_equal(pair[key], before[key])

    def test_fully_hidden_control_only_exempts_empty_evaluation_support(self):
        def run(name, status, reason):
            out = self.root / name
            result = runner.controls(out, synthetic=True)
            summary = read_json(out / "summary.json")
            record = read_json(out / "run.json")
            final = json.loads((out / "events.jsonl").read_text().splitlines()[-1])
            for source in (result, summary, record):
                self.assertEqual(source["status"], status)
            self.assertEqual(final["event_type"], status)
            self.assertEqual((result.get("reason"), summary.get("reason")), (reason, reason))
            self.assertEqual((record["reason"], final["reason"]), (reason, reason))
            self.assertEqual(summary["diagnostics"], result["diagnostics"])
            return {row["method"]: row for row in result["diagnostics"]
                    if row["pair_id"] == "D" and row["condition"] == "fully_hidden"}

        def faulty_method(method):
            scorer = make_method(method)
            if method != "rgb_diff":
                return scorer

            def score(early, late, support):
                scores = scorer(early, late, support)
                if support.shape == (8, 12) and np.all(late[support] == [62, 68, 58]):
                    scores[0, 0] = np.nan
                return scores

            score.metadata = scorer.metadata
            return score

        normal = run("normal", "completed", None)
        for method in ("rgb_diff", "ssim"):
            row = normal[method]
            self.assertEqual((row["status"], row["reason"]), ("unavailable", "empty_evaluation_support"))
            self.assertEqual((row["tn"], row["fpr"], row["recall"]), (0, None, None))
        with patch("facade_change.methods.registry.make_method", faulty_method):
            faulty = run("faulty", "completed_with_failures", "incomplete_control_coverage")
        self.assertEqual(faulty["ssim"], normal["ssim"])
        row = faulty["rgb_diff"]
        self.assertEqual((row["status"], row["reason"]), ("unavailable", "incomplete_method_support"))
        self.assertEqual((row["lost_geometric_pixels"], row["lost_valid_pixels"]), (1, 0))
        before = tree_hashes(self.root / "normal" / "maps")
        after = tree_hashes(self.root / "faulty" / "maps")
        self.assertEqual(before.keys(), after.keys())
        self.assertEqual([k for k in before if before[k] != after[k]], [Path(row["artifact_path"]).name])

    def test_two_runs_preserve_inputs_and_reproduce_scores_and_history(self):
        first, second = self.root / "one", self.root / "two"
        a = runner.controls(first, synthetic=True)
        before = tree_hashes(first)
        b = runner.controls(second, synthetic=True)
        for key in ("per_pair", "diagnostics", "calibration", "aggregate", "history"):
            self.assertEqual(a[key], b[key])
        self.assertEqual(len(a["per_pair"]), 40)
        self.assertNotEqual(a["run_id"], b["run_id"])
        self.assertEqual(a["cost"]["scope"], "synthetic")
        record = read_json(first / "run.json")
        self.assertEqual(record["kind"], "real_robustness_controls")
        self.assertEqual(record["status"], "completed")
        for path, checksum in record["artifact_sha256"].items():
            self.assertEqual(before[path], checksum)
        contract = read_json(first / "experiment_contract.json")
        pairs = {p["pair_id"]: p for p in contract["pairs"]}
        self.assertEqual(a["history"]["total"], 2)
        self.assertEqual(a["history"]["common_pair_ids"], ["fixture-train-H1"])
        for track in a["history"]["tracks"]:
            pair = pairs[track["pair_id"]]
            self.assertEqual(track["last_pair"], [pair["reference_image_id"], pair["source_image_id"]])
            for variant in track["inputs"]:
                self.assertEqual(variant["observation_ids"][-2:], track["last_pair"])
            self.assertFalse(track["temporal_inference"])
            if track["status"] == "not_applicable":
                self.assertEqual(len(track["inputs"]), 1)
            else:
                self.assertEqual(len(track["inputs"]), 6)
        for row in a["per_pair"] + a["diagnostics"]:
            path = row["artifact_path"]
            self.assertEqual(before[path], row["artifact_sha256"])
            self.assertEqual(sha256(second / path), before[path])
            self.assertEqual(row["source_artifact_sha256"], pairs[row["pair_id"]]["artifact_sha256"])
            with np.load(first / path, allow_pickle=False) as data:
                self.assertEqual(runner.payload_sha256(data), row["input_sha256"])
                expected = make_method(row["method"])(data["reference"], data["source"], data["support"])
                np.testing.assert_array_equal(data["scores"], expected)
                np.testing.assert_array_equal(data["method_support"], data["support"])
                if row["cohort"] == "matrix" and row["condition"] == "shift_0":
                    track = next(t for t in a["history"]["tracks"] if t["pair_id"] == row["pair_id"])
                    self.assertEqual(prep.array_sha256(data["support"]), track["geometry_sha256"])
                    self.assertEqual(prep.array_sha256(data["labels"] != 255), track["target_support_sha256"])
        for item in a["calibration"]:
            self.assertEqual(item["selection_split"], "val")
            self.assertEqual(len(item["source_unit_ids"]), 1)
            origin = read_json(first / "units" / (item["source_unit_ids"][0] + ".json"))
            self.assertEqual((origin["split"], origin["cohort"], origin["hypothesis"], origin["condition"]),
                             ("val", "calibration", "H0", "shift_0"))
            selected = [r for r in a["per_pair"] if r["method"] == item["method"]]
            self.assertEqual({r["threshold"] for r in selected}, {item["choices"][0]["threshold"]})
            self.assertEqual(item["choices"][0]["fpr_target"], .05)
            self.assertEqual({r["operator"] for r in selected}, {">"})
            for hypothesis in ("H0", "H1"):
                levels = {r["condition"]: r for r in selected if r["hypothesis"] == hypothesis}
                clean = levels["shift_0"]
                for condition in ("shift_0", "shift_1", "shadow"):
                    row = levels[condition]
                    if condition != "shift_0":
                        self.assertGreater(row["fp"], clean["fp"])
                    if hypothesis == "H1":
                        self.assertEqual((row["small_pixels"], row["recall_small"]), (4, 1.))
                    else:
                        self.assertIsNone(row["recall_small"])
            self.assertEqual({r["split"] for r in selected}, {"train"})
            self.assertNotIn(origin["group_id"], {r["group_id"] for r in selected})
        with self.assertRaises(FileExistsError):
            runner.controls(first, synthetic=True)
        self.assertEqual(tree_hashes(first), before)


if __name__ == "__main__":
    unittest.main()
